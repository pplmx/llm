"""Property tests for queue_full 503, context-window bounds, step lock, ONNX fp16 LayerNorm typing and temperature cap.

Bugs (all ``example-guard`` records converted in round 58):

* ``1855aa38`` — a full scheduler waiting queue surfaced as a generic
  ``RuntimeError`` ("model unavailable") instead of the retryable queue_full
  503. ``QueueFullError`` is now typed and the router handlers await it.
* ``195d8644`` — the streaming pre-validation skipped the model context-window
  budget for engine-less (eager) backends and the non-streaming route did not
  apply the bounds check at all; a prompt that fits neither budget diverged by
  backend. Both now reject with 400, and temperature is capped at 2.0 on
  ``/generate`` and ``/batch_generate`` like chat.
* ``2c03a44d`` — ``step()`` released ``_step_lock`` for the whole model
  forward, so two concurrent calls could both append tokens from one logical
  step (overshooting max_new_tokens). The lock is now held across pre, forward
  and post.
* ``0c524b38`` — half-precision ONNX exports bound ``LayerNormalization``
  weights to fp16 while leaving X at fp32; onnxruntime refused the artifact.
  Export now post-processes the graph: shape-infer, then insert Casts on
  mismatched X inputs and restore the output dtype.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=3, deadline=None)
@given(waiting=st.sampled_from([1, 2]))
def test_scheduler_full_queue_raises_typed_queue_full_error(waiting: int) -> None:
    """A full waiting queue must raise QueueFullError (retryable), not a bare RuntimeError."""
    from llm.serving.scheduler import QueueFullError, Scheduler
    from llm.serving.schemas import Sequence

    scheduler = Scheduler(max_batch_size=2, max_waiting=waiting)
    for i in range(waiting):
        scheduler.add_sequence(Sequence(request_id=f"r{i}", prompt="x", input_ids=[1], max_new_tokens=2))
    assert scheduler.is_full()
    with pytest.raises(QueueFullError):
        scheduler.add_sequence(Sequence(request_id="overflow", prompt="x", input_ids=[1], max_new_tokens=2))


@settings(max_examples=3, deadline=None)
@given(max_tokens=st.integers(min_value=1, max_value=4))
def test_context_window_rejects_engineless_over_budget(max_tokens: int) -> None:
    """_validate_generation_bounds must reject over-window prompts even for engine-less (eager) backends."""
    from types import SimpleNamespace

    import llm.serving.routers.generate as gen
    from llm.serving.errors import APIError

    original = gen.generation_service
    try:
        gen.generation_service = SimpleNamespace(
            model=SimpleNamespace(max_seq_len=8),
            tokenizer=SimpleNamespace(encode=lambda t: [1] * len(t)),
            backend=None,  # eager: no engine
        )
        prompt = "x" * (8 - max_tokens + 1)  # len + max_tokens == 9 > window 8
        with pytest.raises(APIError, match="context window"):
            gen._validate_generation_bounds(prompt, max_tokens)
    finally:
        gen.generation_service = original


@settings(max_examples=4, deadline=None)
@given(limit=st.sampled_from([2.0, 1.0]))
def test_temperature_upper_bound_enforced(limit: float) -> None:
    """/generate and /batch_generate schemas must cap temperature at 2.0."""
    from pydantic import ValidationError

    from llm.serving.schemas import BatchGenerationRequest, GenerationRequest

    assert GenerationRequest(prompt="hi", temperature=limit).temperature == limit
    assert BatchGenerationRequest(prompts=["hi"], temperature=limit).temperature == limit
    if limit == 2.0:
        with pytest.raises(ValidationError):
            GenerationRequest(prompt="hi", temperature=2.5)
        with pytest.raises(ValidationError):
            BatchGenerationRequest(prompts=["hi"], temperature=2.5)


@settings(max_examples=3, deadline=None)
@given(n_threads=st.sampled_from([2, 3]))
def test_step_is_serialized_under_concurrent_calls(n_threads: int, device) -> None:
    """Concurrent step() calls must not interleave: generated_ids must stay within max_new_tokens."""
    import threading

    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.schemas import GenerationRequest, RequestState

    class _Tok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str) -> list[int]:
            return [3, 4]

        def decode(self, ids) -> str:
            return "x" * len(ids)

    class _Attn(torch.nn.Module):
        num_kv_heads = 1
        head_dim = 4

    class _Block(torch.nn.Module):
        self_attn = _Attn()

    class _Model(torch.nn.Module):
        vocab_size = 16

        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([_Block()])

        def forward(self, input_ids, **kwargs):
            bs, seq_len = input_ids.shape
            logits = torch.zeros(bs, seq_len, self.vocab_size, dtype=torch.float32, device=input_ids.device)
            logits[..., 5] = 10.0
            return logits, None

    for _ in range(2):
        engine = ContinuousBatchingEngine(
            model=_Model(),
            tokenizer=_Tok(),
            device=str(device),
            max_batch_size=4,
            max_seq_len=16,
            dtype=torch.float32,
            enable_prefix_cache=False,
            use_paged_attention=False,
        )
        req = GenerationRequest(prompt="hi", max_new_tokens=1)
        req.request_id = "conc"
        engine.add_request(req)
        errors: list[BaseException] = []

        def _run(eng, errs):
            try:
                eng.step()
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        threads = [threading.Thread(target=_run, args=(engine, errors)) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert not errors, f"concurrent step() raised: {errors}"
        seq = engine.scheduler.get_sequence("conc")
        if seq is not None:
            assert len(seq.generated_ids) <= 1, (
                f"{n_threads} concurrent step() calls appended {len(seq.generated_ids)} tokens for max_new_tokens=1"
            )
            _ = RequestState


@settings(max_examples=3, deadline=None)
@given(hidden=st.sampled_from([16, 32]))
def test_onnx_half_export_loads_in_onnxruntime(hidden: int, tmp_path_factory) -> None:
    """An fp16 ONNX export must load in onnxruntime (LayerNorm type binding fixed)."""
    ort = pytest.importorskip("onnxruntime")

    from llm.export.onnx import export_to_onnx
    from llm.models.decoder import DecoderModel

    model = DecoderModel(
        vocab_size=64, hidden_size=hidden, num_layers=2, num_heads=2, max_seq_len=16, intermediate_size=hidden * 2
    ).half()
    out = tmp_path_factory.mktemp("onnx") / "model.onnx"
    export_to_onnx(model, out)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session is not None
