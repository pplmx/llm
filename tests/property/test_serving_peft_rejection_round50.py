"""Property tests for EOS exclusion, prompt-echo stripping, streamed token counts, PEFT-free checkpoints and empty rejection sets.

Bugs (all ``example-guard`` records converted in round 50):

* ``806754b4`` — ``_emit_tokens`` decoded and yielded the sampled EOS id like
  any other token, so a tokenizer whose EOS decodes to real text polluted the
  output. EOS now stops the drain without emitting.
* ``f068e923`` — the non-streaming ``/generate`` and ``/batch_generate``
  routes reported the backend's ``prompt + completion`` verbatim, echoing the
  prompt into ``generated_text`` and counting it in ``token_count``. They now
  strip the echoed prompt with ``_strip_prompt_echo``.
* ``cffdc7c5`` — streaming routes counted ``token_count += 1`` per SSE chunk,
  so a stop-buffer chunk carrying several tokens undercounted. They now add
  ``_token_count(chunk)``.
* ``06d2de89`` — checkpoints from a task that applies PEFT inside
  ``build_model`` stored ``*.base_layer.weight`` plus ``lora_*`` keys, which a
  plain-model consumer could not load. ``model_state_dict`` now normalises to
  the plain namespace via ``_strip_peft_adapter_state``.
* ``b675acfe`` — ``RejectionSampleDataModule.setup`` built a zero-length
  TensorDataset when the filter kept nothing; it now fails loudly.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(max_new_tokens=st.sampled_from([2, 3, 5]))
def test_batched_engine_excludes_eos_text(max_new_tokens: int, tiny_model, device) -> None:
    """The EOS token's decoded text must never appear in the output."""
    from unittest.mock import patch

    from llm.serving.batch_engine import ContinuousBatchingEngine, _StepInputs, _StepResult
    from llm.serving.schemas import GenerationRequest

    class _Tok:
        eos_token_id = 99
        pad_token_id = 0

        def encode(self, text: str) -> list[int]:
            return list(range(1, len(text) + 1))

        def decode(self, ids) -> str:
            return " ".join(map(str, ids))

    tiny_model.eval()
    engine = ContinuousBatchingEngine(model=tiny_model, tokenizer=_Tok(), max_batch_size=2, device=str(device))

    def _emit_eos(inputs: _StepInputs) -> _StepResult:
        return _StepResult(inputs=inputs, next_token_ids=[99] * len(inputs.running_sequences))

    with patch.object(engine, "_forward_and_sample", side_effect=_emit_eos):
        req = GenerationRequest(prompt="abcd", max_new_tokens=max_new_tokens)
        req.request_id = "req-eos"
        engine.add_request(req)
        result = engine.generate_request(req)

    assert "99" not in result, "the EOS token's decoded text must be excluded from the output"
    assert engine.slot_allocator.get_slot("req-eos") == -1


@settings(max_examples=4, deadline=None)
@given(prompt=st.sampled_from(["hi", "please answer"]))
def test_strip_prompt_echo_removes_only_echoed_prefix(prompt: str) -> None:
    """_strip_prompt_echo must drop an echoed prompt and leave other text verbatim."""
    from llm.serving.routers.generate import _strip_prompt_echo

    completion = "42"
    assert _strip_prompt_echo(prompt, prompt + completion) == completion
    assert _strip_prompt_echo(prompt, completion) == completion
    assert _strip_prompt_echo(prompt, "other") == "other"


@settings(max_examples=3, deadline=None)
@given(prompt=st.sampled_from(["p", "abcd"]))
def test_generate_route_strips_prompt_echo_from_response(prompt: str) -> None:
    """The non-streaming /generate response must report completion only, with no prompt echo."""
    import asyncio
    from types import SimpleNamespace

    from prometheus_client import CollectorRegistry

    import llm.serving.routers.generate as gen
    from llm.serving.metrics import ServingMetrics
    from llm.serving.schemas import GenerationRequest

    metrics = ServingMetrics(registry=CollectorRegistry())
    original = (gen.metrics, gen.config, gen.inference_semaphore, gen.generation_service, gen._sync_generate)
    completion = "world"
    try:
        gen.metrics = metrics
        gen.config = SimpleNamespace(request_timeout=10.0)
        gen.inference_semaphore = None
        gen.generation_service = SimpleNamespace(
            tokenizer=type("_Tok", (), {"encode": lambda self, text: [7] * len(text)})(),
            model=SimpleNamespace(max_seq_len=512),
        )
        gen._sync_generate = lambda prompt, **kw: prompt + completion  # type: ignore[assignment]

        response = asyncio.run(
            gen.generate_text(
                GenerationRequest(prompt=prompt, max_new_tokens=3),
                config_=gen.config,
                _api_key=None,
            )
        )
        assert response.generated_text == completion, f"expected completion only, got {response.generated_text!r}"
        assert response.token_count == len(completion)
    finally:
        (
            gen.metrics,
            gen.config,
            gen.inference_semaphore,
            gen.generation_service,
            gen._sync_generate,
        ) = original


@settings(max_examples=4, deadline=None)
@given(chunks=st.sampled_from([["abc"], ["a", "bc"], ["abcd"]]))
def test_stream_generator_counts_decoded_tokens_per_chunk(chunks: list[str]) -> None:
    """Streaming token_count must sum decoded tokens per chunk, not chunk count."""
    import asyncio
    from types import SimpleNamespace

    from prometheus_client import CollectorRegistry

    import llm.serving.routers.generate as gen
    from llm.serving.metrics import ServingMetrics
    from llm.serving.schemas import GenerationRequest

    metrics = ServingMetrics(registry=CollectorRegistry())
    original_metrics = gen.metrics
    original_config = gen.config
    original_sem = gen.inference_semaphore
    original_service = gen.generation_service
    original_stream = gen._sync_stream_generate
    try:
        gen.metrics = metrics
        gen.config = SimpleNamespace(request_timeout=10.0)
        gen.inference_semaphore = None
        gen.generation_service = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda t: [7] * len(t)))

        def _backend(**_kw):
            yield from chunks

        gen._sync_stream_generate = _backend

        async def _collect(agen):
            return [c async for c in agen]

        collected = asyncio.run(_collect(gen._stream_generator(GenerationRequest(prompt="p", max_new_tokens=3))))
        assert "".join(collected) == "".join(chunks)
        expected_tokens = sum(len(c) for c in chunks)
        counter_value = metrics.tokens_generated_total.labels(endpoint="generate")._value.get()
        assert counter_value == expected_tokens, (
            f"streamed counter {counter_value} != decoded token count {expected_tokens} for {chunks}"
        )
    finally:
        gen.metrics = original_metrics
        gen.config = original_config
        gen.inference_semaphore = original_sem
        gen.generation_service = original_service
        gen._sync_stream_generate = original_stream


@settings(max_examples=4, deadline=None)
@given(n_layers=st.integers(min_value=1, max_value=3))
def test_model_state_dict_normalises_peft_wrappers(n_layers: int) -> None:
    """model_state_dict must store base weights under plain names and drop lora_* deltas."""
    from llm.core.lora import LoRALinear
    from llm.training.distributed.parallel import model_state_dict

    class _Model(torch.nn.Module):
        def __init__(self, layers: int) -> None:
            super().__init__()
            self.linears = torch.nn.ModuleList()
            for _ in range(layers):
                wrapped = LoRALinear(torch.nn.Linear(4, 4), rank=2, alpha=4.0)
                self.linears.append(wrapped)

    model = _Model(n_layers)
    state = model_state_dict(model)

    keys = list(state)
    assert any(k.endswith(".weight") for k in keys), f"expected plain base keys, got {keys}"
    assert not any("base_layer" in k for k in keys), f"base_layer wrapper leaked into checkpoint keys: {keys}"
    assert not any("lora_" in k for k in keys), f"adapter deltas leaked into checkpoint keys: {keys}"
    # Loading into a plain (non-PEFT) model must succeed: keys are the portable namespace.
    plain_model = torch.nn.Module()
    plain_model.linears = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(n_layers)])
    plain_model.load_state_dict(state, strict=True)


@settings(max_examples=4, deadline=None)
@given(batch=st.sampled_from([4, 8]))
def test_rejection_sample_rejects_empty_keep_set(batch: int) -> None:
    """A rejection filter that keeps ZERO responses must fail at setup, not build an empty dataset."""
    from llm.data.modules.rejection_sample import RejectionSampleDataModule
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig

    config = Config(
        model=ModelConfig(vocab_size=32, hidden_size=24, num_layers=1, num_heads=2, max_seq_len=12),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=batch, lr=1e-3),
        optimization=OptimizationConfig(use_compile=False, use_amp=False, num_workers=0),
    )
    module = RejectionSampleDataModule(config, mode="threshold", threshold=2.0)  # rewards are 0/1
    with pytest.raises(ValueError, match="kept ZERO"):
        module.setup()
