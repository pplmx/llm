"""Property tests covering the remaining guard-table defects (round 10).

Each test is pinned to one entry of ``scripts/verify_guards.py`` so the mutation
harness can prove it goes red when the fix is reverted. Bugs:

* ``batched-logits-processor`` — the batched backend dropped
  ``config.logits_processor``, so structured output was sampled unconstrained on
  the production backend.
* ``chat-checks-its-schema`` — the chat route parsed the JSON schema and then
  discarded it: a schema-violating reply was returned with no warning.
* ``cpu-compile`` — ``compile_model=True`` silently no-op'd on every CPU host.
* ``dense-negative-start-pos`` — a negative ``start_pos`` sliced the cache from
  the end instead of being rejected.
* ``dpo-reference-not-overwritten`` / ``dpo-reference-persisted`` — a resumed
  DPO run either persisted nothing or overwrote the restored reference with the
  moved policy, corrupting every later log-ratio.
* ``grpo-reference-persisted`` — same for the GRPO KL reference.
* ``multimodal-shifted-loss`` — the multimodal task compared logits with the
  same-position labels instead of the next-token shift.
* ``qat-with-peft`` — ``build_model`` returned before QAT whenever a PEFT method
  was configured, so the run trained without quantization while reporting it.
* ``responses-stream-semaphore`` — the Responses streaming route ran unbounded,
  ignoring ``max_concurrent_requests`` and holding no inference slot.
"""

from __future__ import annotations

import asyncio
import logging
import types

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.core.kv_cache import KVCache
from llm.generation.backends import BatchedGenerationBackend, GenerationConfig
from llm.multimodal.task import MultimodalTask
from llm.quantization.fake_quant import FakeQuantLinear
from llm.serving.config import ServingConfig
from llm.serving.schemas import ChatCompletionRequest, ChatMessage, ResponsesRequest
from llm.training.core.config import Config, ModelConfig, TrainingConfig
from llm.training.tasks.dpo_task import REF_MODEL_STATE_KEY, DPOTask
from llm.training.tasks.grpo_task import GRPO_REF_MODEL_STATE_KEY, GRPOTask
from llm.training.tasks.lm_task import LanguageModelingTask


class _RecordingEngine:
    def __init__(self) -> None:
        self.request: object | None = None

    def stream_request(self, request: object):
        self.request = request
        return iter(())


@settings(max_examples=10, deadline=None)
@given(max_new_tokens=st.integers(min_value=1, max_value=4), temperature=st.sampled_from([0.0, 1.0]))
def test_the_batched_backend_forwards_the_logits_processor(max_new_tokens: int, temperature: float) -> None:
    sentinel = lambda logits, text: logits  # noqa: E731 - identity processor
    config = GenerationConfig(max_new_tokens=max_new_tokens, temperature=temperature, logits_processor=sentinel)
    engine = _RecordingEngine()
    list(BatchedGenerationBackend(engine).stream(None, None, "hi", config))  # type: ignore[arg-type]
    assert engine.request is not None
    assert engine.request.logits_processor is sentinel, "the batched backend dropped the constrained-decoding hook"


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(max_tokens=st.integers(min_value=1, max_value=8))
def test_the_chat_route_warns_when_a_reply_violates_its_schema(
    max_tokens: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from llm.serving.routers import chat

    request = ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content="hi")],
        max_tokens=max_tokens,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "Person",
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        },
    )
    monkeypatch.setattr(chat, "_validate_generation_bounds", lambda *args, **kwargs: None)
    monkeypatch.setattr(chat, "_response_format_processor", lambda request: None)
    monkeypatch.setattr(chat, "_validate_queue_has_capacity", lambda *args, **kwargs: None)
    monkeypatch.setattr(chat, "_token_count", lambda text: len(text))

    async def fake_pool(_fn, **_kwargs):
        return '{"name": 123}'  # valid JSON, violates the schema

    monkeypatch.setattr(chat, "run_in_threadpool", fake_pool)
    monkeypatch.setattr(chat, "inference_semaphore", None, raising=False)

    with caplog.at_level(logging.WARNING, logger="llm.serving.routers.chat"):
        response = asyncio.run(chat.chat_completions(request, config_=ServingConfig(), _api_key="test"))

    assert response.choices[0].message.content == '{"name": 123}'
    assert any("did not validate" in record.getMessage() for record in caplog.records), (
        "a schema-violating completion must produce a warning"
    )


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(compile_mode=st.sampled_from(["default", "reduce-overhead"]))
def test_a_cpu_model_is_compiled_when_requested(compile_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import llm.serving.loader as loader

    sentinel = object()
    calls: list[dict[str, object]] = []

    def fake_compile(_model: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(loader.torch, "compile", fake_compile)
    config = ServingConfig(compile_model=True, device="cpu", compile_mode=compile_mode)  # type: ignore[arg-type]
    assert loader._compile_if_requested(torch.nn.Linear(2, 2), config) is sentinel  # type: ignore[arg-type]
    assert calls, "compile_model=True was a silent no-op on CPU"


@settings(max_examples=20, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    start_pos=st.integers(min_value=-8, max_value=-1),
)
def test_a_negative_scalar_start_pos_is_rejected_before_any_write(batch: int, start_pos: int) -> None:
    cache = KVCache(max_batch_size=batch, max_seq_len=8, num_kv_heads=1, head_dim=2, device="cpu")
    k_new = torch.zeros(batch, 1, 1, 2)
    v_new = torch.zeros(batch, 1, 1, 2)
    with pytest.raises(ValueError, match="start_pos"):
        cache.update_at_indices(torch.arange(batch), k_new, v_new, start_pos=start_pos)


@settings(max_examples=10, deadline=None)
@given(from_checkpoint=st.booleans())
def test_a_restored_dpo_reference_is_not_overwritten_by_the_policy(from_checkpoint: bool) -> None:
    reference = torch.nn.Linear(2, 2)
    original = {name: value.clone() for name, value in reference.state_dict().items()}
    task = types.SimpleNamespace(ref_model=reference, _ref_from_checkpoint=from_checkpoint)
    policy = torch.nn.Linear(2, 2)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.fill_(5.0)

    DPOTask.on_checkpoint_loaded(task, policy)  # type: ignore[arg-type]
    expected = original if from_checkpoint else policy.state_dict()
    for name, value in reference.state_dict().items():
        assert torch.equal(value, expected[name]), (
            "a checkpoint-restored reference must keep its original base, not the moved policy"
        )


@settings(max_examples=5, deadline=None)
@given(scale=st.floats(min_value=0.1, max_value=2.0))
def test_the_dpo_reference_is_restored_from_checkpoint_state(scale: float) -> None:
    reference = torch.nn.Linear(2, 2)
    state = {
        REF_MODEL_STATE_KEY: {
            "weight": torch.full((2, 2), scale),
            "bias": torch.zeros(2),
        }
    }
    task = types.SimpleNamespace(ref_model=reference, _ref_from_checkpoint=False)
    DPOTask.load_checkpoint_state(task, state)  # type: ignore[arg-type]
    torch.testing.assert_close(reference.weight.detach(), torch.full((2, 2), scale))
    assert task._ref_from_checkpoint is True


@settings(max_examples=5, deadline=None)
@given(scale=st.floats(min_value=0.1, max_value=2.0))
def test_the_grpo_reference_is_restored_from_checkpoint_state(scale: float) -> None:
    reference = torch.nn.Linear(2, 2)
    state = {
        GRPO_REF_MODEL_STATE_KEY: {
            "weight": torch.full((2, 2), scale),
            "bias": torch.zeros(2),
        }
    }
    task = types.SimpleNamespace(_reference=reference, _ref_from_checkpoint=False)
    GRPOTask.load_checkpoint_state(task, state)  # type: ignore[arg-type]
    torch.testing.assert_close(reference.weight.detach(), torch.full((2, 2), scale))
    assert task._ref_from_checkpoint is True


class _FixedLogitsModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        _ = input_ids
        return self.logits


@settings(max_examples=15, deadline=None)
@given(seq_len=st.integers(min_value=2, max_value=5), vocab=st.sampled_from([3, 4]))
def test_the_multimodal_loss_compares_each_state_with_the_next_label(seq_len: int, vocab: int) -> None:
    labels = torch.arange(seq_len).remainder(vocab)
    logits = torch.full((1, seq_len, vocab), -5.0)
    for position in range(seq_len - 1):
        logits[0, position, labels[position + 1]] = 5.0
    logits[0, -1, (int(labels[0]) + 1) % vocab] = 5.0  # last row matches nothing correctly
    model = _FixedLogitsModel(logits)
    batch = {"input_ids": torch.zeros(1, seq_len, dtype=torch.long), "labels": labels, "modal_embeds": None}
    loss = MultimodalTask._multimodal_loss(None, batch, model, torch.nn.CrossEntropyLoss())  # type: ignore[arg-type]

    expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, vocab), labels[1:])
    torch.testing.assert_close(loss, expected)
    assert float(loss) < 0.02, "same-position labels give a large loss; the shift is missing"


@settings(max_examples=5, deadline=None)
@given(bits=st.sampled_from([4, 8]))
def test_qat_is_applied_after_a_peft_method(bits: int) -> None:
    config = Config(
        model=ModelConfig(vocab_size=16, hidden_size=8, num_layers=1, num_heads=1, max_seq_len=16),
        training=TrainingConfig(peft_method="lora", use_qat=True, qat_bits=bits),
    )
    task = types.SimpleNamespace(config=config, _apply_qat_if_enabled=LanguageModelingTask._apply_qat_if_enabled)
    model = LanguageModelingTask.build_model(task)  # type: ignore[arg-type]
    assert any(isinstance(module, FakeQuantLinear) for module in model.modules()), (
        "use_qat was swallowed whenever peft_method was set"
    )


class _RecordingSemaphore:
    def __init__(self) -> None:
        self.entered = 0

    async def __aenter__(self) -> _RecordingSemaphore:
        self.entered += 1
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False


@settings(
    max_examples=3,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(streamed_text=st.sampled_from(["hi", "hello"]))
def test_the_responses_stream_holds_the_inference_semaphore(
    streamed_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm.serving.routers import responses

    semaphore = _RecordingSemaphore()
    monkeypatch.setattr(responses, "inference_semaphore", semaphore, raising=False)
    monkeypatch.setattr(responses, "_sync_stream_generate", lambda **kwargs: (chunk for chunk in [streamed_text]))
    monkeypatch.setattr(responses, "config", ServingConfig(request_timeout=10.0))
    request = ResponsesRequest(model="m", input="hi")

    async def consume() -> list[str]:
        return [
            event
            async for event in responses._responses_stream_generator(
                request=request, prompt="hi", max_output_tokens=8, temperature=0.0
            )
        ]

    events = asyncio.run(consume())
    assert events, "the stream produced no SSE events"
    assert semaphore.entered == 1, "the streaming route did not take an inference slot"
