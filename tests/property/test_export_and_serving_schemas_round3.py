"""Property tests for the trace-export cache wrapper and serving penalty schemas.

Bugs:

* commit ``0778cff2`` — trace-based exporters (ONNX / TorchScript) call
  ``model(input_ids, use_cache=False)`` and need a single-tensor output, but
  nothing forced that contract; the wrapper was added so the tracer does not
  record KV-cache boolean conditionals or shape expressions.
* commit ``60c8dcb2`` — ``GenerationRequest`` / ``BatchGenerationRequest`` lacked
  ``presence_penalty`` while ``ChatCompletionRequest`` had it, so a client could
  send the field to one endpoint and have it silently ignored on the batched
  endpoints (the older ``logit_bias`` equivalent had the same fate).
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.export._wrapper import ExportCacheWrapper
from llm.serving.schemas import BatchGenerationRequest, ChatCompletionRequest, ChatMessage, GenerationRequest


class _RecordingModel(torch.nn.Module):
    """Real ``nn.Module`` that records how the exporter called it."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[bool] = []
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor, use_cache: bool = True) -> object:
        self.calls.append(use_cache)
        batch = int(input_ids.shape[0])
        logits = torch.zeros(batch, 1, dtype=torch.float32)
        if use_cache:
            return logits, {"cache": "present"}
        return logits


@settings(max_examples=40, deadline=None)
@given(batch=st.integers(min_value=1, max_value=4), length=st.integers(min_value=1, max_value=6))
def test_the_export_wrapper_forces_use_cache_false_and_unwraps(batch: int, length: int) -> None:
    model = _RecordingModel()
    wrapper = ExportCacheWrapper(model)
    input_ids = torch.zeros(batch, length, dtype=torch.long)

    output = wrapper(input_ids)
    assert isinstance(output, torch.Tensor), "a traced exporter needs one tensor, not the (logits, kv) tuple"
    assert output.shape[0] == batch
    assert model.calls == [False], f"the wrapper must call use_cache=False, saw {model.calls}"


@settings(max_examples=60, deadline=None)
@given(
    value=st.one_of(
        st.floats(min_value=-2.0, max_value=2.0),
        st.floats(min_value=2.0001, max_value=10.0),
        st.floats(min_value=-10.0, max_value=-2.0001),
    )
)
def test_every_generation_endpoint_accepts_presence_penalty(value: float) -> None:
    """The OpenAI-compatible knob must exist on every generation request model."""
    requests = [
        (GenerationRequest, {"prompt": "hello"}),
        (BatchGenerationRequest, {"prompts": ["hello"]}),
        (
            ChatCompletionRequest,
            {"model": "llm", "messages": [ChatMessage(role="user", content="hi")]},
        ),
    ]
    for request_class, kwargs in requests:
        if -2.0 <= value <= 2.0:
            request = request_class(**kwargs, presence_penalty=value)
            assert request.presence_penalty == pytest.approx(value), f"{request_class.__name__} dropped the field"
        else:
            with pytest.raises(ValueError, match=r"presence_penalty|less than|greater than"):
                request_class(**kwargs, presence_penalty=value)


def test_presence_penalty_defaults_to_the_openai_no_op() -> None:
    assert GenerationRequest(prompt="hello").presence_penalty == 0.0
    assert BatchGenerationRequest(prompts=["hello"]).presence_penalty == 0.0
