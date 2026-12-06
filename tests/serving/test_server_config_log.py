"""The startup `server_config` line must describe the RUNNING model.

Operators use this line for incident triage, and every other serving test
monkeypatches `_log_server_config` away, so nothing had ever asserted its
contents. Measured on a checkpoint trained at `max_seq_len=16`: the line
reported 128 — the `ServingConfig` default — while the model actually ran at 16,
because the architecture comes from the checkpoint's sidecar and `ServingConfig`
only supplies fallbacks. That is the one number an operator compares when a
prompt is rejected for exceeding the context window.
"""

from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn

from llm.serving.api import _attention_impl_of, _log_server_config
from llm.serving.config import ServingConfig

pytestmark = pytest.mark.quick


class _FakeService:
    """Only the attribute `_log_server_config` reads."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model


class _Block(nn.Module):
    def __init__(self, attn: nn.Module) -> None:
        super().__init__()
        self.self_attn = attn


class _Model(nn.Module):
    """A model-shaped object whose geometry differs from the ServingConfig."""

    def __init__(self, *, max_seq_len: int, attn_name: str = "MultiHeadAttention") -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        attn = nn.Identity()
        attn.__class__ = type(attn_name, (nn.Identity,), {})
        self.transformer_blocks = nn.ModuleList([_Block(attn)])
        self.linear = nn.Linear(4, 4)


def _captured_extra(caplog, model: nn.Module, config: ServingConfig) -> dict:
    with caplog.at_level(logging.INFO, logger="llm.serving.api"):
        _log_server_config(_FakeService(model), config)  # type: ignore[arg-type]
    for record in caplog.records:
        if getattr(record, "event", None) == "server_config":
            return record.__dict__
    raise AssertionError("no server_config record was emitted")


def test_the_log_reports_the_models_context_not_the_configs(caplog):
    """The loaded checkpoint's geometry wins; the request is kept visible."""
    model = _Model(max_seq_len=16)
    config = ServingConfig(max_seq_len=128)

    extra = _captured_extra(caplog, model, config)

    assert extra["max_seq_len"] == 16, "the log reported the ServingConfig default, not the model"
    assert extra["max_seq_len_requested"] == 128, "the requested value must stay visible when it differs"


def test_the_log_matches_the_config_when_they_agree(caplog):
    model = _Model(max_seq_len=64)
    config = ServingConfig(max_seq_len=64)

    extra = _captured_extra(caplog, model, config)

    assert extra["max_seq_len"] == 64
    assert extra["max_seq_len_requested"] == 64


def test_the_log_reports_the_models_attention_impl(caplog):
    """The backend comes from the checkpoint too, so the config's value can be wrong."""
    model = _Model(max_seq_len=32, attn_name="MultiLatentAttention")
    config = ServingConfig(attn_impl="mha")

    extra = _captured_extra(caplog, model, config)

    assert extra["attn_impl"] == "mla"


def test_an_unrecognised_backend_falls_back_to_the_config(caplog):
    model = _Model(max_seq_len=32, attn_name="SomethingElse")
    config = ServingConfig(attn_impl="mha")

    extra = _captured_extra(caplog, model, config)

    assert extra["attn_impl"] == "mha"


@pytest.mark.parametrize(
    ("class_name", "expected"),
    [("MultiHeadAttention", "mha"), ("MultiLatentAttention", "mla"), ("FlashAttention", "flash_attn")],
)
def test_attention_impl_mapping(class_name: str, expected: str):
    assert _attention_impl_of(_Model(max_seq_len=8, attn_name=class_name)) == expected


def test_a_model_without_blocks_reports_nothing(caplog):
    """A dummy / non-decoder model must not crash the startup log."""
    model = nn.Linear(4, 4)
    config = ServingConfig(max_seq_len=32, attn_impl="mha")

    extra = _captured_extra(caplog, model, config)

    assert extra["attn_impl"] == "mha"
    # No max_seq_len attribute: the config value is the only thing available.
    assert extra["max_seq_len"] == 32


def test_the_api_key_is_never_logged(caplog):
    """Only whether one is set."""
    model = _Model(max_seq_len=8)
    config = ServingConfig(api_key="super-secret-value")

    extra = _captured_extra(caplog, model, config)

    assert extra["api_key_set"] is True
    assert "super-secret-value" not in repr(extra)


# --- a shut-down service must say so, not raise AttributeError -------------
#
# `ServingGenerationService.model` is annotated `DecoderModel | None` because
# `shutdown()` sets it to None so a stopped server does not keep a GPU
# allocation alive. The annotation used to claim `DecoderModel` and silence the
# assignment with a bare ignore-comment, so nothing downstream handled the None
# case: calling `generate()` after shutdown hit
# `'NoneType' object has no attribute ...` instead of a message saying what
# happened.


class _RecordingBackend:
    """Stands in for a real backend so the test isolates the model guard.

    With ``backend=None`` Python binds ``self.backend.generate`` BEFORE
    evaluating ``self._require_model()``, so the AttributeError names the
    backend and says nothing about the shutdown. A present backend makes the
    argument evaluate left-to-right as intended.
    """

    def __init__(self) -> None:
        self.calls: list = []

    def generate(self, model, tokenizer, prompt, config, *, request_id=None):
        self.calls.append(("generate", model))
        return "ok"

    def stream(self, model, tokenizer, prompt, config, *, request_id=None):
        self.calls.append(("stream", model))
        yield "ok"


def test_generate_after_shutdown_raises_a_clear_error():
    from llm.serving.generation_service import ServingGenerationService

    backend = _RecordingBackend()
    service = ServingGenerationService(
        model=None,
        tokenizer=None,
        backend=backend,  # type: ignore[arg-type] - the protocol subset this test needs
        device=torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match="has been shut down"):
        service.generate("hi", max_new_tokens=4)
    assert backend.calls == [], "the backend must not be reached without a model"


def test_stream_after_shutdown_raises_a_clear_error():
    from llm.serving.generation_service import ServingGenerationService

    backend = _RecordingBackend()
    service = ServingGenerationService(
        model=None,
        tokenizer=None,
        backend=backend,  # type: ignore[arg-type]
        device=torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match="has been shut down"):
        next(iter(service.stream("hi", max_new_tokens=4)))
    assert backend.calls == []


def test_shutdown_then_require_model_reports_the_shutdown():
    from llm.serving.generation_service import ServingGenerationService

    service = ServingGenerationService(
        model=torch.nn.Linear(2, 2),  # type: ignore[arg-type] - only presence matters here
        tokenizer=None,
        backend=None,  # type: ignore[arg-type]
        device=torch.device("cpu"),
    )
    assert service._require_model() is service.model

    service.shutdown()

    assert service.model is None, "shutdown must release the reference"
    with pytest.raises(RuntimeError, match="has been shut down"):
        service._require_model()
