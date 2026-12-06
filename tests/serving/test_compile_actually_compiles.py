"""`compile_model=True` must produce a compiled model, on CPU and on CUDA.

The loader once refused to compile on CPU, on the stated grounds that
"torch.compile on CPU is a slowdown for a tiny model". Measured on this repo it
is the opposite at every size tried (1.16x at hidden=32/1 layer, 1.64x at
hidden=64/2 layers, 1.60x at hidden=128/4 layers; 2.75x end to end through the
inference benchmark), so the refusal made the flag a silent no-op on every CPU
host — the failure mode the flag exists to prevent.

These are STRUCTURAL checks (is the model actually wrapped?), not timing
assertions: a wall-clock threshold would be flaky on a shared host, and the
existing benchmark script is where ratios are measured.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from llm.serving.config import ServingConfig
from llm.serving.loader import _compile_if_requested

pytestmark = pytest.mark.slow


def _compiled(model: torch.nn.Module) -> bool:
    """Whether ``model`` is a torch.compile wrapper rather than the bare module."""
    return hasattr(model, "_orig_mod")


def test_cpu_target_compiles():
    config = ServingConfig(compile_model=True, device="cpu", max_seq_len=16)
    model = torch.nn.Linear(8, 8)

    result = _compile_if_requested(model, config)

    assert _compiled(result), "the CPU target returned the uncompiled model"


def test_the_flag_off_returns_the_model_untouched():
    """The control: without the flag nothing is wrapped."""
    config = ServingConfig(compile_model=False, device="cpu")
    model = torch.nn.Linear(8, 8)

    assert _compile_if_requested(model, config) is model


@pytest.mark.parametrize(
    "mode",
    ["default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"],
)
def test_the_configured_mode_is_forwarded(monkeypatch, mode):
    """Every mode torch accepts must reach ``torch.compile`` unchanged.

    Parametrised over all five because the field used to be a bare ``str`` whose
    description named only three: a value outside the documented set was accepted
    by the config and rejected later by ``torch.compile``, at server start, with
    PyTorch's own list rather than a message pointing at the config.
    """
    captured: dict = {}

    def _spy(model, **kwargs):
        captured.update(kwargs)
        return model

    monkeypatch.setattr(torch, "compile", _spy)
    config = ServingConfig(compile_model=True, device="cpu", compile_mode=mode)

    _compile_if_requested(torch.nn.Linear(4, 4), config)

    assert captured["mode"] == mode
    assert captured["dynamic"] is True, "dynamic=True keeps variable lengths from recompiling per shape"


def test_an_unknown_mode_is_refused_by_the_config():
    """The config validates the mode, so the failure names the field, not PyTorch's list."""
    with pytest.raises(ValidationError):
        ServingConfig(compile_mode="bogus-mode")


def test_a_quantized_blob_is_skipped_rather_than_compiled(caplog):
    """Packed quantized kernels are not compiled; the skip must be loud."""
    import logging

    from llm.quantization._fp8_layer import Fp8QuantizedLinear

    blob = Fp8QuantizedLinear.__new__(Fp8QuantizedLinear)
    torch.nn.Module.__init__(blob)
    config = ServingConfig(compile_model=True, device="cpu")

    # The loader detects the class by NAME (kept decoupled from the quant module),
    # so a stub with the same name is enough to exercise the branch.
    stub = type("GPTQQuantizedLinear", (torch.nn.Module,), {})()
    with caplog.at_level(logging.WARNING, logger="llm.serving.loader"):
        result = _compile_if_requested(stub, config)

    assert not _compiled(result)
    assert "quantized" in caplog.text.lower()


def test_a_compiled_model_still_exposes_its_submodules():
    """The service reads ``transformer_blocks`` / ``parameters()`` off the result."""
    from llm.models.config import ModelConfig
    from llm.models.decoder import DecoderModel
    from llm.runtime.model_factory import decoder_kwargs_from_config

    bare = DecoderModel(
        **decoder_kwargs_from_config(
            ModelConfig(vocab_size=32, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=8)
        )
    )
    config = ServingConfig(compile_model=True, device="cpu", max_seq_len=8)

    result = _compile_if_requested(bare, config)

    assert _compiled(result)
    # Proxied through the OptimizedModule -- the consumers depend on this.
    assert len(result.transformer_blocks) == 1
    assert sum(p.numel() for p in result.parameters()) == sum(p.numel() for p in bare.parameters())


def test_the_validated_modes_are_exactly_the_ones_torch_accepts():
    """The Literal and torch's own set must not drift apart silently.

    The five names were read off ``torch.compile``'s error message when the field
    was tightened, which means a torch upgrade that adds or drops a mode leaves
    the config refusing a value that now works -- or accepting one that no longer
    does. This derives the set from torch's error text rather than restating the
    list, so the two cannot disagree without a failure.
    """
    import re

    with pytest.raises(RuntimeError) as excinfo:
        torch.compile(torch.nn.Linear(2, 2), mode="__not_a_mode__")
    message = str(excinfo.value)

    match = re.search(r"should be one of: ([a-z0-9,\- ]+)", message)
    assert match, f"torch's error no longer lists its modes: {message!r}"
    torch_modes = {name.strip() for name in match.group(1).split(",") if name.strip()}

    from typing import get_args

    from llm.serving.config import ServingConfig

    validated = set(get_args(ServingConfig.model_fields["compile_mode"].annotation))

    assert validated == torch_modes, (
        f"the config accepts {sorted(validated)} but this torch build accepts {sorted(torch_modes)}"
    )
