"""The ``target_modules`` flag must mean one thing across the whole family.

Seven call sites had accumulated three different rules — substring (``prune`` /
``lowrank``), suffix (``fake_quant``), and exact full name (``fp8`` / ``gptq`` /
``awq`` / ``smooth``). Measured: ``--target-modules proj`` compressed two layers
through ``llm prune`` and raised ``target_modules ['proj'] matched no nn.Linear``
through ``llm quantize fp8``. Same flag, same help text, opposite outcome.

These tests pin the shared rule and then check that each public entry point
actually uses it, so a future call site cannot reintroduce its own.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from llm.quantization.targets import matches_target, select_target_modules

pytestmark = pytest.mark.quick


class _TwoProj(nn.Module):
    """Two layers whose names share the substring ``proj`` and neither is exactly it."""

    def __init__(self) -> None:
        super().__init__()
        self.qkv_proj = nn.Linear(8, 8)
        self.out_proj = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.qkv_proj(x))


# --- the rule itself -------------------------------------------------------


def test_no_filter_selects_everything():
    assert matches_target("anything", None)
    assert matches_target("anything", [])
    assert matches_target("anything", ())


def test_a_substring_selects():
    assert matches_target("transformer_blocks.0.self_attn.qkv_proj", ["qkv_proj"])
    assert matches_target("transformer_blocks.0.self_attn.qkv_proj", ["proj"])
    assert matches_target("transformer_blocks.0.self_attn.qkv_proj", ["self_attn"])


def test_an_exact_full_name_is_also_a_substring_of_itself():
    """The documented exact-name form keeps working."""
    name = "transformer_blocks.3.self_attn.qkv_proj"
    assert matches_target(name, [name])


def test_a_non_match_is_refused():
    assert not matches_target("qkv_proj", ["fc1"])


# --- the shared selector ---------------------------------------------------


def test_selection_returns_every_matching_layer():
    model = _TwoProj()
    selected = select_target_modules(model.named_modules(), ["proj"], what="nn.Linear")

    assert sorted(name for name, _ in selected) == ["out_proj", "qkv_proj"]


def test_an_empty_selection_refuses_and_names_the_available_layers():
    """A filter matching nothing is a configuration error, not an empty success."""
    model = _TwoProj()

    with pytest.raises(ValueError, match=r"matched no nn\.Linear") as excinfo:
        select_target_modules(model.named_modules(), ["fc1"], what="nn.Linear")

    message = str(excinfo.value)
    assert "qkv_proj" in message, "the error must show what the model actually has"
    assert "substring" in message, "the error must state the matching rule"


# --- every public entry point uses the same rule ---------------------------


def _quantized_names(model: nn.Module, kind: type) -> list[str]:
    return sorted(name for name, m in model.named_modules() if isinstance(m, kind))


def test_prune_and_fp8_select_the_same_layers_for_the_same_flag():
    """The exact pair that disagreed before."""
    from llm.quantization.fp8 import Fp8Config, Fp8QuantizedLinear, quantize_model_fp8
    from llm.quantization.prune import PrunedLinear, PruningConfig, prune_model

    pruned = _TwoProj()
    prune_model(pruned, PruningConfig(ratio=0.5, target_modules=["proj"]))

    quantized = _TwoProj()
    calibration = (torch.randn(2, 8) for _ in range(2))
    quantize_model_fp8(quantized, calibration, Fp8Config(activation="dynamic"), target_modules=["proj"])

    assert _quantized_names(pruned, PrunedLinear) == _quantized_names(quantized, Fp8QuantizedLinear)


def test_gptq_awq_smooth_accept_a_partial_name():
    """These three required an exact full name and refused a suffix."""
    import inspect

    for module_name in ("gptq", "awq", "smooth"):
        module = __import__(f"llm.quantization.{module_name}", fromlist=["x"])
        source = inspect.getsource(module)
        assert "select_target_modules" in source, f"{module_name} still implements its own target_modules matching"


def test_fake_quant_matches_a_prefix_not_only_a_suffix():
    """QAT matched by suffix, so a dotted prefix selected nothing."""
    from llm.quantization.fake_quant import FakeQuantLinear, apply_fake_quant

    model = _TwoProj()
    apply_fake_quant(model, target_modules=["qkv"])

    assert isinstance(model.qkv_proj, FakeQuantLinear)
    assert not isinstance(model.out_proj, FakeQuantLinear)


def test_lowrank_selects_by_substring_like_prune():
    from llm.quantization.lowrank import LowRankConfig, LowRankLinear, decompose_model

    model = _TwoProj()
    decompose_model(model, LowRankConfig(rank=2, target_modules=["proj"]))

    assert sorted(_quantized_names(model, LowRankLinear)) == ["out_proj", "qkv_proj"]
