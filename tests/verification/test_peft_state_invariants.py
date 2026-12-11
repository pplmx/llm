"""Invariants for the PEFT enable/disable/merge state machines.

Evidence for PEFT-1..PEFT-3 in ``docs/verification/invariants.md``.

LoRA's merge folds ``B @ A * scaling`` into the base weight and sets
``scaling = 0`` so the wrapper still produces the same output; unmerge restores
the base weight and scaling. Both operations are idempotent, and the
disable/enable pair must nest (a second disable must not overwrite the saved
scaling with zero). The adapter bridge has the same nested-disable contract but
works by zeroing/restoring the up-projection.

Run with::

    uv run --frozen pytest tests/verification/test_peft_state_invariants.py -q
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from llm.core.adapter import AdapterLinear, disable_adapter, enable_adapter, merge_adapter, unmerge_adapter
from llm.core.lora import LoRALinear, disable_lora, enable_lora

pytestmark = pytest.mark.quick


def _lora_layer() -> LoRALinear:
    torch.manual_seed(0)
    base = nn.Linear(3, 4)
    layer = LoRALinear(base, rank=2, alpha=4.0)
    with torch.no_grad():
        layer.lora_A.normal_()
        layer.lora_B.normal_()
    return layer


def test_peft_lora_merge_and_unmerge_preserve_weights_and_output():
    """PEFT-1: merge = same output + folded weight; idempotent; unmerge restores.

    Sequence: pre-merge forward; merge (weight gains the delta, scaling -> 0,
    output unchanged); second merge (no weight change, snapshot unchanged);
    unmerge (base weight and scaling restored within float32 round-off, output
    equals pre-merge); second unmerge is a no-op; a fresh layer's unmerge
    (never merged) is a no-op.
    """
    layer = _lora_layer()
    x = torch.randn(2, 3)
    original_weight = layer.base_layer.weight.detach().clone()
    original_scaling = layer.scaling
    before = layer(x).detach().clone()
    assert layer._merged_scaling is None

    layer.merge_weights()
    assert layer.scaling == 0.0
    assert layer._merged_scaling == original_scaling
    assert not torch.equal(layer.base_layer.weight, original_weight), "merge did not fold the delta"
    assert torch.allclose(layer(x), before, atol=1e-6)

    merged_weight = layer.base_layer.weight.detach().clone()
    layer.merge_weights()  # idempotent
    assert torch.equal(layer.base_layer.weight, merged_weight), "a second merge re-folded the delta"
    assert layer._merged_scaling == original_scaling
    assert layer.scaling == 0.0

    layer.unmerge_weights()
    assert layer._merged_scaling is None
    assert layer.scaling == original_scaling
    assert torch.allclose(layer.base_layer.weight, original_weight, atol=1e-6)
    assert torch.allclose(layer(x), before, atol=1e-6)
    layer.unmerge_weights()  # no-op, keeps the restored state
    assert torch.allclose(layer.base_layer.weight, original_weight, atol=1e-6)

    fresh = _lora_layer()
    fresh.unmerge_weights()
    assert fresh._merged_scaling is None


def test_peft_lora_disable_enable_nests_and_a_merged_layer_is_frozen():
    """PEFT-2: nested disable keeps the first snapshot; merged layers are inert.

    disable twice -> scaling stays 0 and the saved scaling is the ORIGINAL value
    (not 0); enable restores it and clears the snapshot; a second enable is a
    no-op. For a merged layer, disable/enable must not resurrect or zero the
    adapter (merge owns the snapshot): merging then disabling leaves scaling 0
    and the merge snapshot intact, and unmerge still restores the adapter.
    """
    layer = _lora_layer()
    x = torch.randn(2, 3)
    original_scaling = layer.scaling
    before = layer(x).detach().clone()

    disable_lora(layer)
    disable_lora(layer)
    assert layer.scaling == 0.0
    assert getattr(layer, "_original_scaling", None) == original_scaling, "nested disable overwrote the snapshot"
    assert torch.equal(layer(x), layer.base_layer(x)), "a disabled layer still applied the adapter"
    enable_lora(layer)
    assert layer.scaling == original_scaling
    assert getattr(layer, "_original_scaling", None) is None
    assert torch.allclose(layer(x), before, atol=1e-6)
    enable_lora(layer)  # idempotent
    assert layer.scaling == original_scaling

    merged = _lora_layer()
    merged.merge_weights()
    disabling = merged.scaling  # 0 after merge
    disable_lora(merged)
    assert merged.scaling == disabling
    assert merged._merged_scaling is not None
    enable_lora(merged)
    assert merged.scaling == disabling, "enable after a merged disable resurrected the adapter"
    merged.unmerge_weights()
    assert merged.scaling != disabling
    assert merged._merged_scaling is None


def test_peft_adapter_disable_enable_nests_and_restores_the_up_projection():
    """PEFT-3: nested adapter disable restores the trained up-projection; no-ops.

    disable twice must snapshot the trained up weight/bias only on the first
    call (the second must not overwrite the snapshot with zeros); enable
    restores them exactly, the forward equals the pre-disable output, a second
    enable is a no-op, and merge/unmerge are the documented no-ops.
    """
    torch.manual_seed(0)
    adapter = AdapterLinear(nn.Linear(3, 4), bottleneck_dim=2)
    with torch.no_grad():
        adapter.up.weight.normal_()
        adapter.up.bias.normal_()
    x = torch.randn(2, 3)
    before = adapter(x).detach().clone()
    trained_weight = adapter.up.weight.detach().clone()
    trained_bias = adapter.up.bias.detach().clone()

    disable_adapter(adapter)
    disable_adapter(adapter)
    assert torch.equal(adapter.up.weight, torch.zeros_like(adapter.up.weight))
    assert torch.equal(adapter.up.bias, torch.zeros_like(adapter.up.bias))
    assert torch.equal(adapter._original_up_weight, trained_weight), "nested disable lost the snapshot"

    enable_adapter(adapter)
    assert torch.equal(adapter.up.weight, trained_weight)
    assert torch.equal(adapter.up.bias, trained_bias)
    assert not hasattr(adapter, "_original_up_weight")
    assert torch.allclose(adapter(x), before, atol=1e-6)
    enable_adapter(adapter)  # no-op
    assert torch.equal(adapter.up.weight, trained_weight)

    weight_before_merge = adapter.base_layer.weight.detach().clone()
    up_before_merge = adapter.up.weight.detach().clone()
    merge_adapter(adapter)
    unmerge_adapter(adapter)
    assert torch.equal(adapter.base_layer.weight, weight_before_merge)
    assert torch.equal(adapter.up.weight, up_before_merge)
