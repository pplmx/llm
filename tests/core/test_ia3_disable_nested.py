"""Regression for nested ``disable_ia3`` calls losing the trained scale.

``disable_ia3`` must snapshot ``ia3_l`` only on the first disable. Re-snapshotting
on every call stored the active ones, and ``enable_ia3`` then restored ones —
silently discarding the trained scale (DEF-8).
"""

from __future__ import annotations

import torch

from llm.core.ia3 import IA3Linear, disable_ia3, enable_ia3


def _layer() -> IA3Linear:
    layer = IA3Linear(torch.nn.Linear(3, 2))
    with torch.no_grad():
        layer.ia3_l.copy_(torch.tensor([2.0, 3.0]))
    return layer


def test_nested_disable_restores_the_trained_scale() -> None:
    layer = _layer()
    original = layer.ia3_l.detach().clone()

    disable_ia3(layer)
    disable_ia3(layer)
    assert torch.equal(layer.ia3_l, torch.ones_like(layer.ia3_l))

    enable_ia3(layer)
    assert torch.equal(layer.ia3_l, original)


def test_disable_then_enable_then_disable_again_still_snapshots() -> None:
    layer = _layer()
    original = layer.ia3_l.detach().clone()

    disable_ia3(layer)
    enable_ia3(layer)
    with torch.no_grad():
        layer.ia3_l.copy_(torch.tensor([5.0, 7.0]))
    disable_ia3(layer)
    enable_ia3(layer)

    assert not torch.equal(layer.ia3_l, original)
    assert torch.equal(layer.ia3_l, torch.tensor([5.0, 7.0]))


def test_merged_wrapper_disable_is_a_noop_and_unmerge_restores_the_scale() -> None:
    layer = _layer()
    original = layer.ia3_l.detach().clone()
    before_weight = layer.base_layer.weight.detach().clone()

    layer.merge_weights()
    disable_ia3(layer)  # merged wrapper is already identity; must not snapshot ones
    enable_ia3(layer)
    layer.unmerge_weights()

    assert torch.equal(layer.ia3_l, original)
    assert torch.allclose(layer.base_layer.weight, before_weight, atol=1e-6)


def test_merge_while_disabled_is_a_noop_and_unmerge_restores_the_scale() -> None:
    """Merging a disabled IA³ layer must not fold ones or drop its snapshot."""
    layer = _layer()
    x = torch.tensor([[1.0, -2.0, 3.0]])
    before = layer(x).detach().clone()
    before_weight = layer.base_layer.weight.detach().clone()
    original = layer.ia3_l.detach().clone()

    disable_ia3(layer)
    layer.merge_weights()
    assert layer._merged_ia3_l is None
    assert torch.equal(layer.base_layer.weight, before_weight)
    enable_ia3(layer)
    layer.unmerge_weights()

    assert torch.equal(layer.ia3_l, original)
    assert torch.allclose(layer.base_layer.weight, before_weight)
    assert torch.allclose(layer(x), before, atol=1e-6)
