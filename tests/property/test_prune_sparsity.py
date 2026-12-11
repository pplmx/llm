"""Property tests for model-wide sparsity reporting.

Bug (guard ``prune-whole-model``, commit ``bd17c7fd``): ``compute_sparsity``
iterated only over ``PrunedLinear`` modules, so the denominator was the
selected subset. With ``--target-modules`` it reported the subset's sparsity as
the model's: measured on a 2-layer model, pruning only ``qkv_proj`` at ratio 0.5
reported **50.00%** when the model was **11.54%** sparse (4.3x inflated).

The property: the reported fraction is zeros over ALL linear parameters in the
model, so adding an untouched dense layer must lower it and a model with no
pruned layers must report exactly zero.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.quantization.prune import PrunedLinear, compute_sparsity


@st.composite
def _model_with_dense_sibling(draw: st.DrawFn) -> tuple[torch.nn.Module, float, float, float]:
    rows = draw(st.integers(min_value=2, max_value=5))
    cols = draw(st.integers(min_value=2, max_value=5))
    dropped = draw(st.integers(min_value=1, max_value=rows * cols - 1))
    dense_rows = draw(st.integers(min_value=1, max_value=4))
    dense_cols = draw(st.integers(min_value=1, max_value=4))

    weight = torch.linspace(-2.0, 2.0, rows * cols).reshape(rows, cols)
    mask = torch.ones(rows, cols)
    mask.reshape(-1)[:dropped] = 0.0
    pruned = PrunedLinear(rows, cols, weight=weight, bias=None, weight_mask=mask, method="magnitude")
    dense = torch.nn.Linear(dense_cols, dense_rows)
    model = torch.nn.Sequential(pruned, dense)
    return model, float(dropped), float(pruned.weight.numel()), float(dense.weight.numel())


@settings(max_examples=60, deadline=None)
@given(_model_with_dense_sibling())
def test_sparsity_counts_every_linear_in_the_model(case: tuple[torch.nn.Module, float, float, float]) -> None:
    model, dropped, pruned_total, _dense = case
    linear_totals = sum(
        module.weight.numel() for module in model.modules() if isinstance(module, (torch.nn.Linear, PrunedLinear))
    )
    zeros = 0
    for module in model.modules():
        if isinstance(module, PrunedLinear):
            zeros += int((module.weight_mask == 0).sum())
    expected = zeros / linear_totals
    reported = compute_sparsity(model)
    assert reported == pytest.approx(expected), (
        f"reported {reported:.4f} against the model-wide {expected:.4f}; subset denominator inflates it"
    )
    if dropped < pruned_total:
        assert reported < dropped / pruned_total, "an untouched dense layer must lower the model-wide fraction"


@settings(max_examples=20, deadline=None)
@given(st.integers(min_value=1, max_value=4), st.integers(min_value=1, max_value=4))
def test_a_model_without_pruned_layers_is_zero_sparse(rows: int, cols: int) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(cols, rows), torch.nn.Linear(rows, cols))
    assert compute_sparsity(model) == 0.0
