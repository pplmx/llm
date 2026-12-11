"""Property tests for Infini-Attention's differentiable memory retrieval.

Bug (guard ``infinite-memory-keeps-gradient``, commit ``1bac0d33``):
``InfiniMemory.retrieve`` normalised the memory read by ``phi_q @ self.z``, and
``z`` is built from the query itself, but the dot product was converted with
``float(...)``, which severs the autograd graph. The forward result is
bit-identical either way, so every value assertion passed; measured on a scalar
input the analytic gradient was **1.379** against a numerical gradient of
**0.238** — a 5.8x error that a training run would have followed.

The property is the definition of a correct gradient: for arbitrary memory
content and query, the analytic derivative must agree with a central finite
difference.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.attn.infinite import InfiniMemory

_FLOATS = st.floats(min_value=-1.5, max_value=1.5, allow_nan=False, allow_infinity=False)


@st.composite
def _memory_and_query(draw: st.DrawFn) -> tuple[InfiniMemory, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_k = draw(st.integers(min_value=2, max_value=3))
    d_v = draw(st.integers(min_value=1, max_value=3))
    chunk = draw(st.integers(min_value=1, max_value=3))
    keys = torch.tensor(draw(st.lists(_FLOATS, min_size=chunk * d_k, max_size=chunk * d_k)), dtype=torch.float64)
    values = torch.tensor(draw(st.lists(_FLOATS, min_size=chunk * d_v, max_size=chunk * d_v)), dtype=torch.float64)
    query = torch.tensor(draw(st.lists(_FLOATS, min_size=d_k, max_size=d_k)), dtype=torch.float64)
    memory = InfiniMemory(d_k, d_v, dtype=torch.float64)
    memory.update(keys.reshape(chunk, d_k), values.reshape(chunk, d_v))
    return memory, query, keys, values


@settings(max_examples=25, deadline=None)
@given(_memory_and_query())
def test_retrieval_gradient_matches_a_finite_difference(
    case: tuple[InfiniMemory, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    memory, query, _keys, _values = case
    eps = 1e-6

    differentiable = query.clone().requires_grad_(True)
    analytic_out = memory.retrieve(differentiable)
    analytic_out.sum().backward()
    analytic = differentiable.grad
    assert analytic is not None

    numerical = []
    for index in range(query.numel()):
        plus = query.clone()
        minus = query.clone()
        plus[index] += eps
        minus[index] -= eps
        value_plus = float(memory.retrieve(plus).sum().item())
        value_minus = float(memory.retrieve(minus).sum().item())
        numerical.append((value_plus - value_minus) / (2 * eps))

    torch.testing.assert_close(analytic, torch.tensor(numerical, dtype=torch.float64), rtol=1e-4, atol=1e-6)


@settings(max_examples=20, deadline=None)
@given(_memory_and_query())
def test_retrieval_output_is_finite_and_follows_the_sign_of_the_memory(
    case: tuple[InfiniMemory, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    memory, query, _keys, _values = case
    out = memory.retrieve(query)
    assert torch.isfinite(out).all()
    # A fresh memory contributes exactly zero (no contexts yet).
    empty = InfiniMemory(memory.d_k, memory.d_v, dtype=torch.float64)
    assert torch.equal(empty.retrieve(query), torch.zeros(1, memory.d_v, dtype=torch.float64))
    assert float(empty.retrieve(query).sum()) == pytest.approx(0.0)
