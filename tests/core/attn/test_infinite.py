"""Tests for the Infini-Attention compressive-memory slice (ROADMAP 15.1)."""

from __future__ import annotations

import torch

from llm.core.attn.infinite import InfiniMemory, feature_map, infinite_attention

T, D = 6, 8


def _segments(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    return torch.randn(T, D), torch.randn(T, D), torch.randn(T, D)


def test_fresh_memory_retrieves_zero():
    """An empty memory has no contexts to retrieve -> exactly zero; this is what
    makes a fresh Infini-Attention head behave like plain dense attention."""
    q, _, _ = _segments()
    mem = InfiniMemory(D, D)
    ctx = mem.retrieve(q[0])
    assert ctx.shape == (1, D)
    assert float(ctx.abs().sum()) == 0.0


def test_memory_state_shape_is_context_independent():
    """Compressive memory is a fixed [d_k, d_v] state regardless of how many
    tokens were written — the unbounded-context property."""
    _, k, v = _segments()
    mem = InfiniMemory(D, D)
    for i in range(0, T):
        mem.update(k[i : i + 1], v[i : i + 1])
    assert mem.M.shape == (D, D)
    assert mem.z.shape == (D,)
    assert float(mem.z.sum()) > 0.0
    # Writing more tokens grows no state.
    mem.update(k, v)
    assert mem.M.shape == (D, D)


def test_retrieval_equals_linear_attention_reference():
    """Memory retrieval is exactly the linear-attention weighted average of all
    accumulated values: sum phi(q.k_i) v_i / sum phi(q.k_i)."""
    q, k, v = _segments()
    mem = InfiniMemory(D, D)
    prefix = 4
    mem.update(k[:prefix], v[:prefix])

    phi_q = feature_map(q[5])
    ref_val = (phi_q @ (feature_map(k[:prefix]).transpose(0, 1) @ v[:prefix])) / (
        phi_q @ feature_map(k[:prefix]).sum(dim=0)
    )
    ctx = mem.retrieve(q[5])[0]
    assert torch.allclose(ctx, ref_val, atol=1e-4)
    # The retrieved vector is a convex-ish blend of the prefix values: norm-bounded.
    assert bool(torch.isfinite(ctx).all())


def test_beta_infinity_equals_dense_attention():
    """Pushing the gate to the dot side (sigmoid(beta)->1) reproduces plain
    dense attention over the current segment — Infini-Attention is a superset."""
    q, k, v = _segments()
    out, _ = infinite_attention(q, k, v, beta=500.0, causal=True)
    causal = torch.nn.functional.scaled_dot_product_attention(
        q[None, None, :, :], k[None, None, :, :], v[None, None, :, :], is_causal=True
    )[0, 0]
    assert torch.allclose(out, causal, atol=1e-5)

    out_full, _ = infinite_attention(q, k, v, beta=500.0, causal=False)
    full = torch.nn.functional.scaled_dot_product_attention(
        q[None, None, :, :], k[None, None, :, :], v[None, None, :, :]
    )[0, 0]
    assert torch.allclose(out_full, full, atol=1e-5)


def test_memory_gives_long_range_recall():
    """A value stored at an early position is recoverable by a far later query
    through the memory head even though causal dot attention can also see it —
    here with the gate pushed to memory the recalled value dominates."""
    _, k, v = _segments()
    # Plant a recognizable value at position 0.
    v0 = torch.zeros(D)
    v0[0] = 42.0
    v[0] = v0
    mem = InfiniMemory(D, D)
    # Seed memory with ALL past keys/values.
    mem.update(k, v)
    # The planted value contributes the single '42' scaled by its attended weight,
    # so querying near k0 recovers a value proportional to 42 -> nonzero.
    q_near = k[0:1].clone()
    near_val = mem.retrieve(q_near[0])[0]
    assert float(near_val[0]) > 1.0


def test_gradient_flow_is_finite():
    """Every state-machine op is differentiable: backward yields finite grads."""
    q = torch.randn(T, D, requires_grad=True)
    _, k, v = _segments()
    out, _ = infinite_attention(q, k, v, beta=0.0, causal=True)
    out.sum().backward()
    assert q.grad is not None
    assert bool(torch.isfinite(q.grad).all())
    assert bool(torch.isfinite(out).all())


# --- the retrieval denominator must stay in the autograd graph -------------
#
# ``retrieve`` normalises by ``phi_q @ z``, and ``z`` is built from the query
# itself in ``update``. Converting that dot product with ``float`` detached it:
# measured on a scalar input, the analytic gradient through the denominator came
# out as 1.379 while the numerical gradient was 0.238 -- a 5.8x error that no
# shape or value assertion could see, because the FORWARD result is identical.


def _retrieval_loss(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A scalar loss over ``retrieve`` that exercises the normalising denominator."""
    memory = InfiniMemory(D, D, dtype=torch.float64)
    memory.update(q, v)
    return (memory.retrieve(q[0]) ** 2).sum()


def test_retrieval_gradient_matches_the_numerical_one():
    """The gradient through ``phi_q @ z`` must actually flow.

    ``float(...)`` produced the same forward value while severing the graph, so
    a training run took a step the loss never justified. A finite-difference
    check is the only thing that catches this: every forward assertion in this
    file passes either way.
    """
    torch.manual_seed(0)
    base = torch.randn(3, D, dtype=torch.float64)
    v = torch.randn(3, D, dtype=torch.float64)

    q = base.clone().requires_grad_(True)
    _retrieval_loss(q, v).backward()
    assert q.grad is not None

    eps = 1e-6
    for index in ((0, 0), (1, 3), (2, D - 1)):
        plus = base.clone()
        minus = base.clone()
        plus[index] += eps
        minus[index] -= eps
        numeric = float((_retrieval_loss(plus, v) - _retrieval_loss(minus, v)) / (2 * eps))
        analytic = float(q.grad[index])
        assert abs(analytic - numeric) < 1e-6, (
            f"gradient at {index} is {analytic}, but the numerical one is {numeric}; "
            "the denominator was detached from the autograd graph"
        )


def test_retrieval_uses_a_tensor_denominator():
    """Structural guard: the value must not be converted to a Python float.

    The behavioural test above catches the regression; this one names the cause,
    because ``float(x)`` reads as harmless and is easy to reintroduce.
    """
    import inspect

    import llm.core.attn.infinite as infinite_module

    source = inspect.getsource(infinite_module.InfiniMemory.retrieve)
    assert "float(" not in source, "retrieve converts the denominator to a Python float, which detaches it"


def test_an_empty_memory_still_retrieves_exactly_zero():
    """The ``denom == 0`` short-circuit must survive the tensor change.

    ``item()`` is an explicit detach-to-Python and is correct here: that branch
    RETURNS a constant, so there is no gradient to keep.
    """
    mem = InfiniMemory(D, D)
    ctx = mem.retrieve(torch.randn(D))
    assert ctx.shape == (1, D)
    assert float(ctx.abs().sum()) == 0.0
