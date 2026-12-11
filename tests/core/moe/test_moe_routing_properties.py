"""Property tests for MoE routing semantics.

These pin the contract the vectorized router must preserve. The router used to
build per-expert Python lists with one ``.item()`` per (token, slot) pair; the
rewrite selects and scatters in bulk. Two defects motivated the properties
below:

- The old ``x.view(-1, hidden_size)`` rejected non-contiguous inputs, so a
  caller that transposed before the block got a ``RuntimeError``. The
  implementation contract is shape-based, not stride-based.
- Routing is per token: the gate sees one row at a time, so permuting the
  token order must permute the output rows and nothing else. This is what makes
  batch/shape flattening legal and what a sparse expert cache relies on.

Every assertion here is a general law over generated inputs. The reference
test recomputes the definition (top-k gate weights applied to expert outputs)
instead of calling the router's internal helpers.
"""

from __future__ import annotations

import hypothesis
import hypothesis.strategies as st
import torch

from llm.core.moe.moe import MoE

# Small dimensions keep each example well under the suite's 2s budget; the laws
# do not depend on absolute size.
MAX_BATCH = 3
MAX_SEQ = 4
MAX_EXPERTS = 4
MAX_HIDDEN = 16


def _build_moe(hidden_size: int, num_experts: int, top_k: int) -> MoE:
    torch.manual_seed(0)
    module = MoE(
        hidden_size=hidden_size,
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=hidden_size,
        dropout_p=0.0,
        bias=False,
        device="cpu",
        dtype=torch.float32,
    )
    module.eval()
    return module


@hypothesis.settings(max_examples=20, deadline=None)
@hypothesis.given(
    batch_size=st.integers(min_value=1, max_value=MAX_BATCH),
    seq_len=st.integers(min_value=1, max_value=MAX_SEQ),
    hidden_size=st.integers(min_value=8, max_value=MAX_HIDDEN).filter(lambda value: value % 2 == 0),
    num_experts=st.integers(min_value=2, max_value=MAX_EXPERTS),
    top_k=st.integers(min_value=1, max_value=MAX_EXPERTS),
)
def test_flat_and_shaped_inputs_are_equivalent(
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Flattening [B, S, H] to [B*S, H] must not change the result.

    ``forward`` promises "same shape as input" for any leading rank. A router
    that coupled routing to the original rank (for example by looping over
    ``x.size(0)`` as batches) would pass shape checks and fail here.
    """
    hypothesis.assume(top_k <= num_experts)
    module = _build_moe(hidden_size, num_experts, top_k)
    torch.manual_seed(1)
    x = torch.randn(batch_size, seq_len, hidden_size)

    shaped = module(x)
    flat = module(x.reshape(batch_size * seq_len, hidden_size))

    assert shaped.shape == (batch_size, seq_len, hidden_size)
    assert torch.allclose(shaped, flat.reshape(batch_size, seq_len, hidden_size), atol=1e-6)


@hypothesis.settings(max_examples=20, deadline=None)
@hypothesis.given(
    batch_size=st.integers(min_value=1, max_value=MAX_BATCH),
    seq_len=st.integers(min_value=1, max_value=MAX_SEQ),
    hidden_size=st.integers(min_value=8, max_value=MAX_HIDDEN).filter(lambda value: value % 2 == 0),
    num_experts=st.integers(min_value=2, max_value=MAX_EXPERTS),
    top_k=st.integers(min_value=1, max_value=MAX_EXPERTS),
)
def test_non_contiguous_input_is_accepted(
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> None:
    """A transposed input must work; shape is the contract, not stride layout.

    Regression: ``x.view(-1, hidden_size)`` raised
    ``RuntimeError: view size is not compatible with input tensor's size and
    stride`` for exactly this input. The layer is used after a transformer
    block, and callers legitimately slice/transpose before it.
    """
    hypothesis.assume(top_k <= num_experts)
    module = _build_moe(hidden_size, num_experts, top_k)
    torch.manual_seed(2)
    # The transpose alone stays contiguous when a leading dimension is 1, so
    # stride the last axis as well; the block then sees a [B, S, H] tensor whose
    # last-dim stride is 2 even though every logical shape matches.
    wide = torch.randn(seq_len, batch_size, hidden_size * 2)
    x = wide.transpose(0, 1)[:, :, ::2]
    assert x.shape == (batch_size, seq_len, hidden_size)
    assert not x.is_contiguous()

    out = module(x)

    assert out.shape == (batch_size, seq_len, hidden_size)
    assert torch.allclose(out, module(x.contiguous()), atol=1e-6)
    assert bool(torch.isfinite(out).all())


@hypothesis.settings(max_examples=20, deadline=None)
@hypothesis.given(
    batch_size=st.integers(min_value=1, max_value=MAX_BATCH),
    seq_len=st.integers(min_value=1, max_value=MAX_SEQ),
    hidden_size=st.integers(min_value=8, max_value=MAX_HIDDEN).filter(lambda value: value % 2 == 0),
    num_experts=st.integers(min_value=2, max_value=MAX_EXPERTS),
    top_k=st.integers(min_value=1, max_value=MAX_EXPERTS),
)
def test_token_permutation_equivariance(
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Permuting token rows permutes output rows; routing is token-local.

    This is the invariant that makes flatten/unflatten and expert bucketing
    safe: no token's route may depend on another token's position.
    """
    hypothesis.assume(top_k <= num_experts)
    module = _build_moe(hidden_size, num_experts, top_k)
    torch.manual_seed(3)
    num_tokens = batch_size * seq_len
    x = torch.randn(num_tokens, hidden_size)
    order = torch.randperm(num_tokens)

    plain = module(x)
    permuted = module(x[order])

    assert torch.allclose(permuted, plain[order], atol=1e-6)


@hypothesis.settings(max_examples=12, deadline=None)
@hypothesis.given(
    seq_len=st.integers(min_value=1, max_value=MAX_SEQ),
    hidden_size=st.integers(min_value=8, max_value=MAX_HIDDEN).filter(lambda value: value % 2 == 0),
    num_experts=st.integers(min_value=2, max_value=MAX_EXPERTS),
    top_k=st.integers(min_value=1, max_value=MAX_EXPERTS),
)
def test_matches_explicit_weighted_sum_reference(
    seq_len: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Output equals ``sum_j softmax(topk(gate(x)))_j * expert_j(x)`` literally.

    The reference loops over (token, slot) pairs exactly as the mathematical
    definition reads; a router that dropped a slot, applied the wrong weight or
    double-counted a token would diverge here.
    """
    hypothesis.assume(top_k <= num_experts)
    module = _build_moe(hidden_size, num_experts, top_k)
    torch.manual_seed(4)
    x = torch.randn(seq_len, hidden_size)

    with torch.no_grad():
        gate_logits = module.gate(x)
        top_logits, top_indices = torch.topk(gate_logits, top_k, dim=-1)
        weights = torch.softmax(top_logits, dim=-1)
        reference = torch.zeros_like(x)
        for token in range(seq_len):
            for slot in range(top_k):
                expert = module.experts[int(top_indices[token, slot])]
                reference[token] += weights[token, slot] * expert(x[token])

        actual = module(x)

    assert torch.allclose(actual, reference, atol=1e-5, rtol=1e-4)


@hypothesis.settings(max_examples=8, deadline=None)
@hypothesis.given(
    seq_len=st.integers(min_value=1, max_value=MAX_SEQ),
    hidden_size=st.integers(min_value=8, max_value=MAX_HIDDEN).filter(lambda value: value % 2 == 0),
    num_experts=st.integers(min_value=2, max_value=MAX_EXPERTS),
)
def test_every_expert_is_reachable_when_top_k_equals_num_experts(
    seq_len: int,
    hidden_size: int,
    num_experts: int,
) -> None:
    """With ``top_k == num_experts`` all experts are selected for every token.

    Each expert therefore gets a nonzero softmax weight and a nonzero
    gradient. This catches a router that silently drops slots on the way to the
    expert (the old list-based path would have skipped an expert if the
    per-expert list was empty).
    """
    module = _build_moe(hidden_size, num_experts, num_experts)
    module.train()
    torch.manual_seed(5)
    x = torch.randn(seq_len, hidden_size, requires_grad=True)

    module(x).square().mean().backward()

    gate_grad = module.gate.weight.grad
    assert gate_grad is not None
    assert bool(torch.isfinite(gate_grad).all())
    assert gate_grad.abs().sum() > 0
    for expert in module.experts:
        grad = expert.fc1.weight.grad
        assert grad is not None
        assert bool(torch.isfinite(grad).all())
        assert grad.abs().sum() > 0, "every expert is selected when top_k == num_experts"


@hypothesis.settings(max_examples=12, deadline=None)
@hypothesis.given(
    seq_len=st.integers(min_value=1, max_value=MAX_SEQ),
    hidden_size=st.integers(min_value=8, max_value=MAX_HIDDEN).filter(lambda value: value % 2 == 0),
    num_experts=st.integers(min_value=2, max_value=MAX_EXPERTS),
    top_k=st.integers(min_value=1, max_value=MAX_EXPERTS),
)
def test_output_stays_finite_for_finite_inputs(
    seq_len: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Finite input + finite weights + dropout off => finite output.

    The old route mixed ``torch.stack`` (a copy) with an in-place scatter; a
    future rewrite must not introduce an uninitialized buffer or an empty
    concatenation.
    """
    hypothesis.assume(top_k <= num_experts)
    module = _build_moe(hidden_size, num_experts, top_k)
    torch.manual_seed(6)
    x = torch.randn(seq_len, hidden_size)

    out = module(x)

    assert bool(torch.isfinite(out).all())
    assert out.abs().sum() > 0
