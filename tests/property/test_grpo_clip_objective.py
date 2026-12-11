"""Property tests for the GRPO clipped surrogate objective.

Bug (guard ``grpo-lower-clip``, commit ``d94448ce``): the loss was
``(min(ratio, clip(ratio)) * advantage).mean()``. Because ``clipped`` is already
bounded on both sides, that reduced to ``min(ratio, 1 + eps) * adv`` — the lower
clip bound never applied, and for a negative advantage the two factors were
multiplied in the wrong order. Measured with ``eps=0.2``: ``A=-1, r=0.3`` gave
``-0.3`` where the objective is ``-0.8`` and ``A=-1, r=5.0`` gave ``-1.2`` where
it is ``-5.0``.

The properties below are PPO's trust-region semantics, stated as plateaus and
slopes of the loss rather than as a copy of the formula: clipping exists to
remove the incentive to move further outside the band, so the loss must be FLAT
where the surrogate is better than the clipped one and must keep its slope
where it is worse. For a negative advantage that flips both quadrants, which is
exactly what the old expression got wrong.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.training.rlhf.grpo import GRPOLoss

_CLIP_EPS = 0.2


def _loss(ratio: float, advantage: float) -> float:
    """Loss of a single-token batch whose policy/old ratio is ``ratio``."""
    log_probs = torch.tensor([[math.log(ratio)]], dtype=torch.float64)
    old_log_probs = torch.zeros_like(log_probs)
    ref_log_probs = torch.zeros_like(log_probs)
    advantages = torch.tensor([advantage], dtype=torch.float64)
    loss = GRPOLoss(clip_eps=_CLIP_EPS, kl_beta=0.0)(log_probs, old_log_probs, ref_log_probs, advantages)
    return float(loss.item())


@settings(max_examples=60, deadline=None)
@given(
    advantage=st.floats(min_value=-5.0, max_value=-1e-3),
    low_ratio=st.floats(min_value=1.25, max_value=4.0),
    high_ratio=st.floats(min_value=4.1, max_value=12.0),
)
def test_a_negative_advantage_is_not_capped_above_the_upper_clip(
    advantage: float, low_ratio: float, high_ratio: float
) -> None:
    """Above ``1 + eps`` a negative advantage must keep costing more.

    The old expression clamped it, so both ratios returned the same loss and the
    optimizer saw no gradient telling it to leave the trust region.
    """
    loss_low = _loss(low_ratio, advantage)
    loss_high = _loss(high_ratio, advantage)
    assert loss_high > loss_low, (
        f"loss is capped for a negative advantage: r={low_ratio} -> {loss_low}, r={high_ratio} -> {loss_high}"
    )


@settings(max_examples=60, deadline=None)
@given(
    advantage=st.floats(min_value=-5.0, max_value=-1e-3),
    first_ratio=st.floats(min_value=0.05, max_value=0.4),
    second_ratio=st.floats(min_value=0.41, max_value=0.75),
)
def test_a_negative_advantage_is_flat_below_the_lower_clip(
    advantage: float, first_ratio: float, second_ratio: float
) -> None:
    """Below ``1 - eps`` a negative advantage must be clipped flat.

    The old expression multiplied first and clipped never, so the loss kept
    shrinking as the ratio ran away in the safe direction too.
    """
    clipped = 1.0 - _CLIP_EPS
    expected = -clipped * advantage
    assert _loss(first_ratio, advantage) == pytest.approx(expected)
    assert _loss(second_ratio, advantage) == pytest.approx(expected)


@settings(max_examples=60, deadline=None)
@given(
    advantage=st.floats(min_value=1e-3, max_value=5.0),
    first_ratio=st.floats(min_value=1.25, max_value=4.0),
    second_ratio=st.floats(min_value=4.1, max_value=12.0),
)
def test_a_positive_advantage_plateaus_above_the_upper_clip(
    advantage: float, first_ratio: float, second_ratio: float
) -> None:
    """The upward plateau is the other half of the trust region."""
    expected = -(1.0 + _CLIP_EPS) * advantage
    assert _loss(first_ratio, advantage) == pytest.approx(expected)
    assert _loss(second_ratio, advantage) == pytest.approx(expected)
