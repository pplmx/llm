"""Property tests for the ALiBi slope sequence.

Bug (guard ``alibi-odd-exponents``, commit ``c2276934``): heads beyond the
closest power of two were given CONSECUTIVE exponents (1, 2, 3, ...) instead of
the odd exponents (1, 3, 5, ...) the ALiBi paper and HuggingFace use. With
``num_heads=12`` the last four heads received ``[0.707, 0.5, 0.354, 0.25]``
where every reference gives ``[0.707, 0.354, 0.177, 0.088]``, so two heads
shared a slope with the power-of-two block and the steep distance penalties
ALiBi depends on never appeared.

The property below is the paper's closed form, not the implementation's
control flow: a slope sequence is a per-head distance penalty, so the multiset
of slopes must be exactly the geometric progression over the closest power of
two plus the odd-exponent continuation, and no two heads may share a slope.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.alibi import build_alibi_bias, get_alibi_slopes


def _reference_slopes(num_heads: int) -> list[float]:
    """The ALiBi paper's slope sequence, written independently of the module."""
    power_of_two = 2 ** int(math.log2(num_heads))
    base = 2.0 ** (-8.0 / power_of_two)
    slopes = [base**power for power in range(1, power_of_two + 1)]
    if power_of_two != num_heads:
        extra_base = 2.0 ** (-8.0 / (2 * power_of_two))
        slopes.extend(extra_base ** (2 * index - 1) for index in range(1, num_heads - power_of_two + 1))
    return slopes


@settings(max_examples=80, deadline=None)
@given(st.integers(min_value=1, max_value=64))
def test_alibi_slopes_follow_the_paper_sequence(num_heads: int) -> None:
    slopes = get_alibi_slopes(num_heads)
    assert tuple(slopes.shape) == (num_heads,)
    expected = torch.tensor(_reference_slopes(num_heads), dtype=slopes.dtype)
    torch.testing.assert_close(slopes, expected, rtol=1e-6, atol=0.0)


@settings(max_examples=80, deadline=None)
@given(st.integers(min_value=1, max_value=64))
def test_every_head_gets_its_own_usable_slope(num_heads: int) -> None:
    """Slopes are positive distance penalties, and two heads sharing one is a bug.

    The old consecutive-exponent sequence produced duplicate slopes (for 12
    heads, ``0.5`` and ``0.25`` each appeared twice), so four heads were not
    distinguishable by distance penalty at all.
    """
    slopes = get_alibi_slopes(num_heads)
    assert bool((slopes > 0).all())
    assert len(set(slopes.tolist())) == num_heads, f"duplicate slopes for {num_heads} heads: {slopes.tolist()}"


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=1, max_value=16), st.integers(min_value=2, max_value=24))
def test_alibi_bias_scales_linearly_with_distance(num_heads: int, seq_len: int) -> None:
    """The bias matrix must be ``slope[h] * (j - i)`` for every head and pair."""
    bias = build_alibi_bias(num_heads, seq_len)
    slopes = get_alibi_slopes(num_heads)
    assert tuple(bias.shape) == (1, num_heads, seq_len, seq_len)
    positions = torch.arange(seq_len, dtype=bias.dtype)
    distance = positions.unsqueeze(0) - positions.unsqueeze(1)
    for head in range(num_heads):
        torch.testing.assert_close(bias[0, head], distance * slopes[head], rtol=1e-6, atol=0.0)
    # Past positions carry a negative bias and future ones a positive bias.
    if seq_len > 1:
        assert bool((bias[0, :, 1:, 0] < 0).all())
        assert bool((bias[0, :, 0, 1:] > 0).all())


def test_the_reference_itself_catches_the_consecutive_exponent_bug() -> None:
    """Guard the guard: the reference must differ from the old broken formula.

    Without this, a future edit that changes both the module and its reference
    in the same direction would keep the property above green.
    """
    broken = [2.0 ** (-8.0 / 8 * power) for power in range(1, 9)]
    broken.extend(2.0 ** (-8.0 / 16) ** power for power in range(1, 5))
    assert _reference_slopes(12) != broken
    with pytest.raises(AssertionError):
        assert _reference_slopes(12) == broken
