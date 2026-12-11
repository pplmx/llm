"""Invariant tests for the sampling pipeline.

Evidence for SMP-1..SMP-8 in ``docs/verification/invariants.md``.

The normalization / support claims are proved algebraically in the report; the
tests here are the executable, independent re-derivations: a finite exhaustive
grid over (logits, temperature, top_k, top_p) compares ``sampling_probs``
against a separately written support/normalization reference, and hypothesis
covers the penalty formulas and the non-finite parameter guards.

Run with::

    uv run --frozen pytest tests/verification/test_sampling_invariants.py -q
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.generation.sampling import (
    apply_frequency_penalty,
    apply_logit_bias,
    apply_penalties,
    apply_presence_penalty,
    apply_repetition_penalty,
    mask_undecodable_logits,
    sample_next_token,
    sampling_probs,
)

pytestmark = pytest.mark.quick


# ---------------------------------------------------------------------------
# SMP-1: normalisation and non-negativity over a finite parameter grid
# ---------------------------------------------------------------------------

_LOGIT_VECTORS = {
    "distinct": torch.tensor([2.0, 1.0, 0.5, -1.0, -3.0]),
    "shifted": torch.tensor([10.0, 10.5, 11.0, 9.5, 9.0]),
    "ties": torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]),
    "mixed": torch.tensor([0.0, -2.0, 2.0, -2.0, 0.0]),
}
_TEMPERATURES = (0.1, 0.5, 1.0, 2.0, 10.0)
_TOP_KS = (None, 1, 2, 5, 7)
_TOP_PS = (None, 0.05, 0.3, 0.5, 0.9, 1.0, 2.0)


def test_sampling_probs_is_normalised_over_the_whole_finite_grid():
    """SMP-1: every valid parameter combination yields a probability vector.

    ``softmax(logits / T)`` sums to 1; top-k replaces entries with ``-inf`` and
    the nucleus filter does the same, which maps to exactly 0 after the final
    softmax. Both filters keep at least one entry (top-k keeps ``k >= 1``; top-p
    keeps the first sorted position by construction), so the denominator is
    never zero for finite logits.
    """
    vocab = next(iter(_LOGIT_VECTORS.values())).numel()
    for (name, logits), temperature, top_k, top_p in itertools.product(
        _LOGIT_VECTORS.items(), _TEMPERATURES, _TOP_KS, _TOP_PS
    ):
        probs = sampling_probs(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        assert probs.shape == logits.shape, (name, temperature, top_k, top_p)
        assert torch.isfinite(probs).all(), f"{name}: non-finite probability for {temperature=} {top_k=} {top_p=}"
        assert torch.all(probs >= 0), f"{name}: negative probability"
        assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5), (
            f"{name}: distribution does not sum to 1 for {temperature=} {top_k=} {top_p=}"
        )
        support = int((probs > 0).sum())
        assert 1 <= support <= vocab
        if top_k is not None and top_p is None:
            # top-k is a THRESHOLD filter, not a cardinality cap: ties at the
            # k-th largest value all survive, so support can exceed k.
            threshold = torch.topk(logits, min(top_k, vocab)).values[-1]
            assert support == int((logits >= threshold).sum()), f"top_k={top_k} support {support} != threshold-set size"


# ---------------------------------------------------------------------------
# SMP-2: top-k support is exactly the k-largest-logit threshold set
# ---------------------------------------------------------------------------


def test_top_k_support_matches_the_threshold_reference():
    """SMP-2: support == {i : logit_i >= k-th largest logit} (ties included)."""
    for (name, logits), top_k, temperature in itertools.product(_LOGIT_VECTORS.items(), (1, 2, 3, 5, 9), _TEMPERATURES):
        probs = sampling_probs(logits, temperature=temperature, top_k=top_k)
        threshold = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        expected = logits >= threshold
        assert torch.equal(probs > 0, expected), f"{name}: top-k support mismatch for {top_k=}"


def test_top_k_at_or_above_vocab_is_a_no_op_and_1_picks_the_argmax():
    """SMP-2 boundaries: k >= vocab == no filter; k == 1 == greedy support."""
    logits = _LOGIT_VECTORS["distinct"]
    full = sampling_probs(logits)
    assert torch.equal(sampling_probs(logits, top_k=logits.numel()), full)
    assert torch.equal(sampling_probs(logits, top_k=logits.numel() + 10), full)
    only = sampling_probs(logits, top_k=1)
    assert torch.equal(only > 0, logits == logits.max())


# ---------------------------------------------------------------------------
# SMP-3: top-p (nucleus) support matches the "smallest prefix >= top_p" rule
# ---------------------------------------------------------------------------


def _nucleus_reference(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Independent implementation of the documented nucleus rule.

    Sort descending; keep the shortest prefix whose cumulative mass reaches
    ``top_p``; the first token is always kept. Returns a bool support mask in
    ORIGINAL vocabulary order.
    """
    probs = torch.softmax(logits / temperature, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Keep position j iff the mass strictly before j is below top_p.
    keep_sorted = (cumulative - sorted_probs) <= top_p
    keep_sorted[0] = True
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(0, sorted_indices, keep_sorted)
    return keep


def test_top_p_support_matches_the_independent_reference():
    """SMP-3: exhaustive over the finite grid; the reference is written from the spec."""
    for (name, logits), temperature, top_p in itertools.product(
        _LOGIT_VECTORS.items(), (0.2, 1.0, 3.0), (0.05, 0.3, 0.5, 0.9)
    ):
        probs = sampling_probs(logits, temperature=temperature, top_p=top_p)
        expected = _nucleus_reference(logits, temperature, top_p)
        assert torch.equal(probs > 0, expected), f"{name}: top-p support mismatch for {temperature=} {top_p=}"


def test_top_p_boundaries_are_documented():
    """SMP-3: top_p >= 1 / None disable the filter; tiny top_p keeps the argmax."""
    logits = _LOGIT_VECTORS["distinct"]
    full = sampling_probs(logits)
    assert torch.equal(sampling_probs(logits, top_p=1.0), full)
    assert torch.equal(sampling_probs(logits, top_p=2.0), full)
    assert torch.equal(sampling_probs(logits, top_p=None), full)
    argmax_only = sampling_probs(logits, top_p=1e-12)
    assert int((argmax_only > 0).sum()) == 1
    assert int(argmax_only.argmax()) == int(logits.argmax())


# ---------------------------------------------------------------------------
# SMP-4: parameter-domain guards (NaN / inf / non-positive)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_sampling_probs_rejects_invalid_temperature(temperature: float):
    with pytest.raises(ValueError, match="temperature"):
        sampling_probs(torch.zeros(4), temperature=temperature)


@pytest.mark.parametrize("top_k", [0, -1])
def test_sampling_probs_rejects_non_positive_top_k(top_k: int):
    with pytest.raises(ValueError, match="top_k"):
        sampling_probs(torch.zeros(4), top_k=top_k)


@pytest.mark.parametrize("top_p", [float("nan"), 0.0, -0.5, float("-inf")])
def test_sampling_probs_rejects_non_positive_or_nan_top_p(top_p: float):
    with pytest.raises(ValueError, match="top_p"):
        sampling_probs(torch.zeros(4), top_p=top_p)


@pytest.mark.parametrize("penalty", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_repetition_penalty_guards_fire_before_the_empty_history_shortcut(penalty: float):
    """SMP-4: an invalid coefficient is rejected even with no tokens to penalise."""
    logits = torch.zeros(4)
    with pytest.raises(ValueError, match="repetition_penalty"):
        apply_repetition_penalty(logits, [], penalty)
    with pytest.raises(ValueError, match="repetition_penalty"):
        apply_penalties(logits, [], repetition_penalty=penalty)


@pytest.mark.parametrize("penalty", [float("nan"), float("inf"), float("-inf")])
def test_frequency_and_presence_penalties_reject_non_finite(penalty: float):
    logits = torch.zeros(4)
    with pytest.raises(ValueError, match="frequency_penalty"):
        apply_frequency_penalty(logits, [1], penalty)
    with pytest.raises(ValueError, match="presence_penalty"):
        apply_presence_penalty(logits, [1], penalty)
    with pytest.raises(ValueError, match="frequency_penalty"):
        apply_penalties(logits, [1], frequency_penalty=penalty)
    with pytest.raises(ValueError, match="presence_penalty"):
        apply_penalties(logits, [1], presence_penalty=penalty)


@pytest.mark.parametrize("bias", [float("nan"), float("inf"), float("-inf")])
def test_logit_bias_rejects_non_finite_values(bias: float):
    logits = torch.zeros(4)
    with pytest.raises(ValueError, match="logit_bias"):
        apply_logit_bias(logits, {1: bias})
    with pytest.raises(ValueError, match="logit_bias"):
        apply_penalties(logits, [], logit_bias={1: bias})


def test_sample_next_token_accepts_zero_temperature_as_greedy():
    """SMP-4: ``temperature == 0`` is the documented greedy branch, not an error."""
    logits = torch.tensor([0.1, 5.0, -1.0, 2.0])
    assert sample_next_token(logits, temperature=0.0) == 1
    assert sample_next_token(logits, temperature=0.0, top_k=1, top_p=0.0001) == 1


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), float("-inf"), -0.5])
def test_sample_next_token_rejects_invalid_temperature(temperature: float):
    with pytest.raises(ValueError, match="temperature must be"):
        sample_next_token(torch.zeros(4), temperature=temperature)


# ---------------------------------------------------------------------------
# SMP-5: penalty algebra and the fused path's equivalence to the chained helpers
# ---------------------------------------------------------------------------


def _manual_penalties(
    logits: torch.Tensor,
    token_ids: list[int],
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    logit_bias: dict[int, float] | None,
) -> torch.Tensor:
    """Independent reference for the documented OpenAI ordering."""
    adjusted = logits.clone()
    vocab = adjusted.numel()
    valid = {token_id: token_ids.count(token_id) for token_id in set(token_ids) if 0 <= token_id < vocab}
    for token_id, count in valid.items():
        if repetition_penalty != 1.0:
            score = adjusted[token_id].item()
            adjusted[token_id] = score * repetition_penalty if score < 0 else score / repetition_penalty
        adjusted[token_id] -= frequency_penalty * count
        adjusted[token_id] -= presence_penalty
    for token_id, bias in (logit_bias or {}).items():
        if 0 <= token_id < vocab:
            adjusted[token_id] += bias
    return adjusted


def test_fused_penalties_equal_the_chained_helpers():
    """SMP-5: ``apply_penalties`` is semantically identical to the four helpers."""
    logits = torch.tensor([2.0, -1.0, 0.5, -3.0, 1.5, 0.0])
    token_ids = [0, 0, 2, 4, 99]  # includes a duplicate and an out-of-vocab id
    for repetition, frequency, presence, bias in itertools.product(
        (1.0, 1.5, 0.5), (0.0, 0.7), (0.0, -0.5), (None, {1: 2.0, 3: -100.0})
    ):
        fused = apply_penalties(
            logits,
            token_ids,
            repetition_penalty=repetition,
            frequency_penalty=frequency,
            presence_penalty=presence,
            logit_bias=bias,
        )
        manual = _manual_penalties(logits, token_ids, repetition, frequency, presence, bias)
        assert torch.allclose(fused, manual, atol=1e-6), (
            f"fused penalties diverge for {repetition=} {frequency=} {presence=} {bias=}: {fused} vs {manual}"
        )
        chained = apply_frequency_penalty(apply_repetition_penalty(logits, token_ids, repetition), token_ids, frequency)
        chained = apply_presence_penalty(chained, token_ids, presence)
        chained = apply_logit_bias(chained, bias)
        assert torch.equal(fused, chained)


@settings(max_examples=150, deadline=None)
@given(
    target_logit=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    penalty=st.floats(min_value=1.01, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_repetition_penalty_is_strictly_monotone_for_seen_positive_logits(target_logit: float, penalty: float):
    """SMP-5 (hypothesis): for p > 1, a seen positive logit strictly decreases."""
    logits = torch.tensor([target_logit, -1.0, 0.0])
    adjusted = apply_repetition_penalty(logits, [0], penalty)
    assert float(adjusted[0]) < target_logit
    assert math.isclose(float(adjusted[0]), target_logit / penalty, rel_tol=1e-6)
    assert torch.equal(adjusted[1:], logits[1:])


@settings(max_examples=150, deadline=None)
@given(
    target_logit=st.floats(min_value=-5.0, max_value=-0.5, allow_nan=False, allow_infinity=False),
    penalty=st.floats(min_value=1.01, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_repetition_penalty_is_strictly_monotone_for_seen_negative_logits(target_logit: float, penalty: float):
    """SMP-5 (hypothesis): for p > 1, a seen negative logit becomes MORE negative."""
    logits = torch.tensor([target_logit, 0.0, 1.0])
    adjusted = apply_repetition_penalty(logits, [0], penalty)
    assert float(adjusted[0]) < target_logit
    assert math.isclose(float(adjusted[0]), target_logit * penalty, rel_tol=1e-6)


def test_no_op_penalties_return_the_input_tensor_unchanged():
    """SMP-5: the disabled case is a true no-op (identity, not a copy)."""
    logits = torch.tensor([1.0, 2.0, 3.0])
    for adjusted in (
        apply_repetition_penalty(logits, [0], 1.0),
        apply_frequency_penalty(logits, [0, 1], 0.0),
        apply_presence_penalty(logits, [0, 1], 0.0),
        apply_logit_bias(logits, None),
        apply_penalties(logits, [0]),
    ):
        assert adjusted is logits
    assert torch.equal(logits, torch.tensor([1.0, 2.0, 3.0])), "a no-op penalty mutated its input"


# ---------------------------------------------------------------------------
# SMP-6: out-of-vocabulary ids are dropped, not fatal
# ---------------------------------------------------------------------------


def test_out_of_vocab_ids_are_ignored_by_every_penalty():
    """SMP-6: ids a model could not have produced never reach an index operation."""
    logits = torch.tensor([1.0, 2.0, 3.0])
    adjusted = apply_penalties(
        logits,
        [-5, 99, 1],
        repetition_penalty=2.0,
        frequency_penalty=1.0,
        presence_penalty=1.0,
        logit_bias={"99": 100.0, "0": 1.0, "not-an-int": 3.0},
    )
    assert torch.allclose(adjusted, torch.tensor([2.0, 2.0 - 2.0 / 2 - 1 - 1, 3.0]))
    # A history consisting only of out-of-vocab ids is a no-op.
    assert torch.equal(apply_penalties(logits, [99, -1], frequency_penalty=2.0), logits)
    # String keys at the JSON boundary are coerced.
    biased = apply_penalties(logits, [], logit_bias={"1": 5.0})
    assert torch.allclose(biased, torch.tensor([1.0, 7.0, 3.0]))


# ---------------------------------------------------------------------------
# SMP-8: masking undecodable logits
# ---------------------------------------------------------------------------


def test_mask_undecodable_logits_bounds_the_support():
    """SMP-8: ids >= tokenizer vocab get zero mass; None / larger vocab is a no-op."""
    logits = torch.zeros(6)
    mask_undecodable_logits(logits, 4)
    assert torch.equal(logits[4:], torch.full((2,), -float("inf")))
    assert torch.isfinite(logits[:4]).all()
    probs = sampling_probs(logits)
    assert int((probs > 0).sum()) == 4
    assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-6)

    untouched = torch.zeros(6)
    mask_undecodable_logits(untouched, None)
    mask_undecodable_logits(untouched, 6)
    mask_undecodable_logits(untouched, 10)
    assert torch.equal(untouched, torch.zeros(6))

    batched = torch.zeros(2, 6)
    mask_undecodable_logits(batched, 3)
    assert torch.equal(batched[:, 3:], torch.full((2, 3), -float("inf")))
    # Zero-length tokenizer vocabulary masks every logit (all -inf -> NaN probs).
    # That is a precondition violation, recorded as LIMIT-SMP-1 in the report.
    empty = torch.zeros(3)
    mask_undecodable_logits(empty, 0)
    assert torch.equal(empty, torch.full((3,), -float("inf")))


def test_half_precision_logits_do_not_overflow_at_a_small_temperature():
    """SMP-1 dtype note: distribution math runs in float32, so fp16 logits are safe."""
    logits = torch.tensor([1.5, 1.0, 0.5], dtype=torch.float16)
    probs = sampling_probs(logits, temperature=1e-5)
    assert torch.isfinite(probs).all()
    assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-5)
    assert int(probs.argmax()) == 0
