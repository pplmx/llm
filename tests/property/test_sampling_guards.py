"""Property tests for the sampler's non-finite argument guards.

Bugs (guards ``sampling-temperature-finite``, ``fused-penalties-finite`` and the
penalty-helper series; commits ``e2303d3c``, ``8b330255``, ``cbdd384c``,
``ea019442``): every guard was a range comparison, and every comparison with
``nan`` is False, so ``nan`` skipped the guard and the early return meant to
handle the legitimate zero case. ``temperature=nan`` died inside
``torch.multinomial`` naming neither temperature nor sampling;
``temperature=inf`` divided every logit to zero and returned an arbitrary token
with no error at all; ``top_p=nan`` left the whole vocabulary reachable,
identical to ``top_p=1.0``; each penalty helper wrote NaN into the logits. The
fused ``apply_penalties`` path — the one every decode loop calls — carried none
of the checks, so guarding only the standalone helpers fixed what the tests
called, not what production called.

The properties: every non-finite value is refused by every entry point, and
every finite value produces a finite distribution.
"""

from __future__ import annotations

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
    sample_next_token,
    sampling_probs,
)

_NON_FINITE = st.sampled_from([float("nan"), float("inf"), float("-inf")])
_VOCAB = 8


def _logits(values: list[float] | None = None) -> torch.Tensor:
    return torch.tensor(values if values is not None else [0.1 * (index + 1) for index in range(_VOCAB)])


@settings(max_examples=40, deadline=None)
@given(value=_NON_FINITE)
def test_every_sampling_entry_point_refuses_a_non_finite_temperature(value: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        sample_next_token(_logits(), temperature=value)
    with pytest.raises(ValueError, match="temperature"):
        sampling_probs(_logits(), temperature=value)


def test_nucleus_sampling_refuses_a_nan_top_p() -> None:
    """``nan`` is neither ``<= 0`` nor inside ``(0, 1)``, so it used to skip the filter.

    ``inf`` is deliberately left valid: ``top_p >= 1.0`` means "no truncation".
    """
    with pytest.raises(ValueError, match="top_p"):
        sampling_probs(_logits(), temperature=1.0, top_p=float("nan"))


@settings(max_examples=40, deadline=None)
@given(value=_NON_FINITE)
def test_every_penalty_entry_point_refuses_a_non_finite_value(value: float) -> None:
    """Each argument owns its guard; the fused path must not be the exception."""
    token_ids = [0, 2]
    logits = _logits()
    with pytest.raises(ValueError, match="repetition_penalty"):
        apply_repetition_penalty(logits.clone(), token_ids, value)
    with pytest.raises(ValueError, match="frequency_penalty"):
        apply_penalties(logits.clone(), token_ids, frequency_penalty=value)
    with pytest.raises(ValueError, match="presence_penalty"):
        apply_presence_penalty(logits.clone(), token_ids, value)
    with pytest.raises(ValueError, match="repetition_penalty"):
        apply_penalties(logits.clone(), token_ids, repetition_penalty=value)
    with pytest.raises(ValueError, match="logit_bias"):
        apply_penalties(logits.clone(), token_ids, logit_bias={1: value})


@settings(max_examples=80, deadline=None)
@given(
    temperature=st.floats(min_value=1e-3, max_value=50.0),
    repetition_penalty=st.floats(min_value=1e-3, max_value=10.0),
    frequency_penalty=st.floats(min_value=-2.0, max_value=2.0),
    presence_penalty=st.floats(min_value=-2.0, max_value=2.0),
    bias=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_finite_arguments_keep_the_distribution_finite(
    temperature: float,
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    bias: float,
) -> None:
    token_ids = [0, 2, 2]
    logits = _logits()
    adjusted = apply_penalties(
        logits.clone(),
        token_ids,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        logit_bias={1: bias},
    )
    assert torch.isfinite(adjusted).all(), "a finite penalty produced a non-finite logit"
    probs = sampling_probs(adjusted, temperature=temperature)
    assert torch.isfinite(probs).all()
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)
    token = sample_next_token(adjusted, temperature=temperature)
    assert 0 <= token < _VOCAB


def test_the_fused_path_matches_the_standalone_helpers() -> None:
    """Differential check: the fused pipeline must equal the chained helpers."""
    logits = _logits([-1.5, 0.0, 0.5, 2.0, -0.25, 1.0, 0.75, -3.0])
    token_ids = [1, 3, 3]
    fused = apply_penalties(
        logits.clone(),
        token_ids,
        repetition_penalty=1.7,
        frequency_penalty=0.4,
        presence_penalty=0.6,
        logit_bias={2: 0.9, 5: -0.3},
    )
    expected = apply_repetition_penalty(logits.clone(), token_ids, 1.7)
    expected = apply_frequency_penalty(expected, token_ids, 0.4)
    expected = apply_presence_penalty(expected, token_ids, 0.6)
    expected = apply_logit_bias(expected, {2: 0.9, 5: -0.3})
    torch.testing.assert_close(fused, expected)
