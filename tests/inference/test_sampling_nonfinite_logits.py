"""Non-finite logits must be rejected before they become a token.

``sample_next_token``'s greedy branch used ``argmax`` directly: a row of NaN
(scores all NaN, ``argmax`` returns 0) or ``+inf`` (returns the first inf)
silently emitted token 0 with no error. The non-greedy branch only failed later
inside ``torch.multinomial`` with a message naming neither the logits nor the
sampler. Both now raise at the sampling boundary.
"""

from __future__ import annotations

import pytest
import torch

from llm.generation.sampling import sample_next_token, sampling_probs


@pytest.mark.parametrize(
    "logits",
    [
        torch.tensor([float("nan"), 1.0, 2.0]),
        torch.tensor([float("inf"), 1.0, 2.0]),
        torch.tensor([float("-inf"), float("-inf"), float("-inf")]),
    ],
)
def test_greedy_sampling_refuses_non_finite_logits(logits: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="logits"):
        sample_next_token(logits, temperature=0.0)


@pytest.mark.parametrize(
    "logits",
    [
        torch.tensor([float("nan"), 1.0, 2.0]),
        torch.tensor([float("inf"), 1.0, 2.0]),
    ],
)
def test_sampling_probs_refuses_non_finite_logits(logits: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="logits"):
        sampling_probs(logits, temperature=1.0)
    with pytest.raises(ValueError, match="logits"):
        sample_next_token(logits, temperature=1.0)


def test_finite_logits_still_sample_and_greedy_returns_argmax() -> None:
    logits = torch.tensor([0.5, 2.0, -1.0])
    assert sample_next_token(logits, temperature=0.0) == 1
    probs = sampling_probs(logits, temperature=1.0)
    assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-6)
    assert int(torch.argmax(probs)) == 1


def test_minus_inf_masks_are_still_sampleable() -> None:
    """``-inf`` is a mask (pad / undecodable ids), not a corrupt value."""
    logits = torch.tensor([float("-inf"), 0.0, 3.0])
    assert sample_next_token(logits, temperature=0.0) == 2
    probs = sampling_probs(logits, temperature=1.0)
    assert probs[0] == 0
    assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-6)
