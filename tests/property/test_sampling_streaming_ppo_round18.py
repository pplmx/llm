"""Property tests for sampling validation, streaming overlap, and PPO knobs.

Bugs (all ``example-guard`` records converted in round 18):

* ``8cf2e3e2`` — negative sampling temperatures were accepted; a negative
  temperature inverted the logits and turned the sampler anti-greedy (draws the
  lowest-logit token). ``sample_next_token`` and ``sampling_probs`` now reject
  the non-positive / negative values, while greedy 0 stays supported.
* ``c0c0bc3a`` — ``apply_repetition_penalty`` indexed ``torch.gather`` with
  token ids outside the vocabulary, raising an out-of-bounds error for ids the
  model never produced; out-of-vocab ids are now silently dropped.
* ``cca6e8a4`` — ``StreamingTextDataset`` silently treated a negative
  ``overlap`` as "no overlap"; it now raises ``ValueError`` instead of hiding a
  config bug.
* ``8a3c7eb6`` — ``PPOConfig.policy_lr`` / ``value_lr`` had no constraint: a
  negative or non-finite learning rate reached ``torch.optim.AdamW`` from inside
  the RLHF trainer, and 0 was silently replaced by the default rate.
* ``af7efe6f`` — ``PPOConfig.temperature`` / ``top_k`` / ``top_p`` were
  unconstrained and forwarded straight to the sampler, where negative or
  out-of-range values crashed mid-rollout; the config now rejects them up front.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.generation.sampling import apply_repetition_penalty, sample_next_token, sampling_probs
from llm.training.core.config import PPOConfig


@settings(max_examples=30, deadline=None)
@given(temperature=st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False))
def test_negative_sampling_temperature_is_refused(temperature: float) -> None:
    """A negative temperature would invert the logits (anti-greedy)."""
    logits = torch.tensor([10.0, 0.0, 5.0])
    with pytest.raises(ValueError, match="temperature"):
        sample_next_token(logits, temperature=temperature)
    with pytest.raises(ValueError, match="temperature"):
        sampling_probs(logits, temperature=temperature)


@settings(max_examples=20, deadline=None)
@given(
    vocab=st.integers(min_value=2, max_value=8),
    bad_id=st.integers(min_value=-5, max_value=100),
)
def test_repetition_penalty_drops_out_of_vocab_ids(vocab: int, bad_id: int) -> None:
    """Out-of-vocab ids must not raise; the vocabulary slice stays finite."""
    if 0 <= bad_id < vocab:
        return
    logits = torch.arange(vocab, dtype=torch.float32)
    result = apply_repetition_penalty(logits, [bad_id, 0], 2.0)
    assert result.shape == logits.shape
    assert torch.isfinite(result).all()


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    max_seq_len=st.integers(min_value=2, max_value=16),
    overlap=st.integers(min_value=-10, max_value=-1),
)
def test_streaming_dataset_rejects_negative_overlap(max_seq_len: int, overlap: int, tmp_path) -> None:
    """A negative overlap is a config bug, not 'no overlap'."""
    from llm.data.datasets.streaming import StreamingTextDataset
    from llm.data.sources import LocalLineTextSource
    from tests.support.tokenizers import LineTokenizer

    path = tmp_path / "c.txt"
    path.write_text("hello world\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        StreamingTextDataset(
            text_source=LocalLineTextSource(path),
            tokenizer=LineTokenizer(),
            max_seq_len=max_seq_len,
            overlap=overlap,
        )


@settings(max_examples=30, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
        st.just(0.0),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.just(float("nan")),
    ),
    field=st.sampled_from(["policy_lr", "value_lr"]),
)
def test_ppo_learning_rates_must_be_positive_and_finite(bad: float, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        PPOConfig(**{field: bad})


@settings(max_examples=30, deadline=None)
@given(
    temperature=st.one_of(
        st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
        st.just(float("inf")),
        st.just(float("nan")),
    ),
)
def test_ppo_temperature_must_be_finite_and_non_negative(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        PPOConfig(temperature=temperature)


@settings(max_examples=20, deadline=None)
@given(top_k=st.integers(max_value=0, min_value=-20))
def test_ppo_top_k_must_be_positive(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        PPOConfig(top_k=top_k)


@settings(max_examples=20, deadline=None)
@given(top_p=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False))
def test_ppo_top_p_must_be_positive(top_p: float) -> None:
    with pytest.raises(ValueError, match="top_p"):
        PPOConfig(top_p=top_p)
