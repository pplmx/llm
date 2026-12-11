"""Property tests for pydantic config validation added by three fix commits.

Bugs:

* commit ``1dedf87b`` — ``TrainingConfig.lr`` gained the documented
  ``learning_rate`` alias; older preset configs using the old spelling previously
  had the key silently ignored (pydantic's ``extra="ignore"``), so the run used
  the 1e-3 default instead of the configured learning rate.
* commit ``8bb275e0`` — ``DataConfig.max_seq_len`` had no ``gt=0``; a
  non-positive value truncated ids and grew ``attention_mask`` past
  ``input_ids``, crashing downstream with an opaque shape error.
* commit ``8ec730b7`` — ``ModelConfig(rope_theta=nan)`` was accepted; every
  positional encoding became NaN and the model returned an all-NaN tensor with
  no error at construction time.
* commit ``ae887e3f`` — ``num_kv_heads`` was validated by each backend
  separately and they DIVERGED: ``0`` reached ``num_heads % 0``
  (``ZeroDivisionError``), ``-2`` built a negative-width projection, and the MLA
  backend accepted any value.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.models.config import ModelConfig
from llm.training.core.config import DataConfig, TrainingConfig

_POSITIVE = st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False)


@settings(max_examples=40, deadline=None)
@given(lr=_POSITIVE)
def test_lr_accepts_both_spellings(lr: float) -> None:
    """``training.lr`` and the legacy ``training.learning_rate`` are one field."""
    assert TrainingConfig(lr=lr).lr == pytest.approx(lr)
    assert TrainingConfig(learning_rate=lr).lr == pytest.approx(lr)


@settings(max_examples=40, deadline=None)
@given(
    value=st.one_of(
        st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    )
)
def test_lr_rejects_non_finite_and_non_positive(value: float) -> None:
    with pytest.raises(ValueError, match=r"lr|finite|greater than"):
        TrainingConfig(lr=value)


@settings(max_examples=60, deadline=None)
@given(value=st.integers(min_value=-16, max_value=16))
def test_data_max_seq_len_must_be_positive(value: int) -> None:
    if value > 0:
        assert DataConfig(max_seq_len=value).max_seq_len == value
    else:
        with pytest.raises(ValueError, match=r"max_seq_len|greater than"):
            DataConfig(max_seq_len=value)


@settings(max_examples=40, deadline=None)
@given(st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False))
def test_a_finite_positive_rope_theta_is_accepted(value: float) -> None:
    assert ModelConfig(rope_theta=value).rope_theta == pytest.approx(value)


@settings(max_examples=20, deadline=None)
@given(
    value=st.one_of(
        st.sampled_from([float("nan"), float("inf"), float("-inf")]),
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    )
)
def test_a_non_finite_or_non_positive_rope_theta_is_refused(value: float) -> None:
    """A NaN base frequency corrupts every positional encoding silently."""
    assert not (math.isfinite(value) and value > 0.0)
    with pytest.raises(ValueError, match="rope_theta"):
        ModelConfig(rope_theta=value)


@settings(max_examples=80, deadline=None)
@given(
    num_heads=st.sampled_from([1, 2, 4, 8, 16]),  # divisors of the default hidden_size
    num_kv_heads=st.integers(min_value=-2, max_value=14),
)
def test_num_kv_heads_is_validated_once_for_every_backend(num_heads: int, num_kv_heads: int) -> None:
    """GQA requires ``0 < num_kv_heads <= num_heads`` and exact divisibility."""
    valid = 0 < num_kv_heads <= num_heads and num_heads % num_kv_heads == 0
    if valid:
        config = ModelConfig(num_heads=num_heads, num_kv_heads=num_kv_heads)
        assert config.num_kv_heads == num_kv_heads
    else:
        with pytest.raises(ValueError, match="num_kv_heads"):
            ModelConfig(num_heads=num_heads, num_kv_heads=num_kv_heads)
    # None means plain MHA and is always valid.
    assert ModelConfig(num_heads=num_heads, num_kv_heads=None).num_kv_heads is None
