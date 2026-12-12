"""Property tests for training/distributed config warnings and the empty-F1 convention.

Bugs:

* ``848cb2fb`` — ``warmup_epochs`` had no constraint: a negative value reached the
  scheduler, and ``warmup_epochs > epochs`` kept the LR on the rising half of the
  schedule for the whole run (measured 0.0006 against a 0.001 base) with nothing
  in the logs.
* ``12c993b2`` — sub-options of a training master switch (``qat_bits``,
  ``adalora_init_rank``, ``prefix_tuning_len``, ...) are read only inside their
  ``if use_<x>:`` branch. Setting one with the switch off changed nothing while
  the config looked configured.
* ``25299a30`` — ``wrap_model_for_training`` reads ``tp_size`` only under
  ``tp``/``3d`` and ``pp_size`` only under ``pp``/``3d``; every combination was
  accepted silently, so ``parallel_strategy: ddp`` + ``tp_size: 2`` ran plain DDP.
* ``3a1325ba`` — ``F1Metric`` returned an empty dict for empty inputs instead of
  the ``{"f1": 0.0}`` convention the sibling metrics follow, so ``results["f1"]``
  raised ``KeyError``.
"""

from __future__ import annotations

import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from llm.evaluation.metrics.accuracy import F1Metric
from llm.training.core.config import DistributedConfig, TrainingConfig

_TRAINING_LOGGER = "llm.training.core.config"


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(warmup=st.integers(min_value=2, max_value=6))
def test_a_warmup_longer_than_the_run_warns(warmup: int, caplog: pytest.LogCaptureFixture) -> None:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_TRAINING_LOGGER):
        TrainingConfig(epochs=1, warmup_epochs=warmup)
    assert [record for record in caplog.records if "warmup_epochs" in record.getMessage()]


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(warmup=st.integers(min_value=0, max_value=1))
def test_a_warmup_within_the_run_is_quiet(warmup: int, caplog: pytest.LogCaptureFixture) -> None:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_TRAINING_LOGGER):
        TrainingConfig(epochs=3, warmup_epochs=warmup)
    assert not [record for record in caplog.records if "warmup_epochs" in record.getMessage()]


def test_a_negative_warmup_is_refused() -> None:
    with pytest.raises(ValidationError):
        TrainingConfig(warmup_epochs=-1)


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    master=st.sampled_from(["use_qat", "use_adalora", "use_prefix_tuning", "use_ia3", "use_adapter", "use_bitfit"]),
    enabled=st.booleans(),
)
def test_switch_suboptions_warn_only_when_the_switch_is_off(
    master: str, enabled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    suboption_values = {
        "use_qat": {"qat_bits": 8},
        "use_adalora": {"adalora_tinit": 1},
        "use_prefix_tuning": {"prefix_tuning_len": 4},
        "use_ia3": {"ia3_init_scale": 2.0},
        "use_adapter": {"adapter_bottleneck_dim": 8},
        "use_bitfit": {"bitfit_target_modules": ["q_proj"]},
    }
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_TRAINING_LOGGER):
        TrainingConfig(**{master: enabled, **suboption_values[master]})
    warned = [record for record in caplog.records if master in record.getMessage()]
    assert bool(warned) is (not enabled)


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    size_field=st.sampled_from(["tp_size", "pp_size", "dp_size"]),
    strategy=st.sampled_from(["ddp", "tp", "pp", "fsdp"]),
    size=st.integers(min_value=2, max_value=4),
)
def test_a_parallel_size_under_an_ignoring_strategy_warns(
    size_field: str, strategy: str, size: int, caplog: pytest.LogCaptureFixture
) -> None:
    valid_under = {"tp_size": {"tp"}, "pp_size": {"pp"}, "dp_size": set()}[size_field]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_TRAINING_LOGGER):
        DistributedConfig(parallel_strategy=strategy, **{size_field: size})
    warned = [record for record in caplog.records if size_field in record.getMessage()]
    assert bool(warned) is (strategy not in valid_under)


def test_an_empty_f1_batch_reports_zero() -> None:
    assert F1Metric().compute([], []) == {"f1": 0.0}
