"""Property tests for config validation and inert-knob warnings (round 4).

Bugs (fix commits in parentheses):

* ``log_interval`` / ``prefetch_factor`` accepted 0 (``251444a1``): the latter
  only failed on the first DataLoader iteration ("prefetch_factor must be
  greater than 0"), the former raised ``ZeroDivisionError`` inside the training
  loop.
* ``PPOConfig.response_max_len`` accepted 0 or negative (``e7721553``), so the
  rollout emitted no token at all and the clipped objective evaluated 0/0 — a
  finite loss, zero gradient, and a policy that never moved.
* ``PPOConfig.kl_coef`` was silently inert when ``use_ref_model=False``
  (``f4c795e8``): ``compute_kl_penalty`` early-returns 0, so a run that looked
  KL-regularised trained with no penalty.
* ``DataConfig`` accepted HuggingFace-only knobs on a local source
  (``3b799085``), reading the local file while the config looked like it pointed
  at a Hub dataset.
* ``DataConfig.hash_algo`` used ``^[a-z0-9_]+$`` (``6e2d9e17``), refusing real
  hashlib names containing a hyphen (``md5-sha1``).
* ``OptimizationConfig`` / ``TrainingConfig`` silently ignored sub-options whose
  master switch was off (``6b4a82c4``, ``80e902ed``); the PEFT table even omitted
  ``bitfit_target_modules`` entirely.
* The data window could outrun the model context (``9984b3b9``), surfacing as a
  positional-encoding error deep inside the forward pass instead of naming the
  two config keys.
"""

from __future__ import annotations

import hashlib
import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.models.config import ModelConfig
from llm.training.core.config import (
    Config,
    DataConfig,
    LoggingConfig,
    OptimizationConfig,
    PPOConfig,
    TrainingConfig,
)
from llm.training.train import _check_data_window_fits_model_context

_LOGGER = "llm.training.core.config"


@settings(max_examples=40, deadline=None)
@given(value=st.integers(min_value=-8, max_value=40))
def test_log_interval_and_prefetch_factor_must_be_positive(value: int) -> None:
    for factory, field in ((LoggingConfig, "log_interval"), (OptimizationConfig, "prefetch_factor")):
        if value > 0:
            assert getattr(factory(**{field: value}), field) == value
        else:
            with pytest.raises(ValueError, match=rf"{field}|greater than"):
                factory(**{field: value})


@settings(max_examples=40, deadline=None)
@given(value=st.integers(min_value=-8, max_value=64))
def test_ppo_response_budget_must_be_positive(value: int) -> None:
    if value > 0:
        assert PPOConfig(response_max_len=value).response_max_len == value
    else:
        with pytest.raises(ValueError, match="response_max_len"):
            PPOConfig(response_max_len=value)


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(use_ref_model=st.booleans(), kl_coef=st.floats(min_value=0.0, max_value=1.0))
def test_kl_coef_warns_only_without_a_reference_model(
    use_ref_model: bool, kl_coef: float, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        PPOConfig(use_ref_model=use_ref_model, kl_coef=kl_coef)
    warned = [record for record in caplog.records if "kl_coef" in record.getMessage()]
    assert bool(warned) is (not use_ref_model)


def test_an_unset_kl_coef_never_warns() -> None:
    """Only an EXPLICIT kl_coef states intent; the default is quiet."""
    import logging as _logging

    records: list[_logging.LogRecord] = []
    handler = _logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = _logging.getLogger(_LOGGER)
    logger.addHandler(handler)
    try:
        PPOConfig(use_ref_model=False)
    finally:
        logger.removeHandler(handler)
    assert not [record for record in records if "kl_coef" in record.getMessage()]


_HF_ONLY_KNOBS = st.sampled_from(
    [
        ("dataset_name", "allenai/c4"),
        ("dataset_config", "en"),
        ("dataset_split", "validation"),
        ("text_column", "content"),
    ]
)
_SOURCES = st.sampled_from(["local", "dedup_local", "hf", "dedup_hf"])


@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(source=_SOURCES, knob=_HF_ONLY_KNOBS)
def test_hf_only_knobs_warn_on_a_non_hf_source(
    source: str, knob: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    field, value = knob
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        DataConfig(data_source=source, **{field: value})
    warned = [record for record in caplog.records if field in record.getMessage()]
    assert bool(warned) is (source not in ("hf", "dedup_hf"))


def test_an_explicit_default_value_of_an_hf_knob_never_warns() -> None:
    """Writing ``dataset_split: train`` states nothing and must stay quiet."""
    import logging as _logging

    records: list[_logging.LogRecord] = []
    handler = _logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = _logging.getLogger(_LOGGER)
    logger.addHandler(handler)
    try:
        DataConfig(data_source="local", dataset_split="train")
    finally:
        logger.removeHandler(handler)
    assert not [record for record in records if "dataset_split" in record.getMessage()]


@settings(max_examples=40, deadline=None)
@given(name=st.sampled_from(sorted(hashlib.algorithms_available)))
def test_every_hashlib_algorithm_name_is_accepted(name: str) -> None:
    """The field promises any ``hashlib.new`` name — including hyphenated ones."""
    assert DataConfig(hash_algo=name).hash_algo == name


@settings(max_examples=30, deadline=None)
@given(name=st.sampled_from(["", "-sha256", "sha256-", "sha--256", "SHA256", "sha 256", "sha/256"]))
def test_junk_hash_algorithm_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match=r"hash_algo|String should match"):
        DataConfig(hash_algo=name)


_OPT_GROUPS = st.sampled_from(
    [
        ("use_compile", "compile_mode", "max-autotune"),
        ("use_compile", "compile_dynamic", True),
        ("use_amp", "amp_dtype", "float16"),
    ]
)


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(group=_OPT_GROUPS, switch_on=st.booleans())
def test_optimization_suboptions_warn_when_their_switch_is_off(
    group: tuple[str, str, object], switch_on: bool, caplog: pytest.LogCaptureFixture
) -> None:
    switch, suboption, value = group
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        OptimizationConfig(**{switch: switch_on, suboption: value})
    warned = [record for record in caplog.records if suboption in record.getMessage()]
    assert bool(warned) is (not switch_on)


_PEFT_GROUPS = st.sampled_from(
    [
        ("use_qat", "qat_bits", 4),
        ("use_prefix_tuning", "prefix_tuning_len", 32),
        ("use_prefix_tuning", "prefix_reparam_hidden", 64),
        ("use_prefix_tuning", "prefix_target_modules", ["q_proj"]),
        ("use_bitfit", "bitfit_target_modules", ["q_proj"]),
    ]
)


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(group=_PEFT_GROUPS, switch_on=st.booleans())
def test_peft_suboptions_warn_when_their_switch_is_off(
    group: tuple[str, str, object], switch_on: bool, caplog: pytest.LogCaptureFixture
) -> None:
    switch, suboption, value = group
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        TrainingConfig(**{switch: switch_on, suboption: value})
    warned = [record for record in caplog.records if suboption in record.getMessage()]
    assert bool(warned) is (not switch_on), f"{suboption} under {switch}={switch_on}"


@settings(max_examples=40, deadline=None)
@given(data_window=st.integers(min_value=1, max_value=1024), model_window=st.integers(min_value=1, max_value=1024))
def test_a_data_window_longer_than_the_model_context_is_refused(data_window: int, model_window: int) -> None:
    """The two keys live in different YAML sections; a mismatch must name them."""
    config = Config(model=ModelConfig(max_seq_len=model_window), data=DataConfig(max_seq_len=data_window))
    if data_window > model_window:
        with pytest.raises(ValueError, match=r"data\.max_seq_len"):
            _check_data_window_fits_model_context(config)
    else:
        _check_data_window_fits_model_context(config)
