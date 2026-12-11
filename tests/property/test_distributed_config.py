"""Property tests for the distributed config's worker-count and size-knob rules.

Bugs:

* commit ``f1fc41ff`` — ``set_gpus_per_node`` compared the requested count
  against ``torch.cuda.device_count()`` and raised when larger, so pinning the
  documented ``gpus_per_node: 1`` on a 0-GPU host failed validation. The field is
  a WORKER COUNT: consumers read it as "how many local processes to spawn" and
  fall back to a single CPU process when no GPU is usable. Only a request for
  MORE than one worker needs that many GPUs.
* commit ``f8d8c5ba`` — ``_warn_unused_parallel_sizes`` carried a curated field
  list and ``dp_size`` / ``pp_n_microbatches`` were missing. ``dp_size: 4`` under
  ``parallel_strategy: ddp`` was accepted with no warning, so a YAML that looked
  like it configured a 2D grid silently ran plain DDP.
"""

from __future__ import annotations

import logging

import pytest
import torch
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from llm.training.core.config import DistributedConfig

_STRATEGIES = st.sampled_from(["ddp", "fsdp", "tp", "pp", "3d", "zero"])

#: ``(field, value, strategies that actually read it)`` — the validator's map.
_SIZE_KNOBS = st.sampled_from(
    [
        ("tp_size", 2, {"tp", "3d"}),
        ("pp_size", 2, {"pp", "3d"}),
        ("zero_stage", 2, {"zero"}),
        ("dp_size", 2, {"3d"}),
        ("pp_n_microbatches", 2, {"pp", "3d"}),
        ("fsdp_mixed_precision", "bf16", {"fsdp"}),
        ("fsdp_auto_wrap_min_params", 4096, {"fsdp"}),
        ("fsdp_cpu_offload", True, {"fsdp"}),
    ]
)


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    requested=st.one_of(st.none(), st.integers(min_value=0, max_value=8)),
    available=st.integers(min_value=0, max_value=8),
)
@example(requested=1, available=0)
@example(requested=0, available=0)
@example(requested=4, available=1)
def test_gpus_per_node_is_a_worker_count_not_a_hardware_demand(
    requested: int | None, available: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker on a GPU-less host is valid; more workers than cards is not."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: available)
    if requested is not None and requested > 1 and requested > available:
        with pytest.raises(ValueError, match="GPUs"):
            DistributedConfig(gpus_per_node=requested)
        return
    config = DistributedConfig(gpus_per_node=requested)
    assert config.gpus_per_node == (available if requested is None else requested)


@settings(
    max_examples=80,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(knob=_SIZE_KNOBS, parallel=_STRATEGIES)
def test_a_size_knob_warns_exactly_under_the_strategies_that_ignore_it(
    knob: tuple[str, object, set[str]],
    parallel: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Silently ignored intent is the failure; a warning is the contract."""
    field, value, valid_under = knob
    # The 3D layout validator demands an explicit positive grid; supply one so
    # the size-knob warning is what this test observes.
    layout = {"dp_size": 1, "pp_size": 1, "tp_size": 1} if parallel == "3d" else {}
    layout[field] = value
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        DistributedConfig(parallel_strategy=parallel, **layout)
    warned = [record for record in caplog.records if field in record.getMessage()]
    expected = parallel not in valid_under and not (not isinstance(value, bool) and value in (0, 1))
    assert bool(warned) == expected, (
        f"{field}={value!r} under {parallel!r}: expected warning={expected}, "
        f"got {[record.getMessage() for record in warned]}"
    )


#: ``zero_stage`` has a ``>= 1`` constraint, so only ``1`` is a quiet value.
_QUIET_CASES = st.sampled_from(
    [(field, quiet) for field in ("tp_size", "pp_size", "dp_size", "fsdp_auto_wrap_min_params") for quiet in (0, 1)]
    # Fields with ``ge=1`` have only ``1`` as a quiet value.
    + [("zero_stage", 1), ("pp_n_microbatches", 1)]
)


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(case=_QUIET_CASES, parallel=_STRATEGIES.filter(lambda name: name != "3d"))
def test_quiet_values_never_warn(case: tuple[str, int], parallel: str, caplog: pytest.LogCaptureFixture) -> None:
    """0/1 mean "derive" / "no-op": neither expresses lost intent."""
    field, quiet = case
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        DistributedConfig(parallel_strategy=parallel, **{field: quiet})
    assert not [record for record in caplog.records if field in record.getMessage()]
