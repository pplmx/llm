"""The multi-rank TP spawn gate must be high enough to be a gate at all.

`_run_parity_2d` and its siblings skip when fewer than `world_size` devices have
`TP_MIN_FREE_BYTES` free. At 1 GiB that was not a gate: a host whose 80 GB cards
each had ~2.7 GB free passed it, the spawn started, and every rank then died
with `Cuda failure 2 'out of memory'` — a crash where the gate exists to produce
a clean skip. Measured on such a host: the four-GPU parity and wrap-roundtrip
tests and the six-GPU wide-grid test failed this way, while the eight-GPU test
(already passing 16 GiB explicitly) skipped correctly.
"""

from __future__ import annotations

import pytest

from tests.support.devices import MIN_FREE_VRAM_BYTES

pytestmark = pytest.mark.quick


def test_the_tp_spawn_gate_is_far_above_the_generic_device_gate():
    """A multi-rank spawn needs real headroom, not just 'some' free VRAM.

    `MIN_FREE_VRAM_BYTES` (512 MiB) answers "may I put a tensor on this device";
    a TP+DP spawn supervises several ranks that each build the model. Reusing
    the generic threshold made the spawn fail inside NCCL instead of skipping.
    """
    from tests.training.distributed.test_tensor_parallel import TP_MIN_FREE_BYTES

    assert TP_MIN_FREE_BYTES > MIN_FREE_VRAM_BYTES * 8, (
        f"TP gate {TP_MIN_FREE_BYTES} is too close to the generic device gate "
        f"{MIN_FREE_VRAM_BYTES}; a spawn passing it would still OOM"
    )


def test_the_tp_spawn_gate_is_bounded_so_a_normal_box_still_runs():
    """It must gate on a depleted host, not on every host.

    A fresh 80 GB card has far more than this free; the number only has to be
    large enough that a multi-rank spawn gets real headroom.
    """
    from tests.training.distributed.test_tensor_parallel import TP_MIN_FREE_BYTES

    assert TP_MIN_FREE_BYTES <= 32 * 1024**3, (
        f"TP gate {TP_MIN_FREE_BYTES} would skip the suite on hosts that could run it"
    )


def test_the_e2e_engine_gate_matches_the_unit_suite_gate():
    """The twin constant in `tests/e2e/` must not drift back down.

    `tests/e2e/test_tp_dp_2d_engine.py` carried the identical 1 GiB constant
    and produced the identical `Cuda failure 2 'out of memory'` crashes on the
    same host — fixing only the unit-suite copy left five e2e tests failing.
    This is the sibling check the first fix should have made.
    """
    from tests.e2e.test_tp_dp_2d_engine import ENGINE_2D_MIN_FREE_BYTES
    from tests.training.distributed.test_tensor_parallel import TP_MIN_FREE_BYTES

    assert ENGINE_2D_MIN_FREE_BYTES == TP_MIN_FREE_BYTES, (
        "the two multi-rank TP gates disagree; one of them will crash instead of skipping"
    )


def test_the_two_gpu_gate_stays_modest_because_two_rank_spawns_fit():
    """Not every spawn needs the same headroom, and over-gating hides coverage.

    The two-rank TP serve/roundtrip e2e tests complete on a host with ~2.7 GB
    free per card (measured: they pass there), so raising *their* 1 GiB gate to
    16 GiB would skip tests that can actually run. The gate has to match what
    each spawn needs, not be a single global number.
    """
    from tests.e2e.test_serve_tp_checkpoint import SERVE_MIN_FREE_BYTES

    assert SERVE_MIN_FREE_BYTES < 16 * 1024**3, (
        "the two-rank gate was raised to the multi-rank value; those tests run fine on a small free budget"
    )


def test_every_multirank_spawn_uses_the_shared_gate():
    """No spawn path may keep its own lower threshold."""
    import inspect

    from tests.training.distributed import test_tensor_parallel as module

    for helper in ("_run_parity_2d", "_run_flash_parity", "_run_mla_parity", "_run_wrap"):
        source = inspect.getsource(getattr(module, helper))
        assert "TP_MIN_FREE_BYTES" in source, f"{helper} does not consult the shared gate"


# --- a distributed strategy that silently degrades must say so --------------
#
# `wrap_model_for_training` returns the model unchanged for DDP/FSDP on CPU,
# which is correct — those wrappers need CUDA `device_ids`. But it did so
# SILENTLY, so a config asking for `parallel_strategy: ddp` with several ranks on
# CPU trained as a single process while the run reported the strategy it never
# used. Nothing is wrong with the model; what is wrong is not being told.


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_a_multi_rank_cpu_request_warns_that_it_is_training_single_process(caplog, strategy: str):
    import logging

    import torch
    import torch.nn as nn

    from llm.training.distributed.parallel import wrap_model_for_training

    model = nn.Linear(4, 4)
    with caplog.at_level(logging.WARNING, logger="llm.training.distributed.parallel"):
        result = wrap_model_for_training(model, parallel_strategy=strategy, device=torch.device("cpu"), world_size=2)

    assert result is model, "the CPU path must still return the model unchanged"
    assert strategy in caplog.text
    assert "SINGLE process" in caplog.text, "the warning must say what actually happens"


def test_a_single_rank_cpu_request_stays_quiet(caplog):
    """world_size=1 is not a degradation — one rank IS the whole job."""
    import logging

    import torch
    import torch.nn as nn

    from llm.training.distributed.parallel import wrap_model_for_training

    with caplog.at_level(logging.WARNING, logger="llm.training.distributed.parallel"):
        wrap_model_for_training(nn.Linear(4, 4), parallel_strategy="ddp", device=torch.device("cpu"), world_size=1)

    assert caplog.text == "", f"a single-rank run should not warn, got: {caplog.text}"
