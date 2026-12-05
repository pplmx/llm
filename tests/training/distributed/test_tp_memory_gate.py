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


def test_every_multirank_spawn_uses_the_shared_gate():
    """No spawn path may keep its own lower threshold."""
    import inspect

    from tests.training.distributed import test_tensor_parallel as module

    for helper in ("_run_parity_2d", "_run_flash_parity", "_run_mla_parity", "_run_wrap"):
        source = inspect.getsource(getattr(module, helper))
        assert "TP_MIN_FREE_BYTES" in source, f"{helper} does not consult the shared gate"
