"""Multi-node launcher rank assignment.

The documented multi-node flow (``NUM_NODES=2 NODE_RANK=... GPUS_PER_NODE=4``)
was structurally broken: every node spawned ``world_size`` local workers with
ranks ``0..world_size-1`` and never applied ``node_rank``, so both nodes'
workers claimed the same ranks and the rendezvous collided/hung.  These tests
pin the new global-rank arithmetic and the setup wiring.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm.training.core.config import DistributedConfig
from llm.training.core.distributed import DistributedManager
from llm.training.train import _global_rank


@pytest.mark.parametrize(
    ("node_rank", "local_rank", "local_world_size", "expected"),
    [
        (0, 3, 4, 3),  # node 0 keeps local ranks
        (1, 0, 4, 4),  # node 1 starts where node 0 ended
        (1, 3, 4, 7),
        (2, 1, 4, 9),
        (0, 0, 1, 0),  # 1 GPU/node
        (2, 0, 1, 2),  # 1 GPU/node, nodes 0..2
        (5, 2, 8, 42),
    ],
)
def test_global_rank_offsets_by_node(node_rank, local_rank, local_world_size, expected):
    assert _global_rank(node_rank, local_rank, local_world_size) == expected


def test_setup_inits_group_with_global_rank_and_device_with_local_rank():
    """``setup`` must rendezvous with the GLOBAL rank and select the CUDA
    device by the LOCAL rank — the two can differ (node 1, local 0 -> global 4)."""
    with (
        patch("llm.training.core.distributed.dist.init_process_group") as init,
        patch("llm.training.core.distributed.torch.cuda.set_device") as set_dev,
        patch("llm.training.core.distributed.torch.cuda.manual_seed_all"),
        patch("llm.training.core.distributed.torch.cuda.is_available", return_value=True),
        patch("llm.training.core.distributed.torch.cuda.device_count", return_value=8),
        # ``select_cuda_index`` reads free VRAM to prefer the fattest GPU
        # (device select). Simulate "all devices equally free" so
        # the mapping collapses to the historical ``rank % device_count``
        # identity — otherwise the expectation depends on this host's live
        # GPU utilisation.
        patch("llm.training.core.device_select._free_bytes", return_value=10 * 1024**3),
        patch("llm.training.core.distributed.torch.manual_seed"),
    ):
        config = DistributedConfig(num_nodes=2, gpus_per_node=4, node_rank=1)
        manager = DistributedManager(config)
        manager.setup(global_rank=4 + 0, world_size=8, local_rank=0)

    init.assert_called_once_with(
        backend="nccl",
        rank=4,
        world_size=8,
        timeout=timedelta(seconds=config.collective_timeout_seconds),
    )
    set_dev.assert_called_once_with(0)


def test_setup_defaults_local_rank_to_global_rank():
    """Callers (e.g. single-node) that only pass a rank keep the old device
    mapping — global and local coincide so nothing changes."""
    with (
        patch("llm.training.core.distributed.dist.init_process_group") as init,
        patch("llm.training.core.distributed.torch.cuda.set_device") as set_dev,
        patch("llm.training.core.distributed.torch.cuda.manual_seed_all"),
        patch("llm.training.core.distributed.torch.cuda.is_available", return_value=True),
        patch("llm.training.core.distributed.torch.cuda.device_count", return_value=8),
        # See the sibling test: pin free-VRAM readings so device selection is
        # deterministic (equal free -> historical rank mapping), independent
        # of this host's live GPU utilisation.
        patch("llm.training.core.device_select._free_bytes", return_value=10 * 1024**3),
        patch("llm.training.core.distributed.torch.manual_seed"),
    ):
        config = DistributedConfig(num_nodes=1, gpus_per_node=8, node_rank=0)
        manager = DistributedManager(config)
        manager.setup(global_rank=3, world_size=8)

    init.assert_called_once_with(
        backend="nccl",
        rank=3,
        world_size=8,
        timeout=timedelta(seconds=1800),
    )
    set_dev.assert_called_once_with(3)


def test_collective_timeout_default_and_bounds():
    """The group timeout ships conservative by default and is tunable; a
    non-positive value is rejected at config time."""
    assert DistributedConfig().collective_timeout_seconds == 1800
    assert DistributedConfig(collective_timeout_seconds=5).collective_timeout_seconds == 5
    with pytest.raises(ValidationError):
        DistributedConfig(collective_timeout_seconds=0)
    with pytest.raises(ValidationError):
        DistributedConfig(collective_timeout_seconds=-3)


def _timeout_worker(rank, world_size, out_path):
    """rank 0 hits a barrier; rank 1 sleeps well past the group timeout."""
    import os

    os.environ["MASTER_ADDR"] = "127.0.0.254"
    os.environ["MASTER_PORT"] = "29650"
    import torch.distributed as dist

    try:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=2))
        if rank == 0:
            dist.barrier()  # rank 1 never arrives -> bounded TimeoutError
            outcome = "OK(unexpected: barrier completed)"
        else:
            import time

            time.sleep(10)
            outcome = "OK(unexpected: rank1 slept) and barrier"
            dist.barrier()
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001
        outcome = f"EXC {type(exc).__name__}"
    Path(out_path).write_text(outcome)


@pytest.mark.heavy  # torch.multiprocessing spawn: pathological (>300s) on macOS
def test_single_rank_failure_does_not_hang_forever(tmp_path):
    """A rank that never arrives at a collective must surface as a bounded
    timeout error, not an infinite hang."""
    import torch.multiprocessing as mp

    out0 = tmp_path / "r0.txt"
    out1 = tmp_path / "r1.txt"
    procs = [
        mp.Process(target=_timeout_worker, args=(0, 2, str(out0))),
        mp.Process(target=_timeout_worker, args=(1, 2, str(out1))),
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert not any(p.is_alive() for p in procs), "workers hung past the timeout"
    r0 = out0.read_text().strip()
    assert r0.startswith("EXC "), f"survivor should raise bounded timeout, got: {r0}"
    assert r0.split()[1] in {"TimeoutError", "RuntimeError"}, f"unexpected exception: {r0}"


def test_rendezvous_env_never_overwrites_a_launcher_value():
    """``setup`` must only FILL MASTER_ADDR/PORT, never clobber them.

    ``torchrun`` / ``mp.spawn`` / SLURM set these before the process starts. An
    unconditional ``os.environ[...] = config`` would replace a launcher's real
    multi-node address with the config default (127.0.0.1:12355), and every
    worker would rendezvous on node-0 loopback and hang. The existing test
    checks the *semantics*; this one pins the *mechanism* at the source level,
    because a single ``os.environ`` assignment is easy to reintroduce without
    noticing.
    """
    import inspect
    import re

    from llm.training.core.distributed import DistributedManager

    source = inspect.getsource(DistributedManager.setup)
    for var in ("MASTER_ADDR", "MASTER_PORT"):
        direct = re.search(rf'os\.environ\[\s*["\']{var}["\']\s*\]\s*=', source)
        assert direct is None, (
            f"DistributedManager.setup assigns os.environ['{var}'] directly; use "
            "os.environ.setdefault so a launcher-provided rendezvous address wins"
        )
        assert f'setdefault("{var}"' in source or f"setdefault('{var}'" in source, (
            f"DistributedManager.setup no longer fills {var} from the config"
        )


def test_no_library_code_seeds_the_global_torch_rng():
    """Tasks must scope their seeds; a bare ``torch.manual_seed`` leaks globally.

    ``DistillationTask`` used to call ``torch.manual_seed`` during
    ``build_model`` and never restore the generator, so anything drawing from
    the global stream afterwards implicitly depended on whether that task had
    been built. Seeding inside ``build_model`` is legitimate — it must be
    wrapped in ``torch.random.fork_rng``.
    """
    import pathlib
    import re

    import llm.training.tasks.distill_task as distill

    tasks_dir = pathlib.Path(distill.__file__).parent
    problems: list[str] = []
    for path in sorted(tasks_dir.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "manual_seed" not in source:
            continue
        if "fork_rng" in source:
            continue  # scoped — fine
        offenders = re.findall(r"^.*torch\.manual_seed\(.*$", source, re.MULTILINE)
        problems.append(f"{path.name}: {offenders[0].strip()[:70]}")
    assert not problems, "task code seeds the global RNG without fork_rng:\n  " + "\n  ".join(problems)


# --- Teardown must survive a failing barrier ---


def test_monitored_barrier_swallows_failures_so_cleanup_can_run():
    """A failing teardown barrier must NOT prevent ``cleanup()`` from running.

    ``train_worker``'s ``finally`` does ``monitored_barrier()`` and then
    ``cleanup()``. If the barrier re-raised, the process group would never be
    destroyed on the rank that failed — the exact wedge the monitored barrier
    exists to avoid. ``monitored_barrier`` therefore logs and returns.
    """
    from unittest.mock import patch

    import torch.distributed as dist

    from llm.training.core.distributed import DistributedManager

    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_backend", return_value="gloo"),
        patch.object(dist, "monitored_barrier", side_effect=RuntimeError("rank missing")),
    ):
        # Must not raise.
        DistributedManager.monitored_barrier()


def test_monitored_barrier_is_a_noop_before_init():
    """Teardown runs on paths where the group was never created."""
    from unittest.mock import patch

    import torch.distributed as dist

    from llm.training.core.distributed import DistributedManager

    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=False),
        patch.object(dist, "monitored_barrier") as barrier,
    ):
        DistributedManager.monitored_barrier()
        barrier.assert_not_called()


def test_failed_checkpoint_save_leaves_no_partial_files(tmp_path):
    """A save that dies mid-write must not leave ``.tmp`` residue behind.

    Level-triggered checkpoints run unattended; a failed save that left a
    half-written ``.tmp`` sitting beside a good trio is how a later debug
    session mistakes garbage for a checkpoint (and how disk fills up silently).
    """
    # Patch the manager's binding, not ``format``'s: ``manager`` imports the
    # helper by name, so rebinding it in ``llm.checkpoint.format`` would not
    # affect the call site.
    import llm.checkpoint.manager as checkpoint_module
    from llm.models.decoder import DecoderModel
    from llm.training.core.checkpoint import CheckpointConfig, CheckpointManager

    config = {"vocab_size": 32, "hidden_size": 16, "num_layers": 1, "num_heads": 2, "max_seq_len": 16}
    logger = logging.getLogger("test-partial")
    logger.addHandler(logging.NullHandler())
    manager = CheckpointManager(CheckpointConfig(checkpoint_dir=str(tmp_path), save_interval=1), rank=0, logger=logger)
    model = DecoderModel(**config)

    real_save = checkpoint_module._save_weights_safetensors

    def _fail(*_args, **_kwargs):
        raise OSError("simulated disk full")

    checkpoint_module._save_weights_safetensors = _fail
    try:
        with pytest.raises(OSError, match="simulated disk full"):
            manager.save_checkpoint(1, model, None, None, None, 1.0, model_config=config)
    finally:
        checkpoint_module._save_weights_safetensors = real_save

    leftovers = sorted(p.name for p in tmp_path.iterdir())
    assert not leftovers, f"a failed save left files behind: {leftovers}"


def test_setup_binds_the_cuda_device_before_initialising_the_group():
    """NCCL attaches the process group to whatever device is CURRENT at
    ``init_process_group`` time.

    Binding afterwards is too late in two ways: every rank is still on GPU 0
    when the group forms (NCCL then rejects the group for ranks sharing a
    device, or "guesses device ID based on global rank" — which is wrong under
    the free-VRAM mapping), and on a real 4-free-A100 host it showed up as a
    rank that had bound ``cuda:0`` and then trained on ``cuda:3``. Every GPU
    e2e in this repo binds first for this reason; the production launcher did
    not, and no test checked the ORDER.
    """
    calls: list[str] = []
    with (
        patch(
            "llm.training.core.distributed.dist.init_process_group",
            side_effect=lambda **kwargs: calls.append("init_process_group"),
        ),
        patch(
            "llm.training.core.distributed.torch.cuda.set_device",
            side_effect=lambda index: calls.append(f"set_device:{index}"),
        ),
        patch("llm.training.core.distributed.torch.cuda.manual_seed_all"),
        patch("llm.training.core.distributed.torch.cuda.is_available", return_value=True),
        patch("llm.training.core.distributed.torch.cuda.device_count", return_value=4),
        # All cards equally free, so the mapping is the historical identity and
        # the expectation does not depend on this host's live GPU utilisation.
        patch("llm.training.core.device_select._free_bytes", return_value=10 * 1024**3),
        patch("llm.training.core.distributed.torch.manual_seed"),
    ):
        config = DistributedConfig(num_nodes=1, gpus_per_node=2, node_rank=0)
        DistributedManager(config).setup(global_rank=1, world_size=2, local_rank=1, local_world_size=2)

    assert calls[:2] == ["set_device:1", "init_process_group"], (
        f"the device must be bound before the group is initialised, got {calls}"
    )


def test_setup_maps_two_ranks_onto_distinct_cards_from_one_snapshot():
    """Two ranks of the same job must never be assigned one card.

    Each rank sampling its own free-VRAM reading is a race — measured on 4 free
    A100s, 2 of 6 two-rank starts put both ranks on one GPU, which NCCL reports
    as "Multiple Ranks are using the same GPU/Partition". The mapping is now
    derived once and read by every rank.
    """
    assigned: dict[int, int] = {}
    # Every rank of the job runs setup() independently; capture what each binds.
    for local_rank in (0, 1):
        with (
            patch("llm.training.core.distributed.dist.init_process_group"),
            patch(
                "llm.training.core.distributed.torch.cuda.set_device",
                side_effect=lambda index, lr=local_rank: assigned.__setitem__(lr, index),
            ),
            patch("llm.training.core.distributed.torch.cuda.manual_seed_all"),
            patch("llm.training.core.distributed.torch.cuda.is_available", return_value=True),
            patch("llm.training.core.distributed.torch.cuda.device_count", return_value=4),
            patch("llm.training.core.device_select._free_bytes", return_value=10 * 1024**3),
            patch("llm.training.core.distributed.torch.manual_seed"),
        ):
            config = DistributedConfig(num_nodes=1, gpus_per_node=2, node_rank=0)
            DistributedManager(config).setup(
                global_rank=local_rank, world_size=2, local_rank=local_rank, local_world_size=2
            )

    assert sorted(assigned) == [0, 1], f"both ranks must be assigned, got {assigned}"
    assert len(set(assigned.values())) == 2, f"ranks collided on one card: {assigned}"
