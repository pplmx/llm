"""Invariants for checkpoint migration and epoch-retention.

Evidence for CK-MIG-1 and CK-RET-1 in ``docs/verification/invariants.md``.

Migration converts a legacy single-file checkpoint into the v2 split trio and
must preserve the payload; it must refuse to clobber without ``overwrite`` and
optionally remove the legacy file only with ``in_place``. Retention keeps the
newest ``keep_last_n`` epoch snapshots by save time (mtime, epoch number as the
tie-break), removes EVERY sidecar of an evicted snapshot, and never touches
``latest``/``best``.

Run with::

    uv run --frozen pytest tests/verification/test_checkpoint_retention_invariants.py -q
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
import torch

from llm.checkpoint.errors import CheckpointMigrationError
from llm.checkpoint.format import convert_legacy_checkpoint_to_split, load_checkpoint_payload
from llm.checkpoint.manager import CheckpointManager
from llm.training.core.config import CheckpointConfig

pytestmark = pytest.mark.quick


def _legacy_payload() -> dict:
    return {
        "model_state": {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
        "model_config": {"hidden_size": 4},
        "epoch": 3,
        "loss": 1.25,
        "best_loss": 1.0,
        "optimizer_state": {"step": 7},
        "scheduler_state": {"last_epoch": 3},
        "scaler_state": None,
        "extra_state": {"cursor": 11},
    }


def test_ck_mig_1_legacy_conversion_preserves_the_payload_and_guards_overwrite(tmp_path: Path):
    """CK-MIG-1: legacy -> split conversion is payload-preserving and guarded.

    The converted trio loads with identical weights/config/epoch/training state;
    the legacy file is kept unless ``in_place=True``; re-converting without
    ``overwrite`` raises ``CheckpointMigrationError`` (the split layout is
    already there); ``overwrite=True`` replaces it; ``in_place=True`` deletes
    only the legacy file after a successful conversion.
    """
    legacy = tmp_path / "run.pt"
    torch.save(_legacy_payload(), legacy)
    converted = convert_legacy_checkpoint_to_split(legacy)
    assert set(converted) == {"weights", "meta", "extra_state"}
    assert all(path.exists() for path in converted.values())
    assert legacy.exists(), "migration without in_place must keep the legacy file"

    payload = load_checkpoint_payload(legacy)
    assert payload is not None
    assert payload["epoch"] == 3
    assert payload["loss"] == 1.25
    assert payload["best_loss"] == 1.0
    assert payload["model_config"] == {"hidden_size": 4}
    assert payload["optimizer_state"] == {"step": 7}
    assert payload["scheduler_state"] == {"last_epoch": 3}
    assert payload["extra_state"] == {"cursor": 11}
    assert torch.equal(payload["model_state"]["w"], torch.arange(6, dtype=torch.float32).reshape(2, 3))

    with pytest.raises(CheckpointMigrationError, match="already exists"):
        convert_legacy_checkpoint_to_split(legacy)
    convert_legacy_checkpoint_to_split(legacy, overwrite=True)

    disappeared = tmp_path / "gone.pt"
    torch.save(_legacy_payload(), disappeared)
    convert_legacy_checkpoint_to_split(disappeared, in_place=True)
    assert not disappeared.exists(), "in_place=False/True contract violated"
    assert load_checkpoint_payload(tmp_path / "gone") is not None

    with pytest.raises(CheckpointMigrationError, match="not found"):
        convert_legacy_checkpoint_to_split(tmp_path / "missing.pt")

    not_a_checkpoint = tmp_path / "other.pt"
    torch.save({"weights": torch.zeros(2)}, not_a_checkpoint)
    with pytest.raises(CheckpointMigrationError, match="does not appear"):
        convert_legacy_checkpoint_to_split(not_a_checkpoint)


def _make_epoch_snapshot(directory: Path, epoch: int, mtime: float | None) -> None:
    for suffix in (".safetensors", ".meta.json", ".extra_state.pt"):
        path = directory / f"epoch_{epoch}{suffix}"
        path.write_bytes(b"x")
        if mtime is not None:
            os.utime(path, (mtime, mtime))


def _snapshot_epochs(directory: Path) -> list[int]:
    epochs = set()
    for path in directory.iterdir():
        if path.name.startswith("epoch_") and path.name.endswith((".safetensors", ".meta.json", ".extra_state.pt")):
            epochs.add(int(path.name.split("_")[1].split(".")[0]))
    return sorted(epochs)


def _manager(directory: Path, keep_last_n: int) -> CheckpointManager:
    config = CheckpointConfig(checkpoint_dir=str(directory), keep_last_n=keep_last_n)
    return CheckpointManager(config, rank=0, logger=logging.getLogger("verification"))


def test_ck_ret_1_retention_keeps_the_newest_snapshots_and_removes_complete_trios(tmp_path: Path):
    """CK-RET-1: retention keeps exactly the newest ``keep_last_n`` epochs.

    Enumerated over five epochs with strictly increasing mtime, a
    larger-than-corpus limit, and an all-equal-mtime tie:
    (a) keep 2 -> epochs 4,5 remain, each with all three sidecars; 1-3 are
    removed completely;
    (b) keep 10 -> all epochs remain;
    (c) equal mtimes + keep 1 -> the HIGHER epoch number wins the tie;
    ``latest.*`` / ``best.*`` and non-epoch files are never removed, and the
    in-memory ``checkpoints_saved`` list is pruned to the same limit.
    """
    # (a) increasing mtime, keep 2
    directory = tmp_path / "retain"
    directory.mkdir()
    for epoch in range(1, 6):
        _make_epoch_snapshot(directory, epoch, mtime=1000.0 + epoch)
    (directory / "latest.safetensors").write_bytes(b"l")
    (directory / "best.meta.json").write_bytes(b"b")
    manager = _manager(directory, keep_last_n=2)
    manager.checkpoints_saved = [directory / f"epoch_{epoch}.pt" for epoch in range(1, 7)]
    manager._cleanup_old_checkpoints()
    assert _snapshot_epochs(directory) == [4, 5]
    for epoch in (1, 2, 3):
        for suffix in (".safetensors", ".meta.json", ".extra_state.pt"):
            assert not (directory / f"epoch_{epoch}{suffix}").exists(), f"epoch {epoch}{suffix} survived retention"
    assert (directory / "latest.safetensors").exists()
    assert (directory / "best.meta.json").exists()
    assert len(manager.checkpoints_saved) == 2

    # (b) limit larger than the corpus
    directory = tmp_path / "keep-all"
    directory.mkdir()
    for epoch in range(1, 4):
        _make_epoch_snapshot(directory, epoch, mtime=2000.0 + epoch)
    _manager(directory, keep_last_n=10)._cleanup_old_checkpoints()
    assert _snapshot_epochs(directory) == [1, 2, 3]

    # (c) equal mtimes: epoch number breaks the tie (higher wins)
    directory = tmp_path / "tie"
    directory.mkdir()
    for epoch in range(1, 6):
        _make_epoch_snapshot(directory, epoch, mtime=3000.0)
    _manager(directory, keep_last_n=1)._cleanup_old_checkpoints()
    assert _snapshot_epochs(directory) == [5]
