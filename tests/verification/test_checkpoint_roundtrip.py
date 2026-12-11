"""Checkpoint format round-trip and failure-mode tests.

Evidence for CK-3/CK-4/CK-6 in ``docs/verification/invariants.md`` (the
exhaustive path/presence matrices live in ``test_exhaustive_checkpoint.py``).

Run with::

    uv run --frozen pytest tests/verification/test_checkpoint_roundtrip.py -q
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest
import torch

from llm.checkpoint import format as ckpt
from llm.checkpoint.errors import CheckpointIncompleteError

pytestmark = pytest.mark.quick

safetensors = pytest.importorskip("safetensors", reason="checkpoint split layout needs safetensors")

SAVE_ID = "roundtrip-save"
EPOCH = 7


def _write_trio(
    directory: Path,
    stem: str = "latest",
    *,
    save_id: str = SAVE_ID,
    epoch: int = EPOCH,
    include_optional_meta: bool = True,
) -> tuple[Path, Path, Path]:
    _legacy, weights_path, meta_path, extra_state_path = ckpt._resolve_checkpoint_paths(directory / stem)
    ckpt._save_weights_safetensors(
        {
            "blocks.0.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "blocks.1.bias": torch.tensor([0.5, -1.0]),
        },
        weights_path,
        save_id=save_id,
        epoch=epoch,
    )
    meta = {
        "format_version": ckpt.CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "save_id": save_id,
    }
    if include_optional_meta:
        meta.update(
            {
                "loss": 1.75,
                "best_loss": 1.25,
                "model_config": {"hidden_size": 8, "num_layers": 2},
                "llm_version": "0.0.5-verification",
            }
        )
    ckpt._save_metadata_json(meta, meta_path)
    ckpt._save_extra_state_pt(
        {"step": 4, "exp_avg": torch.tensor([0.1, 0.2])},
        {"last_epoch": epoch, "step_count": 40},
        {"scale": 1024.0},
        {"stream_position": 99, "rng": {"seed": 3}},
        extra_state_path,
        save_id=save_id,
        epoch=epoch,
    )
    return weights_path, meta_path, extra_state_path


def test_save_load_roundtrip_preserves_weights_metadata_and_training_state(tmp_path: Path):
    """CK-3: the split trio round-trips every documented payload slot."""
    _write_trio(tmp_path)
    payload = ckpt.load_checkpoint_payload(tmp_path / "latest")
    assert payload is not None
    assert payload["epoch"] == EPOCH
    assert payload["loss"] == 1.75
    assert payload["best_loss"] == 1.25
    assert payload["format_version"] == ckpt.CHECKPOINT_FORMAT_VERSION
    assert payload["model_config"] == {"hidden_size": 8, "num_layers": 2}
    assert isinstance(payload["llm_version"], str)
    assert payload["llm_version"]
    assert payload["optimizer_state"]["step"] == 4
    assert torch.equal(payload["optimizer_state"]["exp_avg"], torch.tensor([0.1, 0.2]))
    assert payload["scheduler_state"] == {"last_epoch": EPOCH, "step_count": 40}
    assert payload["scaler_state"] == {"scale": 1024.0}
    assert payload["extra_state"] == {"stream_position": 99, "rng": {"seed": 3}}
    assert torch.equal(payload["model_state"]["blocks.0.weight"], torch.arange(6, dtype=torch.float32).reshape(2, 3))
    assert torch.equal(payload["model_state"]["blocks.1.bias"], torch.tensor([0.5, -1.0]))

    # Loading is side-effect free: a second read returns the same payload.
    second = ckpt.load_checkpoint_payload(tmp_path / "latest")
    assert second is not None
    assert set(second) == set(payload)
    assert second["epoch"] == payload["epoch"]
    assert second["loss"] == payload["loss"]
    assert set(second["model_state"]) == set(payload["model_state"])
    for name in payload["model_state"]:
        assert torch.equal(second["model_state"][name], payload["model_state"][name])


def test_missing_optional_meta_fields_have_the_documented_defaults(tmp_path: Path):
    """CK-4: absence is not an error; it maps to the documented default values."""
    _write_trio(tmp_path, include_optional_meta=False)
    payload = ckpt.load_checkpoint_payload(tmp_path / "latest")
    assert payload is not None
    assert payload["loss"] is None
    assert payload["best_loss"] == float("inf")
    assert payload["model_config"] is None
    assert payload["llm_version"] is None
    assert payload["optimizer_state"]["step"] == 4


def test_legacy_checkpoint_loads_with_a_deprecation_warning(tmp_path: Path):
    """CK-2: a legacy single-file checkpoint still loads, but warns."""
    _legacy, _weights, _meta, _extra = ckpt._resolve_checkpoint_paths(tmp_path / "old")
    legacy_path = tmp_path / f"old{ckpt.LEGACY_SUFFIX}"
    torch.save(
        {
            "model_state": {"w": torch.ones(2, 2)},
            "model_config": {"hidden_size": 4},
            "epoch": 2,
            "loss": 3.0,
            "best_loss": 2.0,
            "optimizer_state": {"step": 1},
            "scheduler_state": None,
            "scaler_state": None,
            "extra_state": {"cursor": 5},
        },
        legacy_path,
    )
    with pytest.warns(DeprecationWarning, match="legacy checkpoint format"):
        payload = ckpt.load_checkpoint_payload(legacy_path)
    assert payload is not None
    assert payload["epoch"] == 2
    assert payload["extra_state"] == {"cursor": 5}

    # Once ANY split sidecar exists, the frozen legacy file is no longer consulted.
    _write_trio(tmp_path, stem="old")
    payload = ckpt.load_checkpoint_payload(legacy_path)
    assert payload is not None
    assert payload["epoch"] == EPOCH, "the legacy .pt shadowed a newer split checkpoint at the same stem"


def test_saves_are_atomic_and_leave_no_tmp_files(tmp_path: Path):
    """CK-6 (tested): successful writes leave only complete final files.

    The writer goes through ``<target>.tmp`` + fsync + ``os.replace``; the
    crash-injection half of the claim (a crash before replace leaves the old
    target intact) cannot be exercised without killing the process, so only the
    no-residue/completeness half is tested here. The atomicity argument is in
    the report.
    """
    _write_trio(tmp_path)
    residue = [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]
    assert residue == [], f"atomic writers left temporary files behind: {residue}"
    payload = ckpt.load_checkpoint_payload(tmp_path / "latest")
    assert payload is not None
    assert set(payload["model_state"]) == {"blocks.0.weight", "blocks.1.bias"}

    # The meta file is valid, complete JSON and the extra state is a valid pickle.
    meta_path = tmp_path / f"latest{ckpt.META_SUFFIX}"
    json.loads(meta_path.read_text(encoding="utf-8"))
    extra_path = tmp_path / f"latest{ckpt.EXTRA_STATE_SUFFIX}"
    with extra_path.open("rb") as handle:
        blob = torch.load(handle, map_location="cpu", weights_only=True)
    assert set(blob) == {"optimizer_state", "scheduler_state", "scaler_state", "extra_state", "save_id", "epoch"}


def test_partial_sidecar_corruption_raises_instead_of_loading_scratch(tmp_path: Path):
    """CK-2: a torn save must fail loud rather than silently resume from scratch."""
    _weights, meta_path, _extra = _write_trio(tmp_path)
    _extra.unlink()
    with pytest.raises(CheckpointIncompleteError, match="incomplete"):
        ckpt.load_checkpoint_payload(tmp_path / "latest")

    # Truncated meta.json is normalized to a ValueError naming the file.
    _write_trio(tmp_path)
    meta_path.write_text('{"format_version": "2.0"', encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt checkpoint sidecar"):
        ckpt.load_checkpoint_payload(tmp_path / "latest")

    # A non-pickle extra_state is normalized to pickle.UnpicklingError.
    _write_trio(tmp_path)
    (tmp_path / f"latest{ckpt.EXTRA_STATE_SUFFIX}").write_bytes(b"\x00garbage")
    with pytest.raises(pickle.UnpicklingError, match="corrupt checkpoint sidecar"):
        ckpt.load_checkpoint_payload(tmp_path / "latest")


def test_epoch_snapshot_discovery_matches_the_retention_regex(tmp_path: Path):
    """CK-6 helper: retention discovers exactly the four documented sidecar spellings."""
    for name in (
        "epoch_1.safetensors",
        "epoch_2.meta.json",
        "epoch_3.extra_state.pt",
        "epoch_4.pt",
        "epoch_5.safetensors.tmp",
        "not_an_epoch.pt",
        "epoch_7.bin",
        "epoch_8_extra.pt",
        "latest.safetensors",
    ):
        (tmp_path / name).write_bytes(b"")
    found = ckpt._discover_epoch_snapshots(tmp_path)
    assert sorted(found) == [1, 2, 3, 4], f"retention matched the wrong snapshot set: {sorted(found)}"
