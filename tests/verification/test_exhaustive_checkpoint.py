"""Exhaustive checks for checkpoint path resolution and presence semantics.

Evidence for CK-1..CK-4 in ``docs/verification/invariants.md``.

Two finite state spaces are enumerated completely:

* every accepted spelling of a checkpoint stem (bare stem, legacy ``.pt``, and
  each of the three v2 sidecar suffixes) over a set of representative stems,
  asserting the resolver's output is spelling-invariant, idempotent, and keeps
  dotted stems intact;
* all ``2**4`` presence combinations of the legacy file plus the three v2
  sidecars, asserting the documented load outcome for each (``None`` /
  payload / ``CheckpointIncompleteError``, with the split layout authoritative
  whenever any sidecar exists).

Run with::

    uv run --frozen pytest tests/verification/test_exhaustive_checkpoint.py -q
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

STEMS = ("latest", "run.2026-12-05", "model.v2", "a.b.c.d", "epoch_12")
SPELLING_SUFFIXES = ("", ckpt.LEGACY_SUFFIX, ckpt.SAFETENSORS_SUFFIX, ckpt.META_SUFFIX, ckpt.EXTRA_STATE_SUFFIX)
SPLIT_SAVE_ID = "verification-save"
SPLIT_EPOCH = 3


def _canonical(stem: str, directory: Path) -> tuple[Path, Path, Path, Path]:
    base = directory / stem
    return (
        base.with_name(stem + ckpt.LEGACY_SUFFIX),
        base.with_name(stem + ckpt.SAFETENSORS_SUFFIX),
        base.with_name(stem + ckpt.META_SUFFIX),
        base.with_name(stem + ckpt.EXTRA_STATE_SUFFIX),
    )


def _write_split_trio(
    directory: Path,
    stem: str,
    *,
    save_id: str | None = SPLIT_SAVE_ID,
    epoch: int = SPLIT_EPOCH,
    loss: float = 1.25,
    best_loss: float = 1.0,
    model_config: dict | None = None,
) -> tuple[Path, Path, Path]:
    legacy, weights_path, meta_path, extra_state_path = _canonical(stem, directory)
    ckpt._save_weights_safetensors(
        {"weight": torch.arange(4, dtype=torch.float32).reshape(2, 2)},
        weights_path,
        save_id=save_id,
        epoch=epoch,
    )
    ckpt._save_metadata_json(
        {
            "format_version": ckpt.CHECKPOINT_FORMAT_VERSION,
            "epoch": epoch,
            "loss": loss,
            "best_loss": best_loss,
            "model_config": model_config if model_config is not None else {"hidden_size": 4},
            "save_id": save_id,
        },
        meta_path,
    )
    ckpt._save_extra_state_pt(
        {"step": 2},
        {"last_epoch": epoch},
        None,
        {"cursor": 7},
        extra_state_path,
        save_id=save_id or "",
        epoch=epoch,
    )
    return legacy, weights_path, meta_path


def _write_legacy(directory: Path, stem: str, *, epoch: int = 9) -> Path:
    legacy, _weights, _meta, _extra = _canonical(stem, directory)
    torch.save(
        {
            "model_state": {"weight": torch.arange(4, dtype=torch.float32)},
            "model_config": {"hidden_size": 4},
            "epoch": epoch,
            "loss": 9.0,
            "best_loss": 8.0,
            "optimizer_state": None,
            "scheduler_state": None,
            "scaler_state": None,
            "extra_state": None,
        },
        legacy,
    )
    return legacy


def _load_outcome(path: Path) -> tuple[str, object]:
    try:
        payload = ckpt.load_checkpoint_payload(path)
    except CheckpointIncompleteError:
        return "incomplete", CheckpointIncompleteError
    except (ValueError, pickle.UnpicklingError) as exc:
        return "error", type(exc)
    return ("none" if payload is None else "payload"), payload


def test_suffix_resolution_is_spelling_invariant_and_idempotent(tmp_path: Path):
    """Exhaustive over every accepted suffix spelling of every representative stem.

    CK-1: the loader must find exactly the files the writer created, no matter
    which of the four paths (or the bare stem) the caller hands it. Re-resolving
    any returned path must yield the same four paths (idempotence), otherwise
    save/load disagree and the checkpoint is silently "missing".
    """
    checked = 0
    for stem in STEMS:
        expected = _canonical(stem, tmp_path)
        for suffix in SPELLING_SUFFIXES:
            resolved = ckpt._resolve_checkpoint_paths(tmp_path / (stem + suffix))
            assert resolved == expected, f"{(stem + suffix)!r} resolved to {resolved}, expected {expected}"
            for resolved_path in resolved:
                assert ckpt._resolve_checkpoint_paths(resolved_path) == expected
                checked += 1
    assert checked == len(STEMS) * len(SPELLING_SUFFIXES) * 4

    # An unrecognised suffix is part of the stem, not stripped: a file called
    # "model.bin" resolves to "model.bin.pt" / "model.bin.safetensors", ...
    unknown = ckpt._resolve_checkpoint_paths(tmp_path / "model.bin")
    assert tuple(path.name for path in unknown) == (
        "model.bin.pt",
        "model.bin.safetensors",
        "model.bin.meta.json",
        "model.bin.extra_state.pt",
    )
    # Only ONE recognised suffix is stripped (documented single-strip rule).
    doubled = ckpt._resolve_checkpoint_paths(tmp_path / "model.meta.json.meta.json")
    assert doubled[2].name == "model.meta.json.meta.json"


def test_presence_matrix_matches_the_documented_load_semantics(tmp_path: Path):
    """Exhaustive over all 16 legacy/sidecar presence combinations (CK-2/CK-3).

    Bit 0..2 select ``.safetensors`` / ``.meta.json`` / ``.extra_state.pt``;
    bit 3 selects the legacy ``.pt``. Expectations:

    * no split sidecar + no legacy -> ``None``;
    * no split sidecar + legacy -> legacy payload (split loader never ran);
    * 1-2 split sidecars -> ``CheckpointIncompleteError`` (regardless of
      legacy: the split layout is authoritative whenever any sidecar exists);
    * all 3 split sidecars -> split payload, with the split values winning over
      a coexisting (frozen, pre-migration) legacy file.
    """
    checked = 0
    for mask in range(16):
        directory = tmp_path / f"case-{mask:02d}"
        directory.mkdir()
        stem = "latest"
        weight_bits = [bool(mask & 1), bool(mask & 2), bool(mask & 4)]
        legacy_present = bool(mask & 8)
        if any(weight_bits):
            _write_split_trio(directory, stem)
            _legacy_path, weights_path, meta_path, extra_state_path = _canonical(stem, directory)
            if not weight_bits[0]:
                weights_path.unlink()
            if not weight_bits[1]:
                meta_path.unlink()
            if not weight_bits[2]:
                extra_state_path.unlink()
        if legacy_present:
            _write_legacy(directory, stem, epoch=9)

        outcome, detail = _load_outcome(directory / stem)
        split_count = sum(weight_bits)
        if split_count == 0:
            if legacy_present:
                assert outcome == "payload", f"mask={mask}: legacy-only checkpoint was not loaded"
                assert detail["epoch"] == 9
            else:
                assert outcome == "none", f"mask={mask}: expected no checkpoint"
        elif split_count < 3:
            assert outcome == "incomplete", f"mask={mask}: partial split trio must fail loud, got {outcome}"
        else:
            assert outcome == "payload", f"mask={mask}: complete split trio did not load: {outcome}"
            assert detail["epoch"] == SPLIT_EPOCH, "the split layout must be authoritative over a stale legacy file"

        # Every spelling of this stem must produce the same outcome.
        for suffix in SPELLING_SUFFIXES:
            spelled_outcome, _ = _load_outcome(directory / (stem + suffix))
            assert spelled_outcome == outcome, f"mask={mask}: spelling {suffix!r} disagreed ({spelled_outcome})"
            checked += 1
    assert checked == 16 * len(SPELLING_SUFFIXES)


def test_cross_sidecar_stamp_mismatches_are_rejected(tmp_path: Path):
    """CK-4: the three sidecars must prove they came from one atomic save."""

    def fresh(case: str) -> tuple[Path, Path, Path, Path]:
        directory = tmp_path / case
        directory.mkdir()
        _write_split_trio(directory, "latest")
        return _canonical("latest", directory)

    # meta.save_id != extra.save_id
    _legacy_path, _weights_path, meta_path, _extra_state_path = fresh("save-id-meta-vs-extra")
    meta = json.loads(meta_path.read_text())
    meta["save_id"] = "different-save"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="save_id"):
        ckpt.load_checkpoint_payload(meta_path.parent / "latest")

    # weights.save_id != meta.save_id
    _legacy_path, weights_path, meta_path, _extra_state_path = fresh("save-id-weights-vs-meta")
    ckpt._save_weights_safetensors(
        {"weight": torch.arange(4, dtype=torch.float32)}, weights_path, save_id="different-save", epoch=SPLIT_EPOCH
    )
    with pytest.raises(ValueError, match=r"weights\.safetensors save_id"):
        ckpt.load_checkpoint_payload(meta_path.parent / "latest")

    # meta.epoch != extra.epoch
    _legacy_path, weights_path, meta_path, _extra_state_path = fresh("epoch-meta-vs-extra")
    meta = json.loads(meta_path.read_text())
    meta["epoch"] = SPLIT_EPOCH + 1
    meta_path.write_text(json.dumps(meta))
    ckpt._save_weights_safetensors(
        {"weight": torch.arange(4, dtype=torch.float32)},
        weights_path,
        save_id=SPLIT_SAVE_ID,
        epoch=SPLIT_EPOCH + 1,
    )
    with pytest.raises(ValueError, match=r"meta\.json epoch"):
        ckpt.load_checkpoint_payload(meta_path.parent / "latest")

    # weights.epoch != meta.epoch (save ids stay consistent)
    _legacy_path, weights_path, meta_path, _extra_state_path = fresh("epoch-weights-vs-meta")
    ckpt._save_weights_safetensors(
        {"weight": torch.arange(4, dtype=torch.float32)},
        weights_path,
        save_id=SPLIT_SAVE_ID,
        epoch=SPLIT_EPOCH + 1,
    )
    with pytest.raises(ValueError, match=r"weights\.safetensors epoch"):
        ckpt.load_checkpoint_payload(meta_path.parent / "latest")


def test_corrupt_sidecars_raise_normalized_errors(tmp_path: Path):
    """A torn meta.json / extra_state.pt must name the file, not leak parser internals."""
    directory = tmp_path / "corrupt"
    directory.mkdir()
    _legacy_path, _weights_path, meta_path, extra_state_path = _canonical("latest", directory)

    _write_split_trio(directory, "latest")
    meta_path.write_text("{ not json")
    with pytest.raises(ValueError, match="corrupt checkpoint sidecar"):
        ckpt.load_checkpoint_payload(directory / "latest")

    _write_split_trio(directory, "latest")
    extra_state_path.write_bytes(b"not a torch pickle")
    with pytest.raises(pickle.UnpicklingError, match="corrupt checkpoint sidecar"):
        ckpt.load_checkpoint_payload(directory / "latest")


def test_model_config_compat_fields_and_absent_field_semantics():
    """CK-5: every compat field has a legacy default, and absence is interpreted.

    Enumerates all fields: shape fields (mapped to ``_MISSING``) treat absence
    as uninformative, behavioural fields compare against the value that was the
    default at introduction time, and a field missing from the CURRENT config
    is always ignored.
    """
    compat_fields = set(ckpt._CONFIG_COMPAT_FIELDS)
    assert compat_fields == set(ckpt._LEGACY_VALUE_FOR_ABSENT_FIELD), (
        "every _CONFIG_COMPAT_FIELDS entry must decide how an older sidecar's absence is read"
    )
    assert ckpt._model_config_mismatches({}, {}) == {}

    def different(value: object) -> object:
        if value is ckpt._MISSING:
            return 1
        if isinstance(value, bool):
            return not value
        if isinstance(value, str):
            return value + "-different"
        if value is None:
            return 0
        return value + 1  # type: ignore[operator]

    for field in ckpt._CONFIG_COMPAT_FIELDS:
        legacy = ckpt._LEGACY_VALUE_FOR_ABSENT_FIELD[field]
        if legacy is ckpt._MISSING:
            # Shape field: absence in the sidecar is uninformative.
            assert ckpt._model_config_mismatches({field: 8}, {}) == {}
            assert ckpt._model_config_mismatches({field: 8}, {field: 16}) == {field: (16, 8)}
        else:
            # Absence means "trained with the default at the time".
            assert ckpt._model_config_mismatches({field: legacy}, {}) == {}, (
                f"absent {field} with current value == historical default must not mismatch"
            )
            mismatches = ckpt._model_config_mismatches({field: different(legacy)}, {})
            assert mismatches == {field: (legacy, different(legacy))}, (
                f"absent {field} should compare the historical default {legacy!r}, got {mismatches}"
            )
            present = ckpt._model_config_mismatches({field: legacy}, {field: different(legacy)})
            assert present == {field: (different(legacy), legacy)}
        # A field missing from the current (expected) config is skipped.
        assert ckpt._model_config_mismatches({}, {field: different(legacy)}) == {}
