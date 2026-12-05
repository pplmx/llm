"""Tests for ``llm migrate-ckpt`` — convert legacy v0.0.5 ``.pt`` to v2 split layout.

The CLI is a thin wrapper around
:func:`llm.training.core.checkpoint.convert_legacy_checkpoint_to_split`,
plus an optional round-trip ``--verify`` check. These tests exercise
both halves:

1. **Conversion logic** — atomic writes, refusal to clobber existing
   sidecars, ``--in-place`` deletion, error paths (missing legacy,
   already-converted, ambiguous path).
2. **CLI surface** — Typer invocation via ``CliRunner`` covers
   ``--dry-run`` (no writes), ``--in-place`` (legacy deletion),
   ``--verify`` (round-trip + exit code 2 on mismatch), and the
   error exit code 1 paths.

The tests use a hand-written v0.0.5-era blob (single ``torch.save``
with the legacy key schema) instead of running a real training
job — that's enough to exercise every code path without bringing
in the full training engine.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from llm.cli.migrate_ckpt import app
from llm.training.core.checkpoint import (
    EXTRA_STATE_SUFFIX,
    META_SUFFIX,
    SAFETENSORS_SUFFIX,
    CheckpointMigrationError,
    convert_legacy_checkpoint_to_split,
    load_checkpoint_payload,
)
from tests.support.ansi import strip_ansi

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def legacy_checkpoint(tmp_path: Path) -> Path:
    """Write a v0.0.5-era single-file .pt blob at ``tmp_path/legacy.pt``.

    The blob mirrors the schema ``CheckpointManager.save_checkpoint``
    produced before commit ``4b9cf68``: a single dict with model +
    optimizer + scheduler + scaler + extra_state + epoch + loss +
    best_loss + model_config keys.
    """
    legacy = tmp_path / "legacy.pt"
    blob = {
        "epoch": 7,
        "loss": 0.42,
        "best_loss": 0.18,
        "model_state": {
            "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "bias": torch.zeros(4),
        },
        "model_config": {
            "vocab_size": 100,
            "hidden_size": 16,
            "num_layers": 1,
        },
        "optimizer_state": {"step": 100, "param_groups": [{"lr": 1e-3}]},
        "scheduler_state": None,
        "scaler_state": None,
        "extra_state": {"stream_data": {"0": {"line_index": 13}}},
    }
    torch.save(blob, legacy)
    return legacy


@pytest.fixture
def cli_runner() -> CliRunner:
    """Typer's in-process CLI runner; no subprocess overhead."""
    return CliRunner()


# ---------------------------------------------------------------------------
# Conversion logic (the public helper)
# ---------------------------------------------------------------------------


class TestConvertLegacyCheckpointToSplit:
    """The ``convert_legacy_checkpoint_to_split`` helper."""

    def test_writes_three_sidecars(self, legacy_checkpoint: Path, tmp_path: Path):
        result = convert_legacy_checkpoint_to_split(legacy_checkpoint)
        stem = legacy_checkpoint.with_suffix("")
        assert result["weights"] == stem.with_suffix(SAFETENSORS_SUFFIX)
        assert result["meta"] == Path(str(stem) + META_SUFFIX)
        assert result["extra_state"] == Path(str(stem) + EXTRA_STATE_SUFFIX)
        for p in result.values():
            assert p.exists()

    def test_meta_json_carries_metadata_and_format_version(self, legacy_checkpoint: Path):
        result = convert_legacy_checkpoint_to_split(legacy_checkpoint)
        meta = json.loads(result["meta"].read_text())
        assert meta["format_version"] == "2.0"
        assert meta["epoch"] == 7
        assert meta["loss"] == 0.42
        assert meta["best_loss"] == 0.18
        assert meta["model_config"]["vocab_size"] == 100

    def test_extra_state_carries_optimizer_and_extra_state(self, legacy_checkpoint: Path):
        result = convert_legacy_checkpoint_to_split(legacy_checkpoint)
        blob = torch.load(result["extra_state"], map_location="cpu", weights_only=False)
        assert blob["optimizer_state"]["step"] == 100
        assert blob["extra_state"]["stream_data"]["0"]["line_index"] == 13

    def test_model_state_round_trips_through_safetensors(self, legacy_checkpoint: Path):
        result = convert_legacy_checkpoint_to_split(legacy_checkpoint)
        # The new layout is loadable via the public helper.
        payload = load_checkpoint_payload(result["weights"].with_suffix(""))
        assert payload is not None
        # Tensor values are byte-equal under the float32 default.
        assert torch.equal(
            payload["model_state"]["weight"],
            torch.arange(12, dtype=torch.float32).reshape(3, 4),
        )
        assert torch.equal(payload["model_state"]["bias"], torch.zeros(4))

    def test_in_place_deletes_legacy(self, legacy_checkpoint: Path):
        assert legacy_checkpoint.exists()
        convert_legacy_checkpoint_to_split(legacy_checkpoint, in_place=True)
        assert not legacy_checkpoint.exists()

    def test_default_keeps_legacy(self, legacy_checkpoint: Path):
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        assert legacy_checkpoint.exists()

    def test_accepts_stem_path(self, legacy_checkpoint: Path):
        stem = legacy_checkpoint.with_suffix("")
        result = convert_legacy_checkpoint_to_split(stem)
        assert all(p.exists() for p in result.values())

    def test_missing_legacy_raises(self, tmp_path: Path):
        with pytest.raises(CheckpointMigrationError, match="not found"):
            convert_legacy_checkpoint_to_split(tmp_path / "nope.pt")

    def test_refuses_when_split_already_exists(self, legacy_checkpoint: Path, tmp_path: Path):
        # Pre-create a sidecar at the same stem.
        stem = legacy_checkpoint.with_suffix("")
        safetensors = stem.with_suffix(SAFETENSORS_SUFFIX)
        safetensors.write_bytes(b"existing")
        with pytest.raises(CheckpointMigrationError, match="already exists"):
            convert_legacy_checkpoint_to_split(legacy_checkpoint)
        # The pre-existing file must NOT be touched.
        assert safetensors.read_bytes() == b"existing"

    def test_overwrite_replaces_existing_sidecars(self, legacy_checkpoint: Path, tmp_path: Path):
        stem = legacy_checkpoint.with_suffix("")
        safetensors = stem.with_suffix(SAFETENSORS_SUFFIX)
        safetensors.write_bytes(b"stale")
        result = convert_legacy_checkpoint_to_split(legacy_checkpoint, overwrite=True)
        # The stale contents are replaced with the new ones.
        assert safetensors.read_bytes() != b"stale"
        assert result["weights"] == safetensors

    def test_atomic_writes_via_temp_files(self, legacy_checkpoint: Path, tmp_path: Path):
        # After a successful conversion, no .tmp files should remain.
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        stem = legacy_checkpoint.with_suffix("")
        for suffix in (SAFETENSORS_SUFFIX, META_SUFFIX, EXTRA_STATE_SUFFIX):
            target = Path(str(stem) + suffix)
            tmp = target.with_suffix(target.suffix + ".tmp")
            assert target.exists()
            assert not tmp.exists(), f"stale .tmp file remains: {tmp}"

    def test_corrupt_legacy_raises_migration_error(self, tmp_path: Path):
        """A ``.pt`` that cannot be unpickled (garbage bytes / truncated zip
        archive) must map to ``CheckpointMigrationError``, not leak a raw
        ``pickle.UnpicklingError``/``RuntimeError`` out of the helper."""
        corrupt = tmp_path / "corrupt.pt"
        corrupt.write_bytes(b"\x80\x04\x95not-a-real-pickle!!!")
        with pytest.raises(CheckpointMigrationError, match="could not be loaded"):
            convert_legacy_checkpoint_to_split(corrupt)

    def test_bare_model_blob_raises_migration_error(self, tmp_path: Path):
        """A ``torch.save(model)`` module blob must surface as
        ``CheckpointMigrationError``, never a raw ``UnpicklingError``.

        Which message depends on the process state: before
        :func:`register_framework_safe_globals` runs, ``weights_only=True``
        rejects the module class with "could not be loaded"; after it, the
        blob unpickles and the dict-validation reports "missing 'model_state'"
        (rounded up to the checkpoint-format error). Both are the documented
        clean failure — only the raw-traceback escape is forbidden.
        """
        model_blob = tmp_path / "module.pt"
        torch.save(torch.nn.Linear(4, 4), model_blob)
        with pytest.raises(CheckpointMigrationError, match=r"could not be loaded|training checkpoint"):
            convert_legacy_checkpoint_to_split(model_blob)

    def test_missing_safetensors_raises_migration_error(self, legacy_checkpoint: Path, monkeypatch):
        """Without the optional ``safetensors`` package the conversion must
        raise ``CheckpointMigrationError`` (the one-line exit-1 contract), not
        a raw ``ImportError`` from deep inside the save helper."""
        import llm.checkpoint.format as checkpoint_mod

        monkeypatch.setattr(checkpoint_mod, "_safetensors_available", lambda: False)
        with pytest.raises(CheckpointMigrationError, match="safetensors"):
            convert_legacy_checkpoint_to_split(legacy_checkpoint)


# ---------------------------------------------------------------------------
# CLI surface (Typer CliRunner)
# ---------------------------------------------------------------------------


class TestMigrateCkptCli:
    """The ``llm migrate-ckpt`` CLI surface."""

    def test_help_exits_zero(self, cli_runner: CliRunner):
        result = cli_runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        out = strip_ansi(result.stdout)
        assert "Convert" in out
        assert "--in-place" in out

    def test_dry_run_writes_nothing(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--dry-run"])
        assert result.exit_code == 0
        assert "[dry-run]" in strip_ansi(result.stdout)
        # The legacy file is preserved; nothing was written next to it.
        assert legacy_checkpoint.exists()
        stem = legacy_checkpoint.with_suffix("")
        assert not stem.with_suffix(SAFETENSORS_SUFFIX).exists()
        assert not Path(str(stem) + META_SUFFIX).exists()
        assert not Path(str(stem) + EXTRA_STATE_SUFFIX).exists()

    def test_happy_path_writes_sidecars(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        result = cli_runner.invoke(app, [str(legacy_checkpoint)])
        assert result.exit_code == 0, result.stderr
        assert "✓ Converted" in strip_ansi(result.stdout)
        stem = legacy_checkpoint.with_suffix("")
        assert stem.with_suffix(SAFETENSORS_SUFFIX).exists()
        assert Path(str(stem) + META_SUFFIX).exists()
        assert Path(str(stem) + EXTRA_STATE_SUFFIX).exists()
        # Legacy is kept by default.
        assert legacy_checkpoint.exists()

    def test_in_place_flag_deletes_legacy(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--in-place"])
        assert result.exit_code == 0, result.stderr
        assert "delete legacy" in strip_ansi(result.stdout)
        assert not legacy_checkpoint.exists()

    def test_verify_passes_for_clean_legacy(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--verify"])
        assert result.exit_code == 0, result.stderr
        assert "verification passed" in strip_ansi(result.stdout)

    def test_verify_passes_when_legacy_missing_epoch_and_best_loss(self, cli_runner: CliRunner, tmp_path: Path):
        """Regression (deep-dive agent finding): ``--verify`` compared the new
        trio against the legacy blob with a *raw* ``.get()``, but conversion
        writes the same fields with defaults (``epoch=0``, ``best_loss=inf``).
        A legacy checkpoint missing ``epoch``/``best_loss`` (hand-assembled or
        third-party, both valid per the converter's own defaults) therefore
        round-trips perfectly yet ``--verify`` reported a spurious mismatch and
        exited 2."""
        legacy = tmp_path / "minimal.pt"
        torch.save(
            {
                "model_state": {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
                "loss": 0.5,
                "model_config": {},
            },
            legacy,
        )

        # Conversion alone succeeds with the same defaults.
        convert_legacy_checkpoint_to_split(legacy)
        result = cli_runner.invoke(app, [str(legacy), "--verify"])
        assert result.exit_code == 0, f"expected exit 0, got {result.exit_code}: {result.stderr!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "verification passed" in combined

        # --in-place --verify must now delete the legacy instead of dying 2.
        legacy2 = tmp_path / "minimal2.pt"
        torch.save(
            {
                "model_state": {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
                "loss": 0.5,
            },
            legacy2,
        )
        result2 = cli_runner.invoke(app, [str(legacy2), "--in-place", "--verify"])
        assert result2.exit_code == 0, f"expected exit 0, got {result2.exit_code}: {result2.stderr!r}"
        assert not legacy2.exists(), "legacy must be deleted after a passing --in-place --verify"

    def test_in_place_with_verify_deletes_only_after_passing(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        """``--in-place --verify`` must run the round-trip check against the
        still-present legacy blob before deleting it (regression for):
        the old code unlinked legacy at convert time, so verification crashed
        with FileNotFoundError (exit 1) instead of comparing.
        """
        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--in-place", "--verify"])
        assert result.exit_code == 0, f"expected exit 0, got {result.exit_code}: {result.stdout!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "verification passed" in combined
        # Legacy deleted, but only because verification passed.
        assert not legacy_checkpoint.exists()

    def test_in_place_with_verify_preserves_legacy_on_mismatch(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        """On verify failure, the legacy blob must be preserved even with
        ``--in-place``, and the exit code must be 2 (not an uncaught crash)."""
        # First convert cleanly so the trio exists.
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        stem = legacy_checkpoint.with_suffix("")
        # Corrupt the new metadata so the round-trip check fails.
        meta_path = Path(str(stem) + META_SUFFIX)
        meta = json.loads(meta_path.read_text())
        meta["epoch"] = 999
        meta_path.write_text(json.dumps(meta))

        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--in-place", "--verify"])
        assert result.exit_code == 2, f"expected exit 2, got {result.exit_code}: {result.stdout!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "verification failed" in combined
        assert legacy_checkpoint.exists(), "legacy must be preserved on verify mismatch"

    def test_verify_exits_2_on_mismatch(self, cli_runner: CliRunner, legacy_checkpoint: Path, tmp_path: Path):
        # First convert cleanly.
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        stem = legacy_checkpoint.with_suffix("")
        # Now corrupt the new metadata — bump the epoch by hand.
        meta_path = Path(str(stem) + META_SUFFIX)
        meta = json.loads(meta_path.read_text())
        meta["epoch"] = 999
        meta_path.write_text(json.dumps(meta))

        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--verify"])
        assert result.exit_code == 2, f"expected exit 2, got {result.exit_code}: {result.stdout!r} / {result.stderr!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "verification failed" in combined

    def test_missing_legacy_exits_1(self, cli_runner: CliRunner, tmp_path: Path):
        result = cli_runner.invoke(app, [str(tmp_path / "nope.pt")])
        assert result.exit_code == 1
        assert "not found" in strip_ansi(result.stderr)

    def test_directory_named_pt_exits_1(self, cli_runner: CliRunner, tmp_path: Path):
        """Regression: a *directory* named ``foo.pt`` passed the
        ``exists()`` gate then died with an ``IsADirectoryError`` raw
        traceback deep in ``torch.load``. It must exit 1 with the clean
        one-line error, matching the ``is_file()`` guard in quantize."""
        directory = tmp_path / "dangling.pt"
        directory.mkdir()

        result = cli_runner.invoke(app, [str(directory)])
        assert result.exit_code == 1
        assert "not a regular file" in strip_ansi(result.stderr)

    def test_split_layout_already_present_exits_1(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        # Pre-create a sidecar so the convert refuses.
        stem = legacy_checkpoint.with_suffix("")
        stem.with_suffix(SAFETENSORS_SUFFIX).write_bytes(b"existing")

        result = cli_runner.invoke(app, [str(legacy_checkpoint)])
        assert result.exit_code == 1
        assert "already exists" in strip_ansi(result.stderr)

    def test_accepts_stem_path(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        stem = legacy_checkpoint.with_suffix("")
        result = cli_runner.invoke(app, [str(stem)])
        assert result.exit_code == 0, result.stderr
        assert stem.with_suffix(SAFETENSORS_SUFFIX).exists()

    def test_non_training_blob_exits_1_cleanly(self, cli_runner: CliRunner, tmp_path: Path):
        """Regression: a ``.pt`` blob that is NOT a v0.0.5
        training dict (e.g. a bare ``torch.save`` of a model object from
        ``llm quantize``) raises ``TypeError``/``KeyError`` deep inside
        ``convert_legacy_checkpoint_to_split``. The CLI must surface it as
        the documented clean one-line error (exit 1), not let the raw
        exception escape and print a traceback."""
        bad_blob = tmp_path / "quantized.pt"
        torch.save({"not_a_training_checkpoint": 1}, bad_blob)

        result = cli_runner.invoke(app, [str(bad_blob)])
        assert result.exit_code == 1, f"expected exit 1, got {result.exit_code}"
        # A clean typer.Exit(1) — NOT the raw KeyError/TypeError escaping.
        assert isinstance(result.exception, SystemExit), f"raw exception escaped the CLI: {result.exception!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "training checkpoint" in combined.lower() or "conversion failed" in combined.lower()

    def test_non_training_blob_helper_raises_migration_error(self, tmp_path: Path):
        """The helper maps a non-training blob to ``CheckpointMigrationError``
        so CLI-level code can rely on a single, documented exception type."""
        bad_blob = tmp_path / "quantized.pt"
        torch.save({"not_a_training_checkpoint": 1}, bad_blob)

        with pytest.raises(CheckpointMigrationError, match="training checkpoint"):
            convert_legacy_checkpoint_to_split(bad_blob)

    def test_corrupt_legacy_exits_1_cleanly(self, cli_runner: CliRunner, tmp_path: Path):
        """A ``.pt`` that ``torch.load(weights_only=True)`` cannot read (garbage
        bytes / truncated archive) must exit 1 with a one-line message — not a
        raw ``pickle.UnpicklingError``/``RuntimeError`` traceback."""
        corrupt = tmp_path / "corrupt.pt"
        corrupt.write_bytes(b"\x80\x04\x95not-a-real-pickle!!!")

        result = cli_runner.invoke(app, [str(corrupt)])
        assert result.exit_code == 1, f"expected exit 1, got {result.exit_code}: {result.stdout!r}"
        assert isinstance(result.exception, SystemExit), f"raw exception escaped the CLI: {result.exception!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "could not be loaded" in combined

    def test_verify_corrupt_legacy_exits_2_cleanly(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        """``--verify`` against an existing trio whose legacy blob is now
        corrupt must exit 2 with a clean message (re-run of the post-conversion
        check) instead of a raw traceback."""
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        legacy_checkpoint.write_bytes(b"\x80\x04\x95not-a-real-pickle!!!")

        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--verify"])
        assert result.exit_code == 2, f"expected exit 2, got {result.exit_code}: {result.stdout!r}"
        assert isinstance(result.exception, SystemExit), f"raw exception escaped the CLI: {result.exception!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "verification failed" in combined
        assert "could not be loaded" in combined

    def test_verify_corrupt_meta_exits_2_cleanly(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        """A truncated/unparseable ``.meta.json`` sidecar must exit 2 with a
        clean message, not raise ``json.JSONDecodeError``."""
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        stem = legacy_checkpoint.with_suffix("")
        meta_path = Path(str(stem) + META_SUFFIX)
        meta_path.write_text("{ not valid json !!!")

        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--verify"])
        assert result.exit_code == 2, f"expected exit 2, got {result.exit_code}: {result.stdout!r}"
        assert isinstance(result.exception, SystemExit), f"raw exception escaped the CLI: {result.exception!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "verification failed" in combined

    def test_verify_missing_model_state_exits_2(self, cli_runner: CliRunner, legacy_checkpoint: Path):
        """Regression: ``--verify`` used ``.get("model_state", {})``
        so a legacy blob with NO model_state made the comparison loop a no-op
        and verification passed vacuously. It must fail loudly (exit 2)."""
        convert_legacy_checkpoint_to_split(legacy_checkpoint)
        # Replace the legacy blob with one that is a valid checkpoint dict but
        # is missing model_state entirely.
        torch.save({"epoch": 7, "loss": 0.42, "model_config": {}}, legacy_checkpoint)

        result = cli_runner.invoke(app, [str(legacy_checkpoint), "--verify"])
        assert result.exit_code == 2, f"vacuous pass? got {result.exit_code}: {result.stdout!r}"
        assert isinstance(result.exception, SystemExit), f"raw exception escaped the CLI: {result.exception!r}"
        combined = strip_ansi(result.stderr or "") + strip_ansi(result.stdout or "")
        assert "model_state" in combined.lower()

    # --- the clobber refusal must name a remedy a CLI user can act on ---------
    #
    # ``CheckpointMigrationError`` is raised from the FORMAT layer, which serves both
    # the programmatic API (``overwrite=True``) and ``llm migrate-ckpt`` (the
    # ``--overwrite`` flag). The message used to name only the Python parameter, so a
    # user who hit it from the CLI was told to pass something the CLI does not accept.
    # Measured against the real command: ``llm migrate-ckpt model.pt`` on an
    # already-converted checkpoint printed "pass overwrite=True" and exited 1.

    def test_the_clobber_refusal_names_the_cli_flag_too(self, legacy_checkpoint: Path, tmp_path: Path):
        """The error must mention BOTH the API parameter and the CLI flag."""
        convert_legacy_checkpoint_to_split(legacy_checkpoint)

        with pytest.raises(CheckpointMigrationError) as excinfo:
            convert_legacy_checkpoint_to_split(legacy_checkpoint)

        message = str(excinfo.value)
        assert "overwrite=True" in message, "the programmatic parameter must be named"
        assert "--overwrite" in message, (
            "a CLI user reading this message must be told the flag; naming only "
            f"'overwrite=True' sends them looking for an argument the CLI lacks. Got: {message}"
        )


# --- a stem containing a dot must survive migration ------------------------
#
# `_resolve_checkpoint_paths` derived the stem in two different ways: the
# sidecars used `p.name[: -len(".pt")]` while the legacy path used
# `base.with_suffix(".pt")`, and `with_suffix` truncates at the LAST dot. For
# `run.2026-12-05.pt` the trio was written as `run.2026-12-05.*` but the legacy
# path resolved to `run.pt`, so the migration reported success and then no
# spelling loaded — and `--in-place` deleted the only copy. Date and version
# stamps in checkpoint names are ordinary, so this was reachable in normal use.


@pytest.mark.parametrize("name", ["run.2026-12-05.pt", "model.v2.pt", "ckpt.epoch.5.pt"])
def test_a_dotted_stem_resolves_all_four_paths_to_one_stem(tmp_path, name):
    from llm.checkpoint.format import _resolve_checkpoint_paths

    resolved = _resolve_checkpoint_paths(tmp_path / name)

    stems = {
        path.name.rsplit(".", 1)[0] if not path.name.endswith(".meta.json") else path.name[: -len(".meta.json")]
        for path in resolved
    }
    expected_stem = name[: -len(".pt")]
    assert all(path.name.startswith(expected_stem) for path in resolved), (
        f"{name} resolved to inconsistent paths: {[p.name for p in resolved]}"
    )
    assert stems == {expected_stem} or all(name[: -len(".pt")] in p.name for p in resolved)


@pytest.mark.parametrize("name", ["run.2026-12-05.pt", "model.v2.pt"])
def test_a_dotted_stem_migrates_to_a_loadable_layout(tmp_path, name):
    """The trio must load under every spelling the user might use."""
    import torch

    from llm.checkpoint.format import convert_legacy_checkpoint_to_split, load_checkpoint_payload

    legacy = tmp_path / name
    torch.save(
        {
            "model_state": {"w": torch.zeros(2, 2)},
            "epoch": 3,
            "loss": 0.5,
            "best_loss": 0.4,
            "model_config": {"hidden_size": 16},
        },
        legacy,
    )

    convert_legacy_checkpoint_to_split(legacy)

    stem = tmp_path / name[: -len(".pt")]
    for spelling in (
        legacy,
        stem,
        stem.with_name(stem.name + ".safetensors"),
        stem.with_name(stem.name + ".meta.json"),
    ):
        payload = load_checkpoint_payload(spelling)
        assert payload is not None, f"the migrated trio is unreachable as {spelling.name}"
        assert payload["epoch"] == 3
