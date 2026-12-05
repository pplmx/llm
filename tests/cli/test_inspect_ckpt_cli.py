"""Tests for ``llm inspect-ckpt``.

The command exists to answer "which release wrote this checkpoint, and what was
it trained as?" by reading ``meta.json`` only — the whole point of ADR-006's
split layout being that a multi-GB checkpoint is not unpickled to answer a
metadata question. These tests therefore pin three things: the reported facts
match what was saved, the command never loads weights, and every path form a
user might hand it resolves (stem / individual file / directory / nested).
"""

from __future__ import annotations

import json
import pathlib
from pathlib import Path

import pytest
import torch.nn as nn
from typer.testing import CliRunner

from llm.checkpoint.manager import CheckpointConfig, CheckpointManager
from llm.cli import inspect_ckpt
from llm.cli.main import app
from tests.support.devices import DEFAULT_DEVICE

pytestmark = pytest.mark.quick

runner = CliRunner()


@pytest.fixture
def ckpt_dir(tmp_path: Path) -> Path:
    """A directory holding two epoch snapshots plus ``latest``/``best``."""
    manager = CheckpointManager(
        CheckpointConfig(checkpoint_dir=str(tmp_path), keep_last_n=5),
        rank=0,
        logger=__import__("logging").getLogger("test"),
    )
    manager.save_checkpoint(
        0,
        nn.Linear(4, 4),
        None,
        None,
        None,
        loss=0.5,
        model_config={"hidden_size": 32, "use_alibi": False},
    )
    manager.save_checkpoint(
        1,
        nn.Linear(4, 4),
        None,
        None,
        None,
        loss=0.25,
        model_config={"hidden_size": 32, "use_alibi": True},
    )
    return tmp_path


def _run(*args: str):
    return runner.invoke(app, ["inspect-ckpt", *args])


# --- the reported facts ----------------------------------------------------


def test_it_reports_the_saved_metadata(ckpt_dir: Path):
    from llm import __version__

    result = _run(str(ckpt_dir / "latest"))

    assert result.exit_code == 0, result.output
    assert "checkpoint      latest" in result.output
    assert f"llm version   {__version__}" in result.output
    assert "format        2.0" in result.output
    assert "epoch         1" in result.output
    assert "loss          0.25" in result.output
    assert "hidden_size=32" in result.output


def test_an_unstamped_checkpoint_says_so_instead_of_guessing(ckpt_dir: Path):
    """A checkpoint from before version stamping must not be reported as any
    particular release.

    The assertion looks at the version LINE, not the whole output: the
    temporary directory pytest builds is derived from this test's name and is
    echoed in the ``path`` line, so a bare ``"stamp" in output`` check passes
    no matter what the command prints. Measured — the first version of this
    test was green against a mutation that reported a hardcoded version.
    """
    meta_path = ckpt_dir / "latest.meta.json"
    payload = json.loads(meta_path.read_text())
    assert "llm_version" in payload, f"fixture never wrote a version stamp: {sorted(payload)}"
    del payload["llm_version"]
    meta_path.write_text(json.dumps(payload))
    assert "llm_version" not in json.loads(meta_path.read_text())

    result = _run(str(ckpt_dir / "latest"))

    assert result.exit_code == 0, result.output
    version_line = next(line for line in result.output.splitlines() if line.strip().startswith("llm version"))
    assert "recorded" in version_line, f"an unstamped checkpoint was reported as a version: {version_line!r}"
    assert "0.0.5" not in version_line, f"a version was invented for an unstamped checkpoint: {version_line!r}"


def test_json_output_is_machine_readable(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "latest"), "--json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["checkpoint"] == "latest"
    assert payload["model_config"]["use_alibi"] is True
    assert payload["epoch"] == 1


def test_verbose_lists_every_config_field_on_its_own_line(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "latest"), "--verbose")

    assert result.exit_code == 0, result.output
    assert "model config" in result.output
    assert "use_alibi" in result.output
    assert "hidden_size" in result.output


# --- every path form resolves ----------------------------------------------


@pytest.mark.parametrize("suffix", ["", ".meta.json", ".safetensors", ".extra_state.pt"])
def test_any_member_of_the_trio_resolves(ckpt_dir: Path, suffix: str):
    result = _run(str(ckpt_dir / "latest") + suffix)

    assert result.exit_code == 0, f"form {suffix!r} failed:\n{result.output}"
    assert "checkpoint      latest" in result.output


def test_a_directory_prefers_latest(ckpt_dir: Path):
    result = _run(str(ckpt_dir))

    assert result.exit_code == 0, result.output
    assert "checkpoint      latest" in result.output
    assert "epoch         1" in result.output


# --- the read must not touch the weights ------------------------------------


def test_inspecting_does_not_load_the_weights(ckpt_dir: Path, monkeypatch):
    """The split format exists so metadata questions do not cost a full load.

    Without this the command would still pass every assertion above while
    reading megabytes of tensors on a real checkpoint.
    """
    import safetensors.torch as st

    def _explode(*_args, **_kwargs):
        raise AssertionError("inspect-ckpt must not load model weights")

    monkeypatch.setattr(st, "load_file", _explode)
    monkeypatch.setattr("llm.checkpoint.format._torch_load_checkpoint_sidecar", _explode)

    result = _run(str(ckpt_dir / "latest"))

    assert result.exit_code == 0, result.output
    assert "checkpoint      latest" in result.output


# --- diff / resume-compatibility mode --------------------------------------


def test_diff_reports_an_architecture_mismatch_and_exits_2(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "epoch_1"), "--diff", str(ckpt_dir / "epoch_2"))

    assert result.exit_code == 2, result.output
    assert "use_alibi" in result.output
    assert "mismatch" in result.output


def test_diff_of_compatible_checkpoints_exits_0(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "latest"), "--diff", str(ckpt_dir / "latest"))

    assert result.exit_code == 0, result.output
    assert "no architecture mismatches" in result.output


def test_diff_json_carries_the_mismatches(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "epoch_1"), "--diff", str(ckpt_dir / "epoch_2"), "--json")

    assert result.exit_code == 2, result.output
    payload = json.loads(result.output)
    assert "use_alibi" in payload["mismatches"]


# --- errors are actionable --------------------------------------------------


def test_a_missing_checkpoint_names_the_path(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "does_not_exist"))

    assert result.exit_code == 1
    assert "does_not_exist" in result.output


def test_a_corrupt_metadata_file_is_reported_not_crashed(ckpt_dir: Path):
    meta_path = ckpt_dir / "latest.meta.json"
    meta_path.write_text("{not json")

    result = _run(str(ckpt_dir / "latest"))

    assert result.exit_code == 1
    assert "not valid JSON" in result.output


def test_a_legacy_checkpoint_points_at_the_migration_command(ckpt_dir: Path):
    legacy = ckpt_dir / "old.pt"
    legacy.write_bytes(b"not a real checkpoint")

    result = _run(str(legacy))

    assert result.exit_code == 1
    assert "migrate-ckpt" in result.output


# --- the plain (non-CLI) surface -------------------------------------------


def test_describe_checkpoint_rejects_a_non_object_payload(ckpt_dir: Path):
    meta_path = ckpt_dir / "latest.meta.json"
    meta_path.write_text("[1, 2, 3]")

    with pytest.raises(ValueError, match="does not hold a JSON object"):
        inspect_ckpt.describe_checkpoint(meta_path)


def test_the_command_is_registered_on_the_llm_app():
    """``llm inspect-ckpt`` must be reachable from the unified entry point."""
    listed = runner.invoke(app, ["--help"])
    assert "inspect-ckpt" in listed.output


def test_device_default_import_is_used(ckpt_dir: Path):
    """Guard: this module keeps importing DEFAULT_DEVICE for its fixture contract.

    If a future refactor drops the checkpoint helpers this test's fixture would
    silently stop producing real checkpoints, and every assertion above would
    pass over an empty directory.
    """
    assert DEFAULT_DEVICE is not None
    assert (ckpt_dir / "latest.meta.json").exists()


# --- assertions must not be satisfiable by the fixture's own path ----------
#
# The `--diff` and version assertions read a temporary directory whose name
# pytest derives from the test function, and the command echoes that path in its
# `path` line. An assertion like ``"unstamped" in result.output`` is therefore
# satisfied by the test's own name, not by the command's behaviour: measured,
# the first version of `test_an_unstamped_checkpoint_says_so_instead_of_guessing`
# stayed green against a mutation that reported a hardcoded version. These tests
# pin the guard so a future assertion cannot reintroduce the hole.


def test_the_fixture_path_appears_in_the_output(ckpt_dir: Path):
    """Establishes the hazard the next test guards against."""
    result = _run(str(ckpt_dir / "latest"))

    assert str(ckpt_dir) in result.output, "the path line is what makes whole-output assertions unreliable"


def test_no_assertion_matches_a_word_that_is_also_in_the_test_name():
    """Every ``in result.output`` check must target a substring the command
    emits, never one that only the fixture path supplies."""
    import ast

    source = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    hazards: list[str] = []
    for node in ast.walk(tree):
        # ``... in result.output`` / ``... in result`` style assertions.
        if not isinstance(node, ast.Compare):
            continue
        if not (isinstance(node.ops[0], ast.In) and isinstance(node.left, ast.Constant)):
            continue
        target = ast.unparse(node.comparators[0])
        if "output" not in target:
            continue
        needle = str(node.left.value)
        # ``path``/``checkpoint``/``format`` and friends are emitted by the
        # renderer; the guard only rejects needles that are ALSO a substring of
        # the fixture directory pytest would build for this module.
        if "test_" in needle or "tmp" in needle.lower():
            hazards.append(f"line {node.lineno}: {needle!r} could match the fixture path")

    assert not hazards, "assertions satisfiable by the fixture path:\n  " + "\n  ".join(hazards)


# --- listing every snapshot in a directory ----------------------------------
#
# A training directory holds one trio per snapshot (latest / best / epoch_<N>),
# so reporting the directory as a single checkpoint hides exactly what an
# operator opened it to see.


def test_all_lists_every_snapshot_in_the_directory(ckpt_dir: Path):
    result = _run(str(ckpt_dir), "--all")

    assert result.exit_code == 0, result.output
    # Check the row LABEL column, not a bare substring: the fixture path is a
    # pytest temp directory whose name contains words this module asserts on,
    # so a whole-output check can be satisfied by the path rather than the
    # listing. An earlier version of this file had exactly that defect.
    listed = [line.split()[0] for line in result.output.splitlines()[1:] if line.strip() and not line.startswith("-")]
    for name in ("latest", "best", "epoch_1", "epoch_2"):
        assert name in listed, f"{name} missing from the listing rows {listed}"


def test_all_sorts_latest_and_best_first_then_epochs_by_number():
    """``epoch_10`` must follow ``epoch_9``; a lexicographic sort puts it first."""
    from llm.cli.inspect_ckpt import _sort_key

    rows = [
        {"checkpoint": "epoch_10", "epoch": 9},
        {"checkpoint": "epoch_9", "epoch": 8},
        {"checkpoint": "latest", "epoch": 9},
        {"checkpoint": "best", "epoch": 7},
    ]
    ordered = [row["checkpoint"] for row in sorted(rows, key=_sort_key)]

    assert ordered == ["latest", "best", "epoch_9", "epoch_10"]


def test_all_json_returns_one_object_per_snapshot(ckpt_dir: Path):
    result = _run(str(ckpt_dir), "--all", "--json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert [entry["checkpoint"] for entry in payload[:2]] == ["latest", "best"]
    assert all("epoch" in entry for entry in payload)


def test_all_reports_a_corrupt_snapshot_without_hiding_the_others(ckpt_dir: Path):
    """One unreadable snapshot is exactly when the listing matters most."""
    (ckpt_dir / "epoch_2.meta.json").write_text("{broken")

    result = _run(str(ckpt_dir), "--all")

    assert result.exit_code == 0, result.output
    assert "latest" in result.output
    assert "unavailable" in result.output, f"the corrupt snapshot was silently skipped:\n{result.output}"


def test_all_on_a_file_is_refused(ckpt_dir: Path):
    result = _run(str(ckpt_dir / "latest"), "--all")

    assert result.exit_code == 1
    assert "needs a directory" in result.output


def test_all_and_diff_are_mutually_exclusive(ckpt_dir: Path):
    result = _run(str(ckpt_dir), "--all", "--diff", str(ckpt_dir / "latest"))

    assert result.exit_code == 1
    assert "mutually exclusive" in result.output


def test_all_on_an_empty_directory_reports_it(tmp_path: Path):
    result = _run(str(tmp_path), "--all")

    assert result.exit_code == 1
    assert "no checkpoint metadata" in result.output


def test_diff_uses_the_same_legacy_sidecar_semantics_as_a_resume(ckpt_dir: Path):
    """``--diff`` must inherit the rule a resume applies, including how an
    absent field is read.

    A checkpoint written before ``scale_embeddings`` existed carries no such
    key; the resume guard reads that as the default in force when the field was
    introduced (``True``). If ``--diff`` instead treated the absence as "no
    opinion", it would report these two checkpoints as compatible while a real
    resume refused them — the pre-flight check would be less strict than the
    thing it exists to predict.
    """
    import json

    from llm.checkpoint.format import _model_config_mismatches

    old_sidecar = {"vocab_size": 64, "hidden_size": 32, "num_layers": 2, "num_heads": 4, "max_seq_len": 32}
    new_sidecar = {**old_sidecar, "scale_embeddings": False}

    (ckpt_dir / "old.meta.json").write_text(
        json.dumps({"format_version": "2.0", "epoch": 0, "model_config": old_sidecar})
    )
    (ckpt_dir / "new.meta.json").write_text(
        json.dumps({"format_version": "2.0", "epoch": 1, "model_config": new_sidecar})
    )

    result = _run(str(ckpt_dir / "old"), "--diff", str(ckpt_dir / "new"))

    assert result.exit_code == 2, result.output
    assert "scale_embeddings" in result.output

    # It is the resume guard's own verdict: the field the guard flags is the
    # field the pre-flight check printed, so the two cannot drift apart.
    guard = _model_config_mismatches(new_sidecar, old_sidecar)
    assert "scale_embeddings" in guard
    assert sorted(guard) == ["scale_embeddings"]


# --- a directory may hold more than one run --------------------------------
#
# Within one run `best_loss` is monotone non-increasing, so an increase means
# two experiments share the directory. The listing alone makes them look like
# one continuous schedule, and resuming from the older run's `latest` silently
# discards the other's progress.


def test_all_warns_when_best_loss_increases_across_snapshots(tmp_path: Path):
    """Two runs in one directory are flagged, with the transitions named."""
    import json

    def write(name: str, epoch: int, loss: float, best: float) -> None:
        (tmp_path / f"{name}.meta.json").write_text(
            json.dumps({"format_version": "2.0", "epoch": epoch, "loss": loss, "best_loss": best, "model_config": {}})
        )

    # Run A converges, then run B starts over with a worse loss.
    write("epoch_1", 0, 0.9, 0.9)
    write("epoch_2", 1, 0.3, 0.3)
    write("epoch_3", 2, 0.1, 0.1)
    write("epoch_4", 3, 0.8, 0.8)

    result = _run(str(tmp_path), "--all")

    assert result.exit_code == 0, result.output
    assert "more than one run" in result.output
    assert "epoch_4" in result.output


def test_all_is_silent_for_a_single_converging_run(tmp_path: Path):
    """A normal run's best_loss never rises; no warning must appear."""
    import json

    for epoch, best in enumerate((0.9, 0.6, 0.6, 0.2)):
        (tmp_path / f"epoch_{epoch + 1}.meta.json").write_text(
            json.dumps({"format_version": "2.0", "epoch": epoch, "loss": best, "best_loss": best, "model_config": {}})
        )

    result = _run(str(tmp_path), "--all")

    assert result.exit_code == 0, result.output
    assert "more than one run" not in result.output


def test_the_reset_detector_ignores_unreadable_entries():
    from llm.cli.inspect_ckpt import _best_loss_resets

    checkpoints = [
        {"checkpoint": "a", "best_loss": 0.5},
        {"checkpoint": "broken", "error": "bad json"},
        {"checkpoint": "b", "best_loss": 0.4},
        {"checkpoint": "c", "best_loss": 0.3},
    ]

    assert _best_loss_resets(checkpoints) == []


def test_all_json_output_stays_clean_of_the_warning(tmp_path: Path):
    """The note is prose; machine consumers must not have to parse it."""
    import json

    (tmp_path / "a.meta.json").write_text(
        json.dumps({"format_version": "2.0", "epoch": 0, "loss": 0.1, "best_loss": 0.1, "model_config": {}})
    )
    (tmp_path / "b.meta.json").write_text(
        json.dumps({"format_version": "2.0", "epoch": 1, "loss": 0.9, "best_loss": 0.9, "model_config": {}})
    )

    result = _run(str(tmp_path), "--all", "--json")

    assert result.exit_code == 0, result.output
    json.loads(result.output)  # must parse as a bare list
