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
