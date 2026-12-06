"""Tests for the ``llm prune`` CLI (weight-pruning).

Mirrors ``tests/cli/test_quantize_cli.py`` (CliRunner) plus one real
round-trip: build a tiny ``DecoderModel`` blob, prune it via the CLI, and
load the output back through the same allowlisted `weights_only` path the
serving stack uses, verifying a real sparsity reduction and valid forward.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

from llm.cli.prune import app
from tests.support.ansi import strip_ansi


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _tiny_decoder(path: Path) -> Path:
    from llm.runtime import ModelFactory
    from llm.training.core.config import ModelConfig

    model = ModelFactory.from_config(
        ModelConfig(vocab_size=32, hidden_size=16, num_layers=2, num_heads=2, max_seq_len=24)
    )
    torch.save(model, path)
    return path


def _linear_count(model) -> int:
    return sum(1 for m in model.modules() if isinstance(m, nn.Linear))


def test_cli_help(runner: CliRunner):
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    out = strip_ansi(result.output)
    assert "--ratio" in out
    assert "--method" in out
    assert "--output" in out


def test_cli_missing_required_args_exits_nonzero(runner: CliRunner):
    result = runner.invoke(app)
    assert result.exit_code != 0


def test_cli_invalid_ratio_errors(runner: CliRunner, tmp_path: Path):
    model = _tiny_decoder(tmp_path / "m.pt")
    result = runner.invoke(app, ["--model", str(model), "--output", str(tmp_path / "o.pt"), "--ratio", "1.0"])
    assert result.exit_code != 0
    assert "ratio" in strip_ansi(result.output + (result.stderr or "")).lower()


def test_cli_invalid_method_errors(runner: CliRunner, tmp_path: Path):
    model = _tiny_decoder(tmp_path / "m.pt")
    result = runner.invoke(app, ["--model", str(model), "--output", str(tmp_path / "o.pt"), "--method", "sensor"])
    assert result.exit_code != 0
    assert "method" in strip_ansi(result.output + (result.stderr or "")).lower()


def test_cli_refuses_clobber(runner: CliRunner, tmp_path: Path):
    model = _tiny_decoder(tmp_path / "m.pt")
    result = runner.invoke(app, ["--model", str(model), "--output", str(model), "--ratio", "0.5"])
    assert result.exit_code != 0
    assert "must not be the same file" in strip_ansi(result.output + (result.stderr or ""))


def test_cli_warns_when_seed_ignored_for_magnitude(runner: CliRunner, tmp_path: Path):
    """a --seed passed with --method magnitude does nothing; the
    CLI must surface that instead of silently pretending the run is
    reproducible."""
    model = _tiny_decoder(tmp_path / "m.pt")
    out = tmp_path / "pruned.pt"
    result = runner.invoke(app, ["--model", str(model), "--output", str(out), "--method", "magnitude", "--seed", "5"])
    assert result.exit_code == 0, result.output
    assert "ignored with --method magnitude" in strip_ansi(result.stderr or "")


def test_cli_no_seed_warning_for_random_or_without_seed(runner: CliRunner, tmp_path: Path):
    model = _tiny_decoder(tmp_path / "m.pt")
    # random consumes the seed -> no warning
    out_random = tmp_path / "r.pt"
    result = runner.invoke(
        app, ["--model", str(model), "--output", str(out_random), "--method", "random", "--seed", "7"]
    )
    assert result.exit_code == 0, result.output
    assert "ignored with --method magnitude" not in strip_ansi(result.stderr or "")
    # magnitude without a seed -> no warning either
    out_plain = tmp_path / "p.pt"
    result = runner.invoke(app, ["--model", str(model), "--output", str(out_plain)])
    assert result.exit_code == 0, result.output
    assert "ignored with --method magnitude" not in strip_ansi(result.stderr or "")


def test_cli_end_to_end_prunes_and_round_trips(runner: CliRunner, tmp_path: Path):
    model_path = _tiny_decoder(tmp_path / "m.pt")
    out_path = tmp_path / "pruned.pt"

    result = runner.invoke(app, ["--model", str(model_path), "--output", str(out_path), "--ratio", "0.6"])
    assert result.exit_code == 0, result.output
    assert "Achieved sparsity" in strip_ansi(result.output)
    assert out_path.exists()

    # The pruned blob loads through the same allowlisted weights_only path
    # serving uses (llm.quantization.PrunedLinear is allowlisted).
    from llm.quantization.prune import PrunedLinear
    from llm.serving.loader import load_training_checkpoint
    from llm.utils.serialization import register_framework_safe_globals

    register_framework_safe_globals()
    pruned = torch.load(out_path, map_location="cpu", weights_only=True)
    plinear = [m for m in pruned.modules() if isinstance(m, PrunedLinear)]
    assert len(plinear) > 0, "no PrunedLinear layers in the CLI output"
    assert _linear_count(pruned) == 0
    assert all(0.55 <= m.sparsity() <= 0.65 for m in plinear), "sparsity far from requested ratio"
    with torch.no_grad():
        out = pruned(torch.randint(0, 32, (2, 8)))
    assert torch.isfinite(out).all()

    # The pruned blob is served through the real loader (bare nn.Module blob
    # detection) and its forward is valid.
    checkpoint = load_training_checkpoint(out_path)
    assert isinstance(checkpoint.model_obj, torch.nn.Module)
    with torch.no_grad():
        served = checkpoint.model_obj(torch.randint(0, 32, (2, 8)))
    assert torch.isfinite(served).all()


def test_prune_cli_module_entry_help_prints_usage():
    """``python -m llm.cli.prune --help`` must route through the Typer app.

    The module had no ``__main__`` guard, so ``python -m`` silently no-op'd
    (exit 0, empty output) while ``llm prune`` worked — an unreachable module
    entry was a silent dead path.
    """
    import subprocess
    import sys

    from tests.support.ansi import help_render_diag, strip_ansi

    proc = subprocess.run(
        [sys.executable, "-m", "llm.cli.prune", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = proc.stdout + proc.stderr
    # Assert against ANSI-stripped help; see ansi.py for why (CI tty colors the
    # option token into separate runs, breaking the literal raw substring).
    clean = strip_ansi(out)
    assert proc.returncode == 0, out
    assert "--model" in clean, help_render_diag(out)
    assert "--output" in clean, help_render_diag(out)


def test_cli_refuses_clobber_through_a_symlink(runner: CliRunner, tmp_path: Path):
    """The clobber guard must compare RESOLVED paths.

    `test_cli_refuses_clobber` only passes the identical string twice. A user can
    reach the same file by another name — a symlink, a relative spelling — and a
    naive `==` comparison on the raw arguments would let the write through and
    destroy the source checkpoint after an expensive prune.
    """
    model = _tiny_decoder(tmp_path / "m.pt")
    alias = tmp_path / "alias.pt"
    alias.symlink_to(model)

    result = runner.invoke(app, ["--model", str(model), "--output", str(alias), "--ratio", "0.5"])

    assert result.exit_code != 0
    assert "must not be the same file" in strip_ansi(result.output + (result.stderr or ""))
    assert model.exists(), "the source checkpoint was destroyed through a symlinked --output"


def test_cli_refuses_clobber_through_a_relative_spelling(runner: CliRunner, tmp_path: Path):
    """Same file, different spelling: `m.pt` vs `./m.pt`."""
    import os

    model = _tiny_decoder(tmp_path / "m.pt")

    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        result = runner.invoke(app, ["--model", str(model), "--output", "./m.pt", "--ratio", "0.5"])
    finally:
        os.chdir(cwd)

    assert result.exit_code != 0
    assert "must not be the same file" in strip_ansi(result.output + (result.stderr or ""))
    assert model.exists()


def test_prune_on_a_model_without_linear_layers_names_the_reason(runner: CliRunner, tmp_path: Path):
    """Nothing to prune must say so, and must not leave an output file.

    ``prune_model`` raises when no ``nn.Linear`` is found; the CLI turns that
    into exit 2 and an ``Error: pruning failed: …`` line on STDERR. The success
    path was covered by the round-trip test above, but none of the three failure
    branches was — so the message could drift to a bare traceback while the exit
    code stayed the same.
    """
    conv_only = tmp_path / "conv.pt"
    torch.save(nn.Sequential(nn.Conv2d(1, 1, 1)), conv_only)

    result = runner.invoke(app, ["--model", str(conv_only), "--output", str(tmp_path / "out.pt"), "--ratio", "0.5"])

    assert result.exit_code == 2, result.output
    combined = strip_ansi(result.output)
    assert "pruning failed" in combined, combined
    assert "no nn.Linear" in combined, f"the reason is missing from the message: {combined!r}"
    assert not (tmp_path / "out.pt").exists(), "a failed prune must not write an output file"


def test_prune_refuses_a_directory_as_the_model(runner: CliRunner, tmp_path: Path):
    """``--model`` pointing at a directory is a usage error, caught before loading."""
    result = runner.invoke(app, ["--model", str(tmp_path), "--output", str(tmp_path / "out.pt"), "--ratio", "0.5"])

    assert result.exit_code == 1, result.output
    assert "directory" in strip_ansi(result.output).lower()


def test_prune_refuses_a_missing_model(runner: CliRunner, tmp_path: Path):
    """A model path that does not exist is refused up front, not at load time."""
    result = runner.invoke(
        app,
        ["--model", str(tmp_path / "nope.pt"), "--output", str(tmp_path / "out.pt"), "--ratio", "0.5"],
    )

    assert result.exit_code == 1, result.output
    assert "does not exist" in strip_ansi(result.output)
