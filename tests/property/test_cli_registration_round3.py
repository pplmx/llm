"""Property test for the ``migrate-ckpt`` command registration.

Bug (commit ``0e0a5160``): ``migrate-ckpt`` was registered as a typer
SUB-APPLICATION while the command takes a positional path argument. A group
callback cannot carry a positional (it collides with subcommand dispatch), so
``llm migrate-ckpt <path>`` was unreachable; the fix registers it as a plain root
command that delegates to the module's ``main``.

The property: the top-level CLI answers ``--help`` for every documented root
command, and ``migrate-ckpt`` advertises its positional ``PATH`` argument.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from llm.cli.main import app

_ROOT_COMMANDS = st.sampled_from(["train", "serve", "quantize", "prune", "decompose", "migrate-ckpt"])


@settings(max_examples=20, deadline=None)
@given(command=_ROOT_COMMANDS)
def test_every_documented_root_command_answers_help(command: str) -> None:
    result = CliRunner().invoke(app, [command, "--help"])
    assert result.exit_code == 0, f"`llm {command} --help` exited {result.exit_code}: {result.output[:200]}"


def test_migrate_ckpt_takes_a_positional_path_argument(monkeypatch) -> None:
    """A sub-application could not carry this positional; the root command can.

    Typer forces a terminal whenever ``GITHUB_ACTIONS`` is set, and rich then
    falls back to a narrow width and truncates ``--in-place``. Pin the width
    and disable the forced terminal so the assertion checks the text rather
    than the CI console geometry (same fix as the compression help tests).
    """
    import typer.rich_utils as rich_utils

    monkeypatch.setattr(rich_utils, "FORCE_TERMINAL", False)
    monkeypatch.setattr(rich_utils, "MAX_WIDTH", 200)
    result = CliRunner().invoke(app, ["migrate-ckpt", "--help"], terminal_width=200)
    assert result.exit_code == 0
    assert "path" in result.output.lower(), f"migrate-ckpt lost its positional path argument:\n{result.output}"
    assert "--in-place" in result.output


def test_an_unknown_command_still_fails() -> None:
    """Positive control: the registration check is not vacuous."""
    result = CliRunner().invoke(app, ["migrate-ckpt-legacy", "--help"])
    assert result.exit_code != 0
