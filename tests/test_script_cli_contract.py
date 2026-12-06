"""Every runnable script must exit 0 on `--help`.

`scripts/diff_junit.py` parsed argv by hand and returned its "bad arguments"
status for `--help`, so anything that probes a script before using it (shell
completion, docs generation, a Makefile guard) read the probe as a failure. It
was the only script doing that, but nothing said so — this makes the contract
explicit and covers scripts added later.

Skipped when `--help` cannot complete quickly: a script that starts work before
parsing flags is a different problem, and failing here would conflate them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((REPO_ROOT / "scripts").glob("*.py"))

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_help_exits_zero(script: Path) -> None:
    proc = subprocess.run(  # noqa: S603 — path from a glob of the repo's own scripts
        [sys.executable, str(script), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 0, (
        f"scripts/{script.name} --help exited {proc.returncode}; a help probe must succeed.\n"
        f"--- stderr ---\n{proc.stderr[-1200:]}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    assert "usage" in combined or "options" in combined, (
        f"scripts/{script.name} --help printed nothing recognisable as help:\n{combined[:800]}"
    )


def test_the_scan_found_the_scripts() -> None:
    """Guard against the glob silently matching nothing."""
    assert len(SCRIPTS) >= 5, f"only found {len(SCRIPTS)} scripts; the glob is wrong"
