"""The determinism diff must report a difference, not just avoid crashing.

`just determinism` runs the CPU gate twice and compares the JUnit reports. The
comparison has to be on per-test OUTCOMES: two runs can both report "5099
passed" while one test flipped pass→skip and another skip→pass, leaving the
count unchanged. An empty report would also make every comparison trivially
clean, so that is refused too.
"""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "diff_junit.py"

pytestmark = pytest.mark.quick


def _report(path: Path, cases: list[tuple[str, str, str]]) -> Path:
    """Write a JUnit report from ``(classname, name, outcome)`` triples."""
    classes: dict[str, list[tuple[str, str]]] = {}
    for classname, name, outcome in cases:
        classes.setdefault(classname, []).append((name, outcome))

    root = ET.Element("testsuites")
    for classname, members in classes.items():
        suite = ET.SubElement(root, "testsuite", name=classname, tests=str(len(members)))
        for name, outcome in members:
            case = ET.SubElement(suite, "testcase", classname=classname, name=name)
            if outcome == "failed":
                ET.SubElement(case, "failure", message="boom")
            elif outcome == "skipped":
                ET.SubElement(case, "skipped", message="nope")
            elif outcome == "xfailed":
                ET.SubElement(case, "xfailure")
    tree = ET.ElementTree(root)
    tree.write(path)
    return path


def _run(first: Path, second: Path) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - fixed argv, paths built by this test
        [sys.executable, str(SCRIPT), str(first), str(second)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_identical_reports_pass(tmp_path):
    cases = [("mod.A", "test_one", "passed"), ("mod.A", "test_two", "skipped")]
    first = _report(tmp_path / "a.xml", cases)
    second = _report(tmp_path / "b.xml", cases)

    result = _run(first, second)

    assert result.returncode == 0, result.stderr
    assert "identical outcomes" in result.stdout


def test_an_outcome_flip_is_reported(tmp_path):
    first = _report(tmp_path / "a.xml", [("mod.A", "t", "passed")])
    second = _report(tmp_path / "b.xml", [("mod.A", "t", "failed")])

    result = _run(first, second)

    assert result.returncode == 1
    assert "OUTCOME CHANGED" in result.stderr


def test_a_pass_to_skip_flip_is_reported_even_though_the_counts_differ(tmp_path):
    """The case a pass-COUNT comparison would miss."""
    first = _report(tmp_path / "a.xml", [("mod.A", "t1", "passed"), ("mod.A", "t2", "skipped")])
    second = _report(tmp_path / "b.xml", [("mod.A", "t1", "skipped"), ("mod.A", "t2", "passed")])

    result = _run(first, second)

    assert result.returncode == 1
    # Same totals, different outcomes.
    assert result.stderr.count("OUTCOME CHANGED") == 2


def test_a_missing_case_is_reported(tmp_path):
    first = _report(tmp_path / "a.xml", [("mod.A", "t1", "passed"), ("mod.A", "t2", "passed")])
    second = _report(tmp_path / "b.xml", [("mod.A", "t1", "passed")])

    result = _run(first, second)

    assert result.returncode == 1
    assert "ONLY IN RUN1" in result.stderr


def test_an_added_case_is_reported(tmp_path):
    first = _report(tmp_path / "a.xml", [("mod.A", "t1", "passed")])
    second = _report(tmp_path / "b.xml", [("mod.A", "t1", "passed"), ("mod.A", "t2", "passed")])

    result = _run(first, second)

    assert result.returncode == 1
    assert "ONLY IN RUN2" in result.stderr


def test_an_empty_report_is_refused(tmp_path):
    empty = _report(tmp_path / "empty.xml", [])
    full = _report(tmp_path / "full.xml", [("mod.A", "t", "passed")])

    result = _run(empty, full)

    assert result.returncode == 2, "an empty report must not produce a clean comparison"
    assert "no test cases" in result.stderr


def test_missing_arguments_are_refused():
    result = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 2
    assert "usage" in result.stderr


# --- a script's --help must exit 0 -----------------------------------------
#
# `main` parsed argv by hand and treated anything that was not exactly two
# reports as "bad arguments" (exit 2) — including `--help`. Anything that probes
# a script with `--help` before using it (shell completion, docs generation, a
# Makefile guard) read that probe as a failure. Measured: rc=2 before the fix.


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_exits_zero(flag: str) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "diff_junit.py"
    proc = subprocess.run(  # noqa: S603 — the repo's own script, path from __file__
        [sys.executable, str(script), flag],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert proc.returncode == 0, f"{flag} exited {proc.returncode}, stderr={proc.stderr!r}"
    assert "usage:" in (proc.stdout + proc.stderr).lower()


def test_no_arguments_is_still_an_error() -> None:
    """The help fix must not turn a genuinely wrong invocation into success."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "diff_junit.py"
    proc = subprocess.run(  # noqa: S603 — the repo's own script, path from __file__
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60
    )

    assert proc.returncode == 2
    assert "usage:" in proc.stderr.lower()
