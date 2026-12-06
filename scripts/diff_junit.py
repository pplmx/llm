"""Compare two pytest JUnit reports case by case.

Exits 1 if the two runs disagree on any test's outcome or on the set of tests
run. A pass-count comparison is not enough: two runs can both report "5099
passed" while one test flipped from pass to skip and another from skip to pass.

Usage:
    python scripts/diff_junit.py run1.xml run2.xml
"""

from __future__ import annotations

import sys

# JUnit reports produced by this repo's own pytest run, read locally by hand or
# in `just determinism` -- not third-party input over a network.
import xml.etree.ElementTree as ET
from pathlib import Path


def outcomes(report: Path) -> dict[str, str]:
    """Map ``classname::name`` to its outcome in one JUnit report."""
    root = ET.parse(report).getroot()  # noqa: S314 - see the import note
    result: dict[str, str] = {}
    for case in root.iter("testcase"):
        key = f"{case.get('classname')}::{case.get('name')}"
        status = "passed"
        for child in case:
            if child.tag in ("failure", "error"):
                status = "failed"
            elif child.tag == "skipped":
                status = "skipped"
            elif child.tag == "xfailure":
                status = "xfailed"
        result[key] = status
    return result


_USAGE = """usage: diff_junit.py REPORT1 REPORT2

Compare two pytest JUnit XML reports per test case and report any difference.

Exit status:
  0  both runs produced the same outcome for every case
  1  at least one case differs, or a report is empty
  2  bad arguments
"""


def main(argv: list[str]) -> int:
    # `--help` must exit 0. Hand-rolled argv parsing previously returned the
    # "bad arguments" status for it, so anything that probes a script with
    # `--help` before using it (shell completion, docs generation, a Makefile
    # guard) read the probe as a failure.
    if len(argv) == 2 and argv[1] in ("-h", "--help"):
        print(_USAGE, end="")
        return 0
    if len(argv) != 3:
        print(_USAGE, file=sys.stderr, end="")
        return 2

    first, second = outcomes(Path(argv[1])), outcomes(Path(argv[2]))
    if not first or not second:
        # An empty report would make every comparison trivially clean.
        print("error: one of the reports contains no test cases", file=sys.stderr)
        return 2

    only_first = sorted(set(first) - set(second))
    only_second = sorted(set(second) - set(first))
    changed = sorted(key for key in set(first) & set(second) if first[key] != second[key])

    if not (only_first or only_second or changed):
        print(f"    {len(first)} cases, identical outcomes in both runs")
        return 0

    print(f"    run1: {len(first)} cases | run2: {len(second)} cases", file=sys.stderr)
    for key in changed[:20]:
        print(f"    OUTCOME CHANGED {key}: {first[key]} -> {second[key]}", file=sys.stderr)
    for key in only_first[:20]:
        print(f"    ONLY IN RUN1 {key}", file=sys.stderr)
    for key in only_second[:20]:
        print(f"    ONLY IN RUN2 {key}", file=sys.stderr)
    print(
        f"error: the two runs differ ({len(changed)} changed, {len(only_first)} missing, {len(only_second)} added)",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
