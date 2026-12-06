"""Documented test counts must not drift into absurdity.

`ROADMAP.md` and `docs/development/test-architecture.md` both describe the size
of the test suite. Both had drifted badly: the roadmap said "1900+" and the
architecture doc "3000+" while the tree actually collected 5308 — numbers from
different eras, neither close to reality.

Pinning the exact count would be worse than leaving it stale: every added test
would fail the build, and the number would be updated by whoever happened to run
the suite next, or not at all. What is checked instead is that the claim is a
*lower bound the tree satisfies* — a documented "N+ tests" may understate the
suite, never overstate it. Understating is honest; overstating tells a reader
the project is smaller than it is, and (more usefully) catches a count that was
written for a much earlier tree and never revisited.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.slow

#: Files whose "N+ tests" style claims must not exceed the real count.
_CANDIDATES = (
    "ROADMAP.md",
    "docs/development/test-architecture.md",
)

_CLAIM = re.compile(r"(\d{3,5})\+?\s*(?:个?测试|tests?|test cases)", re.IGNORECASE)


def _collected_count() -> int:
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "--co", "-o", "addopts="],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    match = re.search(r"(\d+) tests? collected", completed.stdout)
    if match is None:
        pytest.skip(f"could not read a collection count from pytest:\n{completed.stdout[-400:]}")
    return int(match.group(1))


def _claims() -> list[tuple[str, int, str]]:
    """Every ``N+ tests`` claim as ``(file, n, line)``.

    Version-history lines ("v0.0.7 … 测试增长至 1900+") are snapshots of what was
    true at that release and must keep their original value, so they are skipped.
    """
    found: list[tuple[str, int, str]] = []
    for relative in _CANDIDATES:
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.match(r"\s*-\s+\*\*v\d", line):
                continue
            found.extend((relative, int(match.group(1)), line.strip()[:100]) for match in _CLAIM.finditer(line))
    return found


def test_documented_test_counts_do_not_overstate_the_suite():
    claims = _claims()
    assert claims, "no 'N+ tests' claim was found; the scan is broken"

    actual = _collected_count()
    overstated = [
        f"{relative}: claims {count}+ but the tree collects {actual}: {text!r}"
        for relative, count, text in claims
        if count > actual
    ]

    assert not overstated, "documented test counts exceed reality:\n  " + "\n  ".join(overstated)


def test_the_claims_are_also_not_absurdly_understated():
    """A count from a much earlier tree is stale, not merely conservative.

    Understating is honest in principle, but a number more than 2x below reality
    means nobody has revisited it in a long time — which is exactly how both of
    these drifted. Keeping them within that band makes the figure worth reading.
    """
    claims = _claims()
    actual = _collected_count()

    stale = [
        f"{relative}: claims {count}+ against {actual} collected ({actual / count:.1f}x)"
        for relative, count, _ in claims
        if count * 2 < actual
    ]

    assert not stale, "documented test counts are far below reality:\n  " + "\n  ".join(stale)
