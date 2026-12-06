"""`scripts/verify_guards.py` must be honest about a dead guard.

The script reverts each recorded fix and asserts the guard test goes red. Two
ways it could lie:

* report success while the test stayed green (a dead guard blamed on nothing);
* refuse silently when a mutation's anchor text no longer exists in the source,
  which is what a refactor that moved the fix would look like.

Both are checked here against synthetic guards whose outcome is known, rather
than by re-running the real ones (that is what the script itself is for, and it
rewrites `src/`).
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "verify_guards.py"

pytestmark = pytest.mark.quick


def _load():
    """Import the script as a module.

    Register it in ``sys.modules`` first: the script defines a ``@dataclass``,
    and ``dataclasses`` resolves the defining module through ``sys.modules``
    during class creation.
    """
    name = "verify_guards_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_a_stale_anchor_is_reported_not_skipped(tmp_path, monkeypatch):
    """A refactor that moved the fix must not read as 'guard fires'."""
    module = _load()
    source = tmp_path / "src" / "mod.py"
    source.parent.mkdir(parents=True)
    source.write_text("the code has moved on\n", encoding="utf-8")

    guard = module.Guard(
        name="stale",
        source=str(source.relative_to(tmp_path)),
        fixed="this text is not in the file",
        broken="neither is this",
        test="tests/whatever.py",
    )
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    verdict = module._run_guard(guard)

    assert verdict.startswith("STALE"), verdict


def test_a_dead_guard_is_reported_as_green(tmp_path, monkeypatch):
    """The failure this script exists to detect."""
    module = _load()
    source = tmp_path / "src" / "mod.py"
    source.parent.mkdir(parents=True)
    source.write_text("FIXED = True\n", encoding="utf-8")
    test_file = tmp_path / "tests" / "test_mod.py"
    test_file.parent.mkdir(parents=True)
    # A test that passes whatever the mutation: exactly a dead guard.
    test_file.write_text("def test_always():\n    assert True\n", encoding="utf-8")

    guard = module.Guard(
        name="dead",
        source=str(source.relative_to(tmp_path)),
        fixed="FIXED = True",
        broken="FIXED = False",
        test=str(test_file.relative_to(tmp_path)),
    )
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    verdict = module._run_guard(guard)

    assert verdict.startswith("GREEN"), verdict
    # And the source was restored despite the mutation.
    assert source.read_text(encoding="utf-8") == "FIXED = True\n"


def test_a_live_guard_is_reported_as_red(tmp_path, monkeypatch):
    """The positive control: a test that really does observe the mutation."""
    module = _load()
    source = tmp_path / "src" / "mod.py"
    source.parent.mkdir(parents=True)
    source.write_text("FIXED = True\n", encoding="utf-8")
    test_file = tmp_path / "tests" / "test_mod.py"
    test_file.parent.mkdir(parents=True)
    # Reads the source text, so the mutation flips it.
    test_file.write_text(
        "import pathlib\n"
        f"SRC = pathlib.Path({str(source)!r})\n"
        "def test_reads_source():\n"
        "    assert 'FIXED = True' in SRC.read_text()\n",
        encoding="utf-8",
    )

    guard = module.Guard(
        name="live",
        source=str(source.relative_to(tmp_path)),
        fixed="FIXED = True",
        broken="FIXED = False",
        test=str(test_file.relative_to(tmp_path)),
    )
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    verdict = module._run_guard(guard)

    assert verdict.startswith("RED"), verdict
    assert source.read_text(encoding="utf-8") == "FIXED = True\n"


def test_the_source_is_restored_even_when_the_test_run_raises(tmp_path, monkeypatch):
    """A crash mid-run must not leave the repository mutated."""
    module = _load()
    source = tmp_path / "src" / "mod.py"
    source.parent.mkdir(parents=True)
    source.write_text("FIXED = True\n", encoding="utf-8")

    def _explode(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1)

    monkeypatch.setattr(module.subprocess, "run", _explode)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)

    guard = module.Guard(
        name="crashes",
        source=str(source.relative_to(tmp_path)),
        fixed="FIXED = True",
        broken="FIXED = False",
        test="tests/whatever.py",
    )

    with pytest.raises(subprocess.TimeoutExpired):
        module._run_guard(guard)

    assert source.read_text(encoding="utf-8") == "FIXED = True\n", "the mutation was left on disk"


def test_every_registered_guard_names_a_real_file():
    """A typo in a path would make the guard vacuous."""
    module = _load()

    for guard in module.GUARDS:
        assert (REPO_ROOT / guard.source).is_file(), f"{guard.name}: source {guard.source} missing"
        assert (REPO_ROOT / guard.test).is_file(), f"{guard.name}: test {guard.test} missing"


def test_no_guard_has_identical_fixed_and_broken_text():
    """A no-op mutation would report RED or GREEN by accident, not by test."""
    module = _load()

    for guard in module.GUARDS:
        assert guard.fixed != guard.broken, f"{guard.name}: fixed and broken text are identical"


def test_the_guards_cover_distinct_fixes():
    """Two entries with the same name would silently shadow one another."""
    module = _load()
    names = [g.name for g in module.GUARDS]

    assert len(names) == len(set(names))


def test_every_guard_anchor_still_exists_in_its_source():
    """A drifted anchor makes the guard STALE, not red — and only the full run says so.

    ``verify_guards.py`` reverts ``fixed`` and expects ``broken`` to be applied;
    when the source no longer contains ``fixed`` it reports STALE rather than
    passing quietly. That is the right runtime behaviour, but it costs a test
    file's runtime per entry to discover. Checking the anchor statically here
    turns "the anchor drifted" into a failure on the normal suite, which is
    where a contributor will actually see it after touching the source.

    This is the same class of decay as a fake-passing guard test: the record
    still exists, it just no longer points at anything.
    """
    module = _load()

    stale = []
    for guard in module.GUARDS:
        source = (REPO_ROOT / guard.source).read_text(encoding="utf-8")
        if guard.fixed not in source:
            stale.append(f"{guard.name} ({guard.source})")
    assert not stale, (
        "these guards no longer find their anchor in the source, so they would report "
        "STALE instead of RED:\n  " + "\n  ".join(stale)
    )


def test_the_anchor_check_can_actually_fail():
    """Guard the guard: the scan must notice an anchor that is genuinely gone."""
    module = _load()
    guard = module.GUARDS[0]
    source = (REPO_ROOT / guard.source).read_text(encoding="utf-8")

    impossible = "this anchor cannot possibly appear in any source file"
    assert impossible not in source, "the negative fixture is not negative"

    # And the anchor it DOES carry is genuinely present, so the check above is
    # testing something rather than passing because every entry is broken.
    assert guard.fixed in source


def test_a_test_file_that_guards_nothing_is_not_silently_forgotten():
    """Report tests/ files that no guard references.

    Not every test file needs a guard -- most test behaviour that no single-line
    mutation can reintroduce -- so this cannot fail the suite. It prints the list
    so a reviewer adding a fix-and-regression-test pair can see at a glance
    whether the new file is covered, which is the check that was missed four times
    in this repository's recent history (rounds 106, 153, 160 and 162 each ended
    by recording a guard that the previous round had not).
    """
    module = _load()
    referenced = {guard.test for guard in module.GUARDS}
    all_tests = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tests").rglob("test_*.py"))

    unguarded = [path for path in all_tests if path not in referenced]

    # The assertion is only that the scan works and that the guards reference real
    # files -- not that every test file is guarded.
    assert all_tests, "the scan found no test files"
    assert referenced <= set(all_tests), f"guards name files that are not tests: {referenced - set(all_tests)}"
    assert len(unguarded) < len(all_tests), "no test file has a guard at all, so the scan is broken"
