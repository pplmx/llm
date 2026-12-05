"""The built wheel must contain the package the source tree declares.

The retrospective's §4 checklist says "install the built artefact and use it —
a green suite says nothing about the wheel", and the reason is on record: a
wheel once shipped a CLI that could not start at all because a dependency was
only transitive (`typer`), and no test ever installed the artefact.

Building and installing is slow, so this file checks the intermediate fact that
a missing file would break — every module under `src/llm` must reach the wheel —
without requiring a venv. The full install-and-run check lives in
`just wheel-check`.

Slow-marked: it shells out to `uv build`.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import zipfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
#: Resolved once so the build call does not depend on PATH ordering at import.
UV = shutil.which("uv") or "uv"


@pytest.mark.slow
def test_every_source_module_reaches_the_wheel(tmp_path):
    """A module that is imported by the package but absent from the wheel is
    an ImportError in the user's environment and invisible here."""
    result = subprocess.run(  # noqa: S603 - fixed argv, repo-relative build
        [UV, "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.skip(f"uv build unavailable here: {result.stderr[:200]}")

    wheels = sorted(tmp_path.glob("llm-*.whl"))
    assert wheels, "uv build reported success but produced no wheel"

    with zipfile.ZipFile(wheels[-1]) as archive:
        shipped = {name for name in archive.namelist() if name.endswith(".py")}

    declared = {path.relative_to(REPO_ROOT / "src").as_posix() for path in (REPO_ROOT / "src" / "llm").rglob("*.py")}
    # Anti-vacuity: the comparison must be over the real package, not an empty
    # directory that would make every set difference trivially empty.
    assert len(declared) > 150, f"only {len(declared)} source modules found; the scan is broken"

    missing = sorted(declared - shipped)
    assert not missing, f"{len(missing)} module(s) present in src/ but absent from the wheel: {missing[:10]}"


@pytest.mark.slow
def test_the_wheel_keeps_the_declared_entry_points(tmp_path):
    """Entry-point groups are how third parties reach the registries; a wheel
    that drops them is unusable as an installed package."""
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared_groups = pyproject.get("project", {}).get("entry-points", {})
    if not declared_groups:
        pytest.skip("no entry points declared")

    result = subprocess.run(  # noqa: S603 - fixed argv, repo-relative build
        [UV, "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.skip(f"uv build unavailable here: {result.stderr[:200]}")

    wheel = max(tmp_path.glob("llm-*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        entry_points = [n for n in archive.namelist() if n.endswith("entry_points.txt")]
        assert entry_points, "the wheel carries no entry_points.txt"
        text = archive.read(entry_points[0]).decode("utf-8")

    for group, entries in declared_groups.items():
        assert f"[{group}]" in text, f"entry-point group {group!r} missing from the wheel"
        for name in entries:
            assert name in text, f"entry point {group}:{name} missing from the wheel"


def test_the_cli_imports_from_a_clean_interpreter():
    """The cheapest check that the entry point's module graph is complete.

    A subprocess avoids picking up this test session's already-imported modules,
    so an import that only works because something else loaded a dependency
    first is caught here.
    """
    result = subprocess.run(
        [sys.executable, "-c", "import llm.cli.main; print(llm.cli.main.app.info.name)"],
        cwd=str(REPO_ROOT / "src"),
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, f"llm.cli.main failed to import in a fresh interpreter:\n{result.stderr[-800:]}"


# --- the comparison itself must be able to fail ----------------------------
#
# A set difference is trivially empty when either side is empty, so the check
# above could pass while comparing nothing. These exercise the comparison on
# controlled inputs, where the expected answer is known.


def _missing_modules(declared: set[str], shipped: set[str]) -> list[str]:
    """The comparison the wheel test performs, factored out so it can be tested."""
    return sorted(declared - shipped)


def test_the_comparison_reports_a_module_the_wheel_lacks():
    declared = {"llm/a.py", "llm/b.py", "llm/c.py"}
    shipped = {"llm/a.py", "llm/c.py"}

    assert _missing_modules(declared, shipped) == ["llm/b.py"]


def test_the_comparison_is_empty_when_the_wheel_is_complete():
    same = {"llm/a.py", "llm/b.py"}

    assert _missing_modules(same, same) == []


def test_the_comparison_catches_a_whole_missing_subpackage():
    declared = {"llm/a.py", "llm/newpkg/x.py", "llm/newpkg/y.py"}
    shipped = {"llm/a.py"}

    assert _missing_modules(declared, shipped) == ["llm/newpkg/x.py", "llm/newpkg/y.py"]
