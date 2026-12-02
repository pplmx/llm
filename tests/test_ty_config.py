"""``ty.toml`` must never exclude the surface the type gate is supposed to cover.

``ty check <path>`` visits only the paths it is given, and ``ty.toml``'s
``exclude`` is applied on top of that. That combination fails silently in a
particularly bad way: if someone adds ``src/**`` (or a parent like ``s*/**``) to
``exclude``, then ``ty check src/llm/`` prints

    WARN No python files found under the given path(s)
    All checks passed!

and the CI step goes green having type-checked nothing. The same happens to any
directory that silently stops being checked. Nothing in the repo noticed that
shape before, so these tests pin it.

The second test guards the opposite failure, which this file's history actually
hit: fifteen ``exclude`` entries, nine of them naming directories with no
checkable Python at all. A no-op entry is not harmless — it makes the config read
as though a lot is being deliberately skipped, and it hides the moment a real
file appears under one of those names. An entry has to point at something.
"""

from __future__ import annotations

import pathlib
import tomllib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TY_CONFIG = REPO_ROOT / "ty.toml"

# Directories the gate must always cover. Kept as data so a new gated surface
# (e.g. a future `tools/`) is one line here rather than a rewritten assertion.
GATED_DIRECTORIES = ("src/llm", "scripts")

# Excludes allowed to name a directory with no checkable Python.
#
# Empty on purpose: every current entry is justified in ty.toml by real
# diagnostics, so an entry that matches nothing is a mistake. Add a name here
# only with a reason that survives review.
EXEMPT_EMPTY_EXCLUDES: frozenset[str] = frozenset()


def _excludes() -> list[str]:
    config = tomllib.loads(TY_CONFIG.read_text(encoding="utf-8"))
    return list(config.get("src", {}).get("exclude", []))


def _exclude_prefixes() -> list[str]:
    """``tests/**`` -> ``tests``, so a pattern can be compared to a directory."""
    return [pattern.removesuffix("/**").rstrip("/") for pattern in _excludes()]


def _has_python(path: pathlib.Path) -> bool:
    return any(path.rglob("*.py")) or any(path.rglob("*.ipynb"))


@pytest.mark.parametrize("gated", GATED_DIRECTORIES)
def test_no_exclude_pattern_covers_a_gated_directory(gated: str) -> None:
    """No ``exclude`` entry may match, or contain, a gated directory."""
    gated_path = (REPO_ROOT / gated).resolve()
    covering = [
        pattern
        for pattern, prefix in zip(_excludes(), _exclude_prefixes(), strict=True)
        if gated_path == (REPO_ROOT / prefix).resolve() or gated_path.is_relative_to((REPO_ROOT / prefix).resolve())
    ]
    assert not covering, (
        f"ty.toml excludes {covering}, which covers the gated directory {gated!r}. "
        "`ty check` would print 'No python files found' and pass having checked "
        "nothing."
    )


def test_every_exclude_entry_names_a_directory_holding_checkable_python() -> None:
    """A no-op exclude is a lie about what the gate skips."""
    empty: list[str] = []
    for pattern, prefix in zip(_excludes(), _exclude_prefixes(), strict=True):
        directory = REPO_ROOT / prefix
        matches_nothing = not directory.exists() or not _has_python(directory)
        if matches_nothing and pattern not in EXEMPT_EMPTY_EXCLUDES:
            empty.append(pattern)
    assert not empty, (
        f"ty.toml excludes {empty}, but those directories hold no Python/notebook "
        "files (or do not exist). An exclude that matches nothing makes the config "
        "read as though it skips far more than it does. Delete the entry."
    )


def test_the_gated_directories_are_not_excluded_by_a_prefix_glob() -> None:
    """A wildcard prefix such as ``s*/**`` must not swallow a gated directory.

    ``fnmatch``-style prefixes do not resolve to a real path, so the check above
    (which compares resolved paths) cannot see them; this one compares the raw
    leading segment instead.
    """
    swallowed: list[str] = []
    for pattern, prefix in zip(_excludes(), _exclude_prefixes(), strict=True):
        if any(char in prefix for char in "*?["):
            for gated in GATED_DIRECTORIES:
                first_segment = gated.split("/")[0]
                if pathlib.PurePosixPath(first_segment).match(prefix):
                    swallowed.append(f"{pattern} matches {gated}")
    assert not swallowed, f"ty.toml excludes swallow a gated directory: {swallowed}"
