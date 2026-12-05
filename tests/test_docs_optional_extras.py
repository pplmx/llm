"""Every optional dependency group must be findable from the docs.

`pyproject.toml` declares six extras. A user on a base install who follows a
tutorial that says `uv run tensorboard --logdir runs/` gets a bare
`No module named tensorboard` — or, worse, a training run that logs nothing —
and nothing in the docs said the feature lives behind `--extra logging`.

This checks the correspondence: every declared extra is named somewhere in the
docs, and every `--extra X` the docs tell people to run exists.
"""

from __future__ import annotations

import pathlib
import re
import tomllib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"
PYPROJECT = REPO_ROOT / "pyproject.toml"

pytestmark = pytest.mark.quick


def _declared_extras() -> set[str]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return set(data["project"]["optional-dependencies"])


def _documented_extras() -> set[str]:
    found: set[str] = set()
    for path in DOCS.rglob("*.md"):
        found |= set(re.findall(r"--extra ([a-z0-9_-]+)", path.read_text(encoding="utf-8")))
    return found


def test_every_documented_extra_is_declared():
    """A tutorial telling people to install something that does not exist."""
    unknown = sorted(_documented_extras() - _declared_extras())

    assert not unknown, f"docs reference undeclared extras: {unknown}"


def test_every_declared_extra_is_documented():
    """An extra nobody can discover is a feature nobody can install.

    `dvc` and `logging` were both in this state: `logging` in particular was
    the one that mattered, because the tutorials tell the reader to run
    `uv run tensorboard` and the extra carries tensorboard's only install hint.
    """
    undocumented = sorted(_declared_extras() - _documented_extras())

    assert not undocumented, (
        "these extras are declared in pyproject.toml but never mentioned in docs/ "
        f"(no `--extra <name>` anywhere): {undocumented}"
    )


def test_the_scan_is_not_vacuous():
    """Both sides must actually be non-empty, or the two tests above pass trivially."""
    assert len(_declared_extras()) >= 5, "the extras parse returned almost nothing"
    assert len(_documented_extras()) >= 4, "the docs scan found almost nothing"


def test_the_logging_extra_carries_tensorboard():
    """Pin the specific pairing the tutorials depend on."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    logging_extra = data["project"]["optional-dependencies"]["logging"]

    assert any(spec.startswith("tensorboard") for spec in logging_extra), (
        "the tutorials tell readers to run tensorboard; the `logging` extra must install it"
    )
