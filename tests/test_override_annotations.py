"""Every method that overrides a base hook must be decorated with ``@override``.

The framework dispatches to plugins by method NAME: ``TrainingEngine`` calls
``callback.on_epoch_end(...)``, the task registry calls ``task.train_step(...)``,
and so on. Nothing binds a subclass method to its base hook except that shared
name — so renaming a base hook leaves the subclass override as dead code the
engine silently never calls. No exception, no log line, just a training run
that quietly skips evaluation or loses its checkpoint state.

``@override`` turns that into a type error: ``ty`` reports
``invalid-explicit-override`` when an annotated method overrides nothing. But
``@override`` only protects what is annotated, and an unannotated override is
invisible to that check — hence this test. It walks the source statically
(no imports, so a module that fails to import cannot mask the finding) and
fails when a subclass defines a method with a base class's name but no
``@override``.

The check is deliberately STRUCTURAL rather than a fixed class list: any class
in ``src/llm`` whose basename resolves to another class in the same package is
checked, so a new plugin family is covered the moment it is written. Bases
defined outside ``src/llm`` (torch's ``nn.Module``, protocols from elsewhere)
are skipped — their method tables are not this repo's to police, and
``forward`` in particular is overridden by design in every torch module.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "llm"

#: Methods every class defines but that are not "hooks" the framework calls.
#: ``__init__`` is inherited-and-overridden constantly and carries no
#: dispatch contract; the dunders below are protocol plumbing.
_IGNORED_METHOD_NAMES = frozenset({"__init__", "__post_init__", "__repr__", "__str__", "__eq__", "__hash__"})


def _parse_all() -> dict[str, ast.Module]:
    """Parse every source module once, keyed by file path."""
    return {str(path): ast.parse(path.read_text(encoding="utf-8")) for path in sorted(SRC_ROOT.rglob("*.py"))}


def _classes_in(tree: ast.Module) -> list[ast.ClassDef]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]


def _is_override(stmt: ast.FunctionDef) -> bool:
    """True when the method carries a literal ``@override`` decorator."""
    for decorator in stmt.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "override":
            return True
        if isinstance(decorator, ast.Attribute) and decorator.attr == "override":
            return True
    return False


def _is_protocol(node: ast.ClassDef) -> bool:
    """True when the class is a ``Protocol`` definition."""
    for base in node.bases:
        name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
        if name == "Protocol":
            return True
    return False


def _in_repo_classes(modules: dict[str, ast.Module]) -> dict[str, ast.ClassDef]:
    """Map class name -> definition, for classes DEFINED in ``src/llm``.

    A name defined twice resolves to the first one seen; the tests below only
    need the method table, and duplicate plugin class names would be a
    different problem.
    """
    found: dict[str, ast.ClassDef] = {}
    for tree in modules.values():
        for node in _classes_in(tree):
            found.setdefault(node.name, node)
    return found


def _method_names(node: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    """Methods defined directly on ``node`` (not inherited), by name."""
    return {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}


def _collect_missing_overrides() -> list[str]:
    """Return ``"path:line Class.method"`` for every unannotated override."""
    modules = _parse_all()
    in_repo = _in_repo_classes(modules)
    missing: list[str] = []

    for path, tree in modules.items():
        for node in _classes_in(tree):
            inherited: set[str] = set()
            direct_protocol_methods: set[str] = set()
            for base in node.bases:
                base_name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
                if base_name not in in_repo:
                    continue
                base_node = in_repo[base_name]
                base_methods = set(_method_names(base_node))
                if _is_protocol(base_node):
                    direct_protocol_methods |= base_methods
                else:
                    inherited |= base_methods
            if not inherited:
                continue
            for name, method in _method_names(node).items():
                if name not in inherited or name in _IGNORED_METHOD_NAMES:
                    continue
                # Satisfying a Protocol is not overriding a dispatched hook:
                # the engine calls the method through the concrete class, so
                # `ty` rejects `@override` on it.
                if name in direct_protocol_methods:
                    continue
                if not _is_override(method):
                    rel = Path(path).relative_to(SRC_ROOT.parent.parent)
                    missing.append(f"{rel}:{method.lineno} {node.name}.{name}")
    return missing


def test_every_override_is_annotated():
    """An unannotated override is invisible to ``ty``'s ``@override`` check."""
    missing = _collect_missing_overrides()

    assert not missing, (
        "these methods override a base-class hook but are not marked @override, "
        "so a later rename of the base hook would leave them silently uncalled:\n  " + "\n  ".join(missing)
    )


def test_the_check_actually_finds_plugin_overrides():
    """Guard against the walker silently matching nothing.

    If the base-class resolution broke (a rename, a moved module, a change in
    how bases are spelled), ``test_every_override_is_annotated`` above would
    pass vacuously forever. Assert that the walk sees a substantial number of
    already-annotated overrides, so a broken walker fails loudly instead.
    """
    modules = _parse_all()
    in_repo = _in_repo_classes(modules)

    annotated = 0
    for tree in modules.values():
        for node in _classes_in(tree):
            inherited: set[str] = set()
            for base in node.bases:
                base_name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
                if base_name in in_repo:
                    inherited |= set(_method_names(in_repo[base_name]))
            for name, method in _method_names(node).items():
                if name in inherited and _is_override(method):
                    annotated += 1

    assert annotated >= 50, f"only {annotated} annotated overrides found — the base-class walk is broken"


@pytest.mark.parametrize(
    ("source", "expect_missing"),
    [
        # Direct subclass, no @override -> reported.
        (
            "class Base:\n    def hook(self): ...\n\nclass Child(Base):\n    def hook(self): ...\n",
            True,
        ),
        # Annotated -> not reported.
        (
            "class Base:\n    def hook(self): ...\n\nclass Child(Base):\n    @override\n    def hook(self): ...\n",
            False,
        ),
        # Not an override at all -> not reported.
        (
            "class Base:\n    def hook(self): ...\n\nclass Child(Base):\n    def other(self): ...\n",
            False,
        ),
        # __init__ is excluded by design.
        (
            "class Base:\n    def __init__(self): ...\n\nclass Child(Base):\n    def __init__(self): ...\n",
            False,
        ),
    ],
)
def test_walker_logic_on_synthetic_sources(source: str, expect_missing: bool):
    """Pin the walker's rules independently of what the repo happens to contain."""
    tree = ast.parse(source)
    classes = _classes_in(tree)
    in_repo = {node.name: node for node in classes}

    missing: list[str] = []
    for node in classes:
        inherited: set[str] = set()
        for base in node.bases:
            base_name = base.id if isinstance(base, ast.Name) else None
            if base_name in in_repo:
                inherited |= set(_method_names(in_repo[base_name]))
        for name, method in _method_names(node).items():
            if name in inherited and name not in _IGNORED_METHOD_NAMES and not _is_override(method):
                missing.append(f"{node.name}.{name}")

    assert bool(missing) is expect_missing, missing
