"""Validate ``tests/property/bug_registry.py`` against the tree it describes.

The registry is generated data (``tests/property/inventory.py --write``), but a
generated file can still rot: a test can be renamed, a guard removed, a status
misspelled. This checker is the mechanical gate for that:

* every status is one of the four documented values;
* ids are unique and use the documented prefixes;
* every record carries sources, a module, a root cause and an impact;
* every ``property-testable`` record names a test FUNCTION that exists
  (parsed with ``ast``, not imported): ``tests/property/test_*.py`` for
  converted records, or the guard table's own regression test for a guard;
* no two records claim the same property test;
* the guard table in ``scripts/verify_guards.py`` and the registry agree in
  BOTH directions, so a new guard cannot be added without a record and a
  stale guard record cannot survive its guard.

Usage::

    uv run --frozen python scripts/check_bug_property_registry.py
    uv run --frozen python scripts/check_bug_property_registry.py --list-property-tests

Exit status: 0 when the registry is consistent, 1 otherwise. There is no
partially-valid mode: a single broken record fails the gate.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import pathlib
import sys
import types
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VALID_STATUSES = {"property-testable", "example-guard", "non-code", "unclassified"}
PROPERTY_DIR = REPO_ROOT / "tests" / "property"


def load_registry() -> tuple[object, ...]:
    """Import the generated registry (``tests`` is a namespace package)."""
    module = importlib.import_module("tests.property.bug_registry")
    return tuple(module.BUGS)


def load_guards() -> dict[str, str]:
    """Guard name -> the guard table's own regression test path."""
    path = REPO_ROOT / "scripts" / "verify_guards.py"
    module = types.ModuleType("_verify_guards")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)  # noqa: S102
    return {guard.name: guard.test for guard in module.GUARDS}


def _test_function_exists(node: str) -> str | None:
    """Validate ``tests/...py::test_name``; return a problem string or None."""
    if "::" not in node:
        return f"{node!r} is not a pytest node id (expected 'path::test_name')"
    relative, _, function = node.partition("::")
    path = REPO_ROOT / relative
    if not path.is_file():
        return f"{node!r} names a missing file ({relative})"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return f"{relative} cannot be parsed: {exc}"
    functions = {
        statement.name for statement in tree.body if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if function not in functions:
        return f"{relative} has no top-level function {function!r}"
    return None


def validate(
    bugs: tuple[object, ...], guards: dict[str, str]
) -> tuple[list[str], dict[str, int], list[tuple[str, str]]]:
    problems: list[str] = []
    statuses: Counter[str] = Counter()
    property_tests: list[tuple[str, str]] = []
    seen_ids: set[str] = set()

    for bug in bugs:
        identifier = getattr(bug, "id", "")
        status = getattr(bug, "status", "")
        sources = getattr(bug, "sources", ())
        test = getattr(bug, "test", None)
        if not isinstance(identifier, str) or not identifier:
            problems.append(f"a record has no id: {bug!r}")
            continue
        if identifier in seen_ids:
            problems.append(f"duplicate id: {identifier}")
        seen_ids.add(identifier)
        if not identifier.startswith(("G-", "C-", "CH-")):
            problems.append(f"{identifier}: id must start with G-, C- or CH-")
        statuses[status] += 1
        for field in ("module", "root_cause", "impact"):
            value = getattr(bug, field, None)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{identifier}: {field} is empty")
        if not isinstance(sources, tuple) or not sources:
            problems.append(f"{identifier}: sources must be a non-empty tuple")
        else:
            problems.extend(
                f"{identifier}: unknown source {source!r}"
                for source in sources
                if not isinstance(source, str) or not source.startswith(("guard:", "commit:", "changelog:"))
            )
        if status not in VALID_STATUSES:
            problems.append(f"{identifier}: unknown status {status!r}")
            continue
        if status == "property-testable":
            if not isinstance(test, str):
                problems.append(f"{identifier}: property-testable record has no test")
                continue
            if not test.startswith("tests/property/test_"):
                # Guard records may point at the guard table's own regression
                # test, which can live in tests/core or tests/inference. The
                # guard mutation still proves the test is discriminative.
                guard_test = guards.get(identifier[2:]) if identifier.startswith("G-") else None
                if guard_test is None or test.split("::")[0] != guard_test:
                    problems.append(f"{identifier}: property test {test!r} is not under tests/property/")
            problem = _test_function_exists(test)
            if problem:
                problems.append(f"{identifier}: {problem}")
            property_tests.append((identifier, test))
        elif status in {"unclassified", "non-code"} and test is not None:
            problems.append(f"{identifier}: {status} record must not claim a test")

    duplicate_tests = [node for node, count in Counter(test for _id, test in property_tests).items() if count > 1]
    for node in duplicate_tests:
        owners = [identifier for identifier, test in property_tests if test == node]
        problems.append(f"{node}: claimed by more than one record ({owners})")

    registry_guards = {identifier[2:] for identifier in seen_ids if identifier.startswith("G-")}
    problems.extend(
        f"guard {name!r} is in verify_guards.py but has no registry record"
        for name in sorted(set(guards) - registry_guards)
    )
    problems.extend(
        f"registry claims guard {name!r}, which verify_guards.py no longer has"
        for name in sorted(registry_guards - set(guards))
    )

    return problems, dict(statuses), property_tests


def _property_test_functions() -> set[str]:
    """Every ``tests/property/test_*.py::function`` in the tree."""
    found: set[str] = set()
    for path in sorted(PROPERTY_DIR.glob("test_*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for statement in tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name.startswith("test_"):
                found.add(f"tests/property/{path.name}::{statement.name}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-property-tests", action="store_true", help="Print the covered test nodes and exit.")
    args = parser.parse_args()

    bugs = load_registry()
    guards = load_guards()
    problems, statuses, property_tests = validate(bugs, guards)

    if args.list_property_tests:
        for identifier, test in property_tests:
            print(f"{identifier:40} {test}")
        return 0

    print(f"records: {len(bugs)}")
    for status in sorted(VALID_STATUSES):
        print(f"  {status:20} {statuses.get(status, 0)}")
    print(f"guards in verify_guards.py: {len(guards)}")
    print(f"property tests claimed: {len(property_tests)}")

    covered = {test for _identifier, test in property_tests}
    uncovered = sorted(_property_test_functions() - covered)
    if uncovered:
        print(f"note: {len(uncovered)} property test function(s) are not claimed by a property-testable record:")
        for node in uncovered:
            print(f"  {node}")

    if problems:
        print(f"\n{len(problems)} registry problem(s):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("\nregistry is consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
