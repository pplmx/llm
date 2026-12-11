#!/usr/bin/env python3
"""Static dead-code audit for ``src/llm``.

Builds a reference inventory for every Python module under ``src/llm`` and
classifies each module by the evidence that keeps it alive:

* ``runtime``    -- reachable from the package roots through static imports
                    (package roots: ``llm/__init__.py``, ``llm/__main__.py``,
                    ``pyproject.toml`` entry points and the ``llm`` script)
* ``entrypoint`` -- named by a ``[project.entry-points]`` / ``[project.scripts]``
                    record in ``pyproject.toml``
* ``test``       -- imported or named by a string in ``tests/``
* ``docs``       -- named by an explicit module path in ``docs/`` (plus the
                    top-level README / ROADMAP / CHANGELOG)
* ``example``    -- imported or named by ``examples/``, ``scripts/``,
                    ``configs/``, the Justfile or ``.github/``
* ``dynamic``    -- named by an ``importlib.import_module(...)`` literal or
                    reached by a ``pkgutil.walk_packages`` over a literal
                    ``llm.*`` package (e.g. the safe-globals allowlist)
* ``registry``   -- registered under a string key that is mentioned by tests or
                    docs (weak evidence: the defining module still needs an
                    import to register it)
* ``none``       -- no evidence at all

The script is deliberately conservative: only modules with **zero** evidence of
any kind are reported as ``dead`` candidates. A module that is only imported by
tests is reported as ``test-only`` -- a test is a contract, not proof of
deletion safety.

Run from the repository root::

    uv run --frozen python scripts/dead_code_audit.py
    uv run --frozen python scripts/dead_code_audit.py --json

Exit code is always 0 (this is an inventory, not a gate).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "llm"
TESTS_ROOT = REPO_ROOT / "tests"
DOCS_ROOT = REPO_ROOT / "docs"
EXAMPLES_ROOT = REPO_ROOT / "examples"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
CONFIGS_ROOT = REPO_ROOT / "configs"
GITHUB_ROOT = REPO_ROOT / ".github"
PYPROJECT = REPO_ROOT / "pyproject.toml"

TOP_LEVEL_DOCS = ("README.md", "ROADMAP.md", "CHANGELOG.md", "CONTRIBUTING.md")
SCAN_EXTRA_FILES = ("Justfile", "mkdocs.yml")

#: Directories excluded from the rendered docs site (mkdocs ``exclude_docs``):
#: historical records, agent process docs and verification reports. A module
#: mentioned only there is weaker evidence than a published guide / API page.
_ARCHIVE_DOC_DIRS = ("audits", "superpowers", "agents", "verification")

DOTTED_RE = re.compile(r"(?<![\w.])llm(?:\.[A-Za-z_]\w*)+")
PATH_RE = re.compile(r"(?<![\w./-])(?:src/)?llm/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py")


@dataclass(frozen=True)
class ModuleInfo:
    """One Python module in the source tree."""

    name: str
    path: Path
    is_package: bool
    raw: int
    sloc: int


@dataclass
class Ref:
    """A single piece of evidence that a module is referenced."""

    source: str
    lineno: int
    detail: str = ""


@dataclass
class ModuleEvidence:
    """All references collected for one module."""

    runtime: bool = False
    entrypoint: list[Ref] = field(default_factory=list)
    test: list[Ref] = field(default_factory=list)
    docs: list[Ref] = field(default_factory=list)
    example: list[Ref] = field(default_factory=list)
    dynamic: list[Ref] = field(default_factory=list)
    registry: list[Ref] = field(default_factory=list)
    src_string: list[Ref] = field(default_factory=list)


def _count_sloc(lines: list[str]) -> int:
    """Non-blank, non-comment-only lines.

    Docstrings and multi-line strings are counted as source: deleting a module
    deletes them too, and they carry the documented contract text. Blank lines
    and lines whose first non-space character is ``#`` are excluded.
    """
    return sum(1 for line in lines if line.strip() and not line.strip().startswith("#"))


def discover_modules() -> dict[str, ModuleInfo]:
    modules: dict[str, ModuleInfo] = {}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PKG_ROOT).with_suffix("")
        parts = list(rel.parts)
        is_package = parts[-1] == "__init__"
        if is_package:
            parts = parts[:-1]
        name = "llm" + (("." + ".".join(parts)) if parts else "")
        lines = path.read_text(encoding="utf-8").splitlines()
        modules[name] = ModuleInfo(
            name=name,
            path=path,
            is_package=is_package,
            raw=len(lines),
            sloc=_count_sloc(lines),
        )
    return modules


def _source_tree_hash(modules: dict[str, ModuleInfo]) -> str:
    """Content hash of the audited source tree, so a run is reproducible by snapshot."""
    digest = hashlib.sha256()
    for name in sorted(modules):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(modules[name].path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _package_of(module: ModuleInfo) -> str:
    if module.is_package:
        return module.name
    parent = module.name.rpartition(".")[0]
    return parent


def _ancestors(name: str, modules: dict[str, ModuleInfo]) -> list[str]:
    parts = name.split(".")
    out: list[str] = []
    for i in range(len(parts), 1, -1):
        candidate = ".".join(parts[:i])
        if candidate in modules and candidate != name:
            out.append(candidate)
    return out


def _longest_module_prefix(dotted: str, modules: dict[str, ModuleInfo]) -> str | None:
    parts = dotted.split(".")
    for i in range(len(parts), 1, -1):
        candidate = ".".join(parts[:i])
        if candidate in modules:
            return candidate
    return None


def _module_from_path(raw: str, modules: dict[str, ModuleInfo]) -> str | None:
    text = raw.strip()
    text = text.removeprefix("src/")
    if not text.startswith("llm/"):
        return None
    text = text[len("llm/") :]
    text = text.removesuffix(".py")
    dotted = "llm." + text.replace("/", ".")
    return _longest_module_prefix(dotted, modules)


def _resolve_import(
    node: ast.Import | ast.ImportFrom,
    module: ModuleInfo,
    modules: dict[str, ModuleInfo],
) -> list[tuple[str, int]]:
    """Return ``(target_module, lineno)`` for every repo module an import names."""
    hits: list[tuple[str, int]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name in modules:
                hits.append((alias.name, node.lineno))
            else:
                # ``import llm.foo.bar as baz`` names the leaf module exactly;
                # a plain package import that only exists as a prefix is still
                # a reference to that package.
                prefix = _longest_module_prefix(alias.name, modules)
                if prefix:
                    hits.append((prefix, node.lineno))
        return hits

    # ImportFrom.
    base = ""
    if node.level:
        base = _package_of(module)
        for _ in range(node.level - 1):
            base = base.rpartition(".")[0] if "." in base else ""
    if node.module:
        base = f"{base}.{node.module}" if base else node.module
    if base in modules:
        hits.append((base, node.lineno))
    for alias in node.names:
        candidate = f"{base}.{alias.name}" if base else alias.name
        if candidate in modules:
            hits.append((candidate, node.lineno))
    return hits


class _ImportCollector(ast.NodeVisitor):
    """Collect imports and literal module-path strings from one source file.

    ``lazy`` marks imports nested inside a function body: they do not run at
    module import time, but they still name a real dependency, so they count
    for reachability (the caller is what triggers them).
    """

    def __init__(self, module: ModuleInfo, modules: dict[str, ModuleInfo]) -> None:
        self.module = module
        self.modules = modules
        self.imports: list[tuple[str, int, bool]] = []
        self.strings: list[tuple[str, int]] = []
        self.dynamic: list[tuple[str, int, str]] = []
        self.registry_keys: list[tuple[str, int]] = []
        self._function_depth = 0

    def collect(self, tree: ast.AST) -> None:
        self.visit(tree)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def visit_Import(self, node: ast.Import) -> None:
        for target, lineno in _resolve_import(node, self.module, self.modules):
            self.imports.append((target, lineno, self._function_depth > 0))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for target, lineno in _resolve_import(node, self.module, self.modules):
            self.imports.append((target, lineno, self._function_depth > 0))
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.strings.append((node.value, node.lineno))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        func_name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        if func_name == "import_module" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                self.dynamic.append((arg.value, node.lineno, "importlib.import_module literal"))
        if isinstance(func, ast.Name) and func.id.startswith("register_") and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                self.registry_keys.append((arg.value, node.lineno))
        # ``TASK_REGISTRY.register("lm", ...)`` style.
        if isinstance(func, ast.Attribute) and func.attr == "register" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                self.registry_keys.append((arg.value, node.lineno))
        self.generic_visit(node)


def _iter_python_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _scan_python_file(
    path: Path, modules: dict[str, ModuleInfo]
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Return ``(imported_modules, string_referenced_modules)`` for a Python file."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError, UnicodeDecodeError:
        return [], []
    # Build a module shell so relative imports in the scanned file resolve the
    # same way they do for source modules. Test files are not package modules in
    # this repo (pytest uses rootdir-based imports); ``path.stem`` keeps it
    # harmless because tests import ``llm.*`` absolutely.
    shell = ModuleInfo(name=path.stem, path=path, is_package=False, raw=0, sloc=0)
    collector = _ImportCollector(shell, modules)
    collector.collect(tree)
    imported: list[tuple[str, int]] = [(target, lineno) for target, lineno, _lazy in collector.imports]
    strings: list[tuple[str, int]] = []
    for text, lineno in collector.strings:
        for match in DOTTED_RE.finditer(text):
            found = _longest_module_prefix(match.group(0), modules)
            if found:
                strings.append((found, lineno))
        for match in PATH_RE.finditer(text):
            found = _module_from_path(match.group(0), modules)
            if found:
                strings.append((found, lineno))
    return imported, strings


def _scan_text_file(path: Path, modules: dict[str, ModuleInfo]) -> list[tuple[str, int]]:
    """Return module references in a non-Python text file, with line numbers."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError, OSError:
        return []
    refs: list[tuple[str, int]] = []
    for lineno, line in enumerate(lines, start=1):
        for match in DOTTED_RE.finditer(line):
            found = _longest_module_prefix(match.group(0), modules)
            if found:
                refs.append((found, lineno))
        for match in PATH_RE.finditer(line):
            found = _module_from_path(match.group(0), modules)
            if found:
                refs.append((found, lineno))
    return refs


def load_entry_points() -> list[tuple[str, str, str]]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data.get("project", {})
    entries: list[tuple[str, str, str]] = []
    for group, items in project.get("entry-points", {}).items():
        for name, target in items.items():
            entries.append((group, name, target))
    for name, target in project.get("scripts", {}).items():
        entries.append(("console_scripts", name, target))
    return entries


def collect_all(
    modules: dict[str, ModuleInfo],
) -> tuple[dict[str, ModuleEvidence], dict[str, list[tuple[str, int, str]]], dict[str, set[str]]]:
    evidence: dict[str, ModuleEvidence] = {name: ModuleEvidence() for name in modules}
    registry_defs: dict[str, list[tuple[str, int, str]]] = defaultdict(list)

    # --- src: imports, literal strings, dynamic imports, registry keys ------
    src_import_graph: dict[str, set[str]] = {name: set() for name in modules}
    walked_packages: list[tuple[str, str, int]] = []
    for name, info in modules.items():
        try:
            tree = ast.parse(info.path.read_text(encoding="utf-8"))
        except SyntaxError, UnicodeDecodeError:
            continue
        collector = _ImportCollector(info, modules)
        collector.collect(tree)
        for target, _lineno, _lazy in collector.imports:
            src_import_graph[name].add(target)
            for ancestor in _ancestors(target, modules):
                src_import_graph[name].add(ancestor)
        for text, lineno in collector.strings:
            for match in DOTTED_RE.finditer(text):
                found = _longest_module_prefix(match.group(0), modules)
                if found:
                    evidence[found].src_string.append(Ref(str(info.path.relative_to(REPO_ROOT)), lineno))
            for match in PATH_RE.finditer(text):
                found = _module_from_path(match.group(0), modules)
                if found:
                    evidence[found].src_string.append(Ref(str(info.path.relative_to(REPO_ROOT)), lineno))
        for dotted, lineno, why in collector.dynamic:
            found = _longest_module_prefix(dotted, modules)
            if found:
                evidence[found].dynamic.append(Ref(str(info.path.relative_to(REPO_ROOT)), lineno, why))
        for key, lineno in collector.registry_keys:
            registry_defs[key].append((name, lineno, str(info.path.relative_to(REPO_ROOT))))
        # A file that walks packages dynamically references every llm.* literal
        # it carries, and every module under such a package is loaded at run
        # time (the safe-globals allowlist in llm/utils/serialization.py).
        if any("walk_packages" in ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)):
            walked_packages.extend(
                (match.group(0), str(info.path.relative_to(REPO_ROOT)), lineno)
                for text, lineno in collector.strings
                for match in DOTTED_RE.finditer(text)
            )

    for dotted, source, lineno in walked_packages:
        package = dotted.rstrip(".")
        if package in modules or any(m.startswith(package + ".") for m in modules):
            for candidate in modules:
                if candidate == package or candidate.startswith(package + "."):
                    evidence[candidate].dynamic.append(Ref(source, lineno, f"pkgutil.walk_packages({package})"))

    # --- entry points ------------------------------------------------------
    entries = load_entry_points()
    for group, ep_name, target in entries:
        mod_name = target.split(":", 1)[0].strip()
        if mod_name in modules:
            evidence[mod_name].entrypoint.append(Ref("pyproject.toml", 0, f"[{group}] {ep_name} = {target}"))

    # --- tests -------------------------------------------------------------
    for path in _iter_python_files(TESTS_ROOT):
        rel = str(path.relative_to(REPO_ROOT))
        imported, strings = _scan_python_file(path, modules)
        for target, lineno in imported:
            evidence[target].test.append(Ref(rel, lineno, "import"))
        for target, lineno in strings:
            evidence[target].test.append(Ref(rel, lineno, "string"))

    # --- docs --------------------------------------------------------------
    doc_files = sorted(DOCS_ROOT.rglob("*.md")) if DOCS_ROOT.exists() else []
    doc_files += [REPO_ROOT / name for name in TOP_LEVEL_DOCS if (REPO_ROOT / name).exists()]
    for path in doc_files:
        rel = str(path.relative_to(REPO_ROOT))
        tier = "archive" if any(part in _ARCHIVE_DOC_DIRS for part in path.parts) else "published"
        for target, lineno in _scan_text_file(path, modules):
            evidence[target].docs.append(Ref(rel, lineno, tier))

    # --- examples / scripts / configs / CI / Justfile / mkdocs -------------
    extra_files = [REPO_ROOT / name for name in SCAN_EXTRA_FILES if (REPO_ROOT / name).exists()]
    for path in _iter_python_files(EXAMPLES_ROOT) + _iter_python_files(SCRIPTS_ROOT) + _iter_python_files(GITHUB_ROOT):
        rel = str(path.relative_to(REPO_ROOT))
        imported, strings = _scan_python_file(path, modules)
        for target, lineno in imported:
            evidence[target].example.append(Ref(rel, lineno, "import"))
        for target, lineno in strings:
            evidence[target].example.append(Ref(rel, lineno, "string"))
    for root in (CONFIGS_ROOT, GITHUB_ROOT):
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix == ".py":
                continue
            rel = str(path.relative_to(REPO_ROOT))
            for target, lineno in _scan_text_file(path, modules):
                evidence[target].example.append(Ref(rel, lineno, "text"))
    for path in extra_files:
        rel = str(path.relative_to(REPO_ROOT))
        for target, lineno in _scan_text_file(path, modules):
            evidence[target].example.append(Ref(rel, lineno, "text"))

    # --- registry keys (weak evidence) ------------------------------------
    # Search tests/docs/configs for the *key strings* registered in code. This
    # proves a named feature is a documented/tested contract even when the
    # module itself is not imported anywhere statically.
    key_sources: list[tuple[Path, str]] = []
    key_sources.extend((p, str(p.relative_to(REPO_ROOT))) for p in _iter_python_files(TESTS_ROOT))
    key_sources.extend((p, str(p.relative_to(REPO_ROOT))) for p in doc_files)
    if CONFIGS_ROOT.exists():
        key_sources.extend((p, str(p.relative_to(REPO_ROOT))) for p in sorted(CONFIGS_ROOT.rglob("*")) if p.is_file())
    for key, definitions in registry_defs.items():
        if len(key) < 2:
            continue
        pattern_py = re.compile(rf"""["']{re.escape(key)}["']""")
        pattern_md = re.compile(rf"`{re.escape(key)}`")
        for path, rel in key_sources:
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError, OSError:
                continue
            for lineno, line in enumerate(lines, start=1):
                # A key registered twice in code is attributed to every
                # definition; the mention is still weak evidence.
                hit = bool(pattern_md.search(line)) if path.suffix == ".md" else bool(pattern_py.search(line))
                if not hit:
                    continue
                for defining_module, _def_lineno, _def_rel in definitions:
                    evidence[defining_module].registry.append(Ref(rel, lineno, f"registry key {key!r}"))

    # --- runtime reachability ---------------------------------------------
    roots = {"llm", "llm.__main__"}
    for _group, _ep_name, target in entries:
        roots.add(target.split(":", 1)[0].strip())
    roots &= set(modules)
    reachable: set[str] = set()
    stack = list(roots)
    while stack:
        current = stack.pop()
        if current in reachable:
            continue
        reachable.add(current)
        stack.extend(dep for dep in src_import_graph.get(current, ()) if dep not in reachable)
    for name in reachable:
        evidence[name].runtime = True

    return evidence, registry_defs, src_import_graph


def classify(ev: ModuleEvidence) -> str:
    if ev.runtime:
        return "runtime"
    if ev.entrypoint:
        return "entrypoint"
    has_test = bool(ev.test)
    has_published_docs = any(ref.detail == "published" for ref in ev.docs)
    has_archive_docs = any(ref.detail == "archive" for ref in ev.docs)
    has_example = bool(ev.example)
    has_dynamic = bool(ev.dynamic)
    has_registry = bool(ev.registry)
    if has_test and has_published_docs:
        return "test+docs"
    if has_test and has_archive_docs:
        return "test+archive"
    if has_test:
        return "test-only"
    if has_published_docs:
        return "docs-only"
    if has_archive_docs:
        return "archive-only"
    if has_example:
        return "example-only"
    if has_dynamic:
        return "dynamic-only"
    if has_registry:
        return "registry-only"
    return "dead"


def _fmt(n: int) -> str:
    return f"{n:,}"


def _top_package(name: str) -> str:
    parts = name.split(".")
    return parts[1] if len(parts) > 1 else "(root)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a machine-readable summary instead of text")
    parser.add_argument(
        "--modules",
        action="store_true",
        help="print one row per module: verdict and reference counts",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="print every reference for the runtime-unreachable modules (report evidence)",
    )
    args = parser.parse_args(argv)

    modules = discover_modules()
    evidence, registry_defs, src_import_graph = collect_all(modules)

    total_raw = sum(m.raw for m in modules.values())
    total_sloc = sum(m.sloc for m in modules.values())
    tree_hash = _source_tree_hash(modules)
    rows = [(name, modules[name], evidence[name], classify(evidence[name])) for name in sorted(modules)]
    src_importers: dict[str, int] = defaultdict(int)
    for importers in src_import_graph.values():
        for dep in importers:
            src_importers[dep] += 1
    counts = defaultdict(int)
    sloc_by_class = defaultdict(int)
    raw_by_class = defaultdict(int)
    for _name, info, _ev, verdict in rows:
        counts[verdict] += 1
        sloc_by_class[verdict] += info.sloc
        raw_by_class[verdict] += info.raw

    # Dead components: unreachable modules connected by import edges, with no
    # external evidence at all. A docstring/path reference inside reachable
    # source is recorded as "src_string" and is deliberately NOT enough to
    # declare a module alive, but it does demote it to "suspect", never "dead".
    unreachable = {name for name, info, _ev, verdict in rows if verdict not in {"runtime", "entrypoint"}}
    component_of: dict[str, int] = {}
    components: list[set[str]] = []
    for name in sorted(unreachable):
        if name in component_of:
            continue
        comp: set[str] = set()
        stack = [name]
        while stack:
            current = stack.pop()
            if current in comp:
                continue
            comp.add(current)
            stack.extend(dep for dep in src_import_graph.get(current, ()) if dep in unreachable and dep not in comp)
            stack.extend(
                other for other in unreachable if current in src_import_graph.get(other, ()) and other not in comp
            )
        for member in comp:
            component_of[member] = len(components)
        components.append(comp)

    dead_components: list[set[str]] = []
    suspect_components: list[set[str]] = []
    for comp in components:
        external = any(
            evidence[m].test or evidence[m].docs or evidence[m].example or evidence[m].dynamic or evidence[m].registry
            for m in comp
        )
        any_src_string = any(evidence[m].src_string for m in comp)
        if not external and not any_src_string:
            dead_components.append(comp)
        elif not external and any_src_string:
            suspect_components.append(comp)

    dead_names = sorted(n for comp in dead_components for n in comp)
    suspect_names = sorted(n for comp in suspect_components for n in comp)
    dead_sloc = sum(modules[n].sloc for n in dead_names)
    dead_raw = sum(modules[n].raw for n in dead_names)
    suspect_sloc = sum(modules[n].sloc for n in suspect_names)
    suspect_raw = sum(modules[n].raw for n in suspect_names)

    # Strong contracts: runtime / entrypoint / test / docs / example.
    contracted = {
        name for name, info, ev, _verdict in rows if ev.runtime or ev.entrypoint or ev.test or ev.docs or ev.example
    }
    contracted_sloc = sum(modules[n].sloc for n in contracted)
    tested = {name for name, _i, ev, _v in rows if ev.test}
    documented = {name for name, _i, ev, _v in rows if ev.docs}

    # Per top-level subpackage.
    package_stats: dict[str, dict[str, int]] = {}
    package_test_files: dict[str, set[str]] = defaultdict(set)
    package_doc_files: dict[str, set[str]] = defaultdict(set)
    package_entrypoints: dict[str, set[str]] = defaultdict(set)
    for name, info, ev, verdict in rows:
        pkg = _top_package(name)
        stats = package_stats.setdefault(
            pkg, {"modules": 0, "raw": 0, "sloc": 0, "runtime": 0, "tested": 0, "documented": 0, "dead": 0}
        )
        stats["modules"] += 1
        stats["raw"] += info.raw
        stats["sloc"] += info.sloc
        stats["runtime"] += 1 if ev.runtime else 0
        stats["tested"] += 1 if ev.test else 0
        stats["documented"] += 1 if ev.docs else 0
        stats["dead"] += 1 if verdict == "dead" else 0
        package_test_files[pkg].update(ref.source for ref in ev.test)
        package_doc_files[pkg].update(ref.source for ref in ev.docs)
        package_entrypoints[pkg].update(ref.detail for ref in ev.entrypoint)

    # 50% deletion budget: which top-level packages would have to go.
    half_raw = total_raw / 2
    half_sloc = total_sloc / 2
    by_raw = sorted(package_stats.items(), key=lambda item: item[1]["raw"], reverse=True)
    cumulative = 0
    needed_for_half_raw: list[str] = []
    for pkg, stats in by_raw:
        if cumulative >= half_raw:
            break
        cumulative += stats["raw"]
        needed_for_half_raw.append(pkg)
    cumulative_sloc = 0
    needed_for_half_sloc: list[str] = []
    by_sloc = sorted(package_stats.items(), key=lambda item: item[1]["sloc"], reverse=True)
    for pkg, stats in by_sloc:
        if cumulative_sloc >= half_sloc:
            break
        cumulative_sloc += stats["sloc"]
        needed_for_half_sloc.append(pkg)

    summary = {
        "source_tree_sha256_16": tree_hash,
        "total_modules": len(modules),
        "total_raw": total_raw,
        "total_sloc": total_sloc,
        "verdict_counts": dict(sorted(counts.items())),
        "verdict_sloc": dict(sorted(sloc_by_class.items())),
        "verdict_raw": dict(sorted(raw_by_class.items())),
        "dead_modules": dead_names,
        "dead_sloc": dead_sloc,
        "dead_raw": dead_raw,
        "suspect_modules": suspect_names,
        "suspect_sloc": suspect_sloc,
        "suspect_raw": suspect_raw,
        "unreachable_modules": len(unreachable),
        "unreachable_sloc": sum(modules[n].sloc for n in unreachable),
        "unreachable_raw": sum(modules[n].raw for n in unreachable),
        "contracted_modules": len(contracted),
        "contracted_sloc": contracted_sloc,
        "tested_modules": len(tested),
        "documented_modules": len(documented),
        "half_raw": half_raw,
        "half_sloc": half_sloc,
        "needed_for_half_raw": needed_for_half_raw,
        "needed_for_half_sloc": needed_for_half_sloc,
        "packages": {
            pkg: {
                **stats,
                "test_files": len(package_test_files[pkg]),
                "doc_files": len(package_doc_files[pkg]),
                "entry_points": len(package_entrypoints[pkg]),
            }
            for pkg, stats in package_stats.items()
        },
        "unreachable": {
            name: {
                "path": str(modules[name].path.relative_to(REPO_ROOT)),
                "raw": modules[name].raw,
                "sloc": modules[name].sloc,
                "verdict": classify(evidence[name]),
                "test_import": sum(1 for ref in evidence[name].test if ref.detail == "import"),
                "test_string": sum(1 for ref in evidence[name].test if ref.detail == "string"),
                "docs_published": sum(1 for ref in evidence[name].docs if ref.detail == "published"),
                "docs_archive": sum(1 for ref in evidence[name].docs if ref.detail == "archive"),
                "example": len(evidence[name].example),
                "dynamic": len(evidence[name].dynamic),
                "registry": len(evidence[name].registry),
                "src_string": len(evidence[name].src_string),
            }
            for name in sorted(unreachable)
        },
        "registry_keys": {
            key: sorted({mod for mod, _line, _rel in defs}) for key, defs in sorted(registry_defs.items())
        },
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.modules:
        print(
            f"{'module':<46} {'raw':>5} {'sloc':>5}  {'verdict':<11}"
            f" {'src':>3} {'test':>4} {'docs':>4} {'ex':>3} {'dyn':>3} {'reg':>3} {'srcstr':>6}"
        )
        for name, info, ev, verdict in rows:
            print(
                f"{name:<46} {info.raw:>5} {info.sloc:>5}  {verdict:<11}"
                f" {src_importers.get(name, 0):>3} {len(ev.test):>4} {len(ev.docs):>4}"
                f" {len(ev.example):>3} {len(ev.dynamic):>3} {len(ev.registry):>3} {len(ev.src_string):>6}"
            )
        return 0
    if args.detail:
        for name in sorted(unreachable):
            info = modules[name]
            ev = evidence[name]
            print(f"\n## {name}  ({info.sloc} SLOC, {info.path.relative_to(REPO_ROOT)})")
            print(f"   verdict: {classify(ev)}")
            for label, refs in (
                ("src imports from outside the module", ev.runtime),
                ("tests", ev.test),
                ("docs", ev.docs),
                ("examples/scripts/configs", ev.example),
                ("dynamic", ev.dynamic),
                ("registry", ev.registry),
                ("src docstrings/paths", ev.src_string),
            ):
                if isinstance(refs, bool):
                    continue
                for ref in refs[:10]:
                    detail = f"  [{ref.detail}]" if ref.detail else ""
                    print(f"   {label}: {ref.source}:{ref.lineno}{detail}")
                if len(refs) > 10:
                    print(f"   {label}: ... {len(refs) - 10} more")
        return 0

    print("=" * 78)
    print("src/llm static dead-code audit")
    print("=" * 78)
    print(f"source tree hash: {tree_hash}  (sha256[:16] of sorted module names + file bytes)")
    print(f"source modules : {_fmt(len(modules))}")
    print(f"raw lines      : {_fmt(total_raw)}  (all physical lines)")
    print(f"SLOC           : {_fmt(total_sloc)}  (non-blank, non-comment-only; docstrings count)")
    print()
    print("Reference evidence (a module counts once per category):")
    print(
        f"  runtime-reachable (static import graph from llm/__init__, llm/__main__, entry points) : {_fmt(counts['runtime'])} modules / {_fmt(sloc_by_class['runtime'])} SLOC"
    )
    print(
        f"  entrypoint-only                                                                        : {_fmt(counts['entrypoint'])} modules / {_fmt(sloc_by_class['entrypoint'])} SLOC"
    )
    print(
        f"  test+docs (not runtime-reachable)                                                      : {_fmt(counts['test+docs'])} modules / {_fmt(sloc_by_class['test+docs'])} SLOC"
    )
    print(
        f"  test+archive-docs only                                                                 : {_fmt(counts['test+archive'])} modules"
    )
    print(
        f"  test-only (no docs)                                                                    : {_fmt(counts['test-only'])} modules"
    )
    print(
        f"  documented only                                                                        : {_fmt(counts['docs-only'])} modules"
    )
    print(
        f"  archive-docs only                                                                      : {_fmt(counts['archive-only'])} modules"
    )
    print(
        f"  examples/scripts/configs only                                                          : {_fmt(counts['example-only'])} modules"
    )
    print(
        f"  dynamic-only                                                                           : {_fmt(counts['dynamic-only'])} modules"
    )
    print(
        f"  registry-key-only                                                                      : {_fmt(counts['registry-only'])} modules"
    )
    print(
        f"  NO EVIDENCE (dead candidates)                                                          : {_fmt(counts['dead'])} modules / {_fmt(sloc_by_class['dead'])} SLOC"
    )
    print()
    print("Module verdicts (count / raw / SLOC):")
    for verdict in sorted(counts):
        print(
            f"  {verdict:<14} {counts[verdict]:>4} modules  {raw_by_class[verdict]:>7} raw  {sloc_by_class[verdict]:>7} SLOC"
        )
    print()

    print(
        "Unreachable modules (not reachable from a runtime root):"
        f" {_fmt(len(unreachable))} modules / {_fmt(summary['unreachable_raw'])} raw / {_fmt(summary['unreachable_sloc'])} SLOC"
    )
    if not unreachable:
        print("  (none)")
    for name in sorted(unreachable):
        info = modules[name]
        ev = evidence[name]
        verdict = classify(ev)
        bits = [
            f"test={len(ev.test)}",
            f"docs={len(ev.docs)}",
            f"example={len(ev.example)}",
            f"dynamic={len(ev.dynamic)}",
            f"registry={len(ev.registry)}",
            f"src-string={len(ev.src_string)}",
        ]
        print(f"  {verdict:<11} {info.sloc:>5} SLOC  {name:<42} {' '.join(bits)}")
        print(f"               {info.path.relative_to(REPO_ROOT)}")
    print()

    print("Dead components (zero evidence of any kind; safe-deletion candidates):")
    if not dead_components:
        print("  (none) -- every module is referenced by at least one of: runtime import,")
        print("  entry point, test, docs, examples/scripts, dynamic loading, registry key.")
    for comp in dead_components:
        print(f"  component: {', '.join(sorted(comp))}  ({sum(modules[n].sloc for n in comp)} SLOC)")
    print()
    print("Suspect components (only unreachable-source docstring/path references):")
    if not suspect_components:
        print("  (none)")
    for comp in suspect_components:
        print(f"  component: {', '.join(sorted(comp))}  ({sum(modules[n].sloc for n in comp)} SLOC)")
    print()

    print("Strong-contract coverage:")
    print(
        f"  modules with runtime/entrypoint/test/docs/example evidence : {_fmt(len(contracted))} / {_fmt(len(modules))}"
    )
    print(
        f"  SLOC under such a contract                                  : {_fmt(contracted_sloc)} / {_fmt(total_sloc)} ({contracted_sloc / total_sloc:.1%})"
    )
    print(f"  modules imported/named by tests                             : {_fmt(len(tested))} / {_fmt(len(modules))}")
    print(
        f"  modules named by docs                                       : {_fmt(len(documented))} / {_fmt(len(modules))}"
    )
    print()
    print("Definite dead code:")
    print(f"  modules: {_fmt(len(dead_names))}; raw: {_fmt(dead_raw)}; SLOC: {_fmt(dead_sloc)}")
    upper = dead_sloc / total_sloc if total_sloc else 0.0
    print(f"  provable safe-deletion upper bound: {upper:.2%} of SLOC ({dead_sloc} / {total_sloc})")
    print(f"  suspect (not provable dead): {_fmt(len(suspect_names))} modules / {_fmt(suspect_sloc)} SLOC")
    print()

    print("Per top-level subpackage (raw / SLOC / runtime / tested / documented / test-files / doc-files):")
    for pkg, stats in by_raw:
        print(
            f"  {pkg:<14} mods={stats['modules']:>3}  raw={stats['raw']:>6}  sloc={stats['sloc']:>6}"
            f"  runtime={stats['runtime']:>3}  tested={stats['tested']:>3}  docs={stats['documented']:>3}"
            f"  testfiles={len(package_test_files[pkg]):>3}  docfiles={len(package_doc_files[pkg]):>3}"
            f"  eps={len(package_entrypoints[pkg]):>2}"
        )
    print()
    print(f"50% budget: deleting {_fmt(int(half_raw))} raw lines (half of {_fmt(total_raw)}) requires at least:")
    print(f"  by raw lines : {', '.join(needed_for_half_raw)}")
    print(f"  by SLOC      : {', '.join(needed_for_half_sloc)}")
    print()
    print("Registry keys defined in source (key -> defining module[s]):")
    for key, defs in sorted(registry_defs.items()):
        def_modules = sorted({mod for mod, _line, _rel in defs})
        print(f"  {key:<16} {', '.join(def_modules)}")
    print()
    print("Re-run: uv run --frozen python scripts/dead_code_audit.py   (add --json for machine output)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
