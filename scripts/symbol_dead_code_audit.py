#!/usr/bin/env python3
"""AST audit of top-level symbol usage in ``src/llm``.

Finds module-level functions, classes and constants that are **not reachable
from any recorded contract** (runtime imports, ``__all__`` exports, entry
points, registry decorators, tests, docs, examples/scripts, or string/reflective
references), then prints them as deletion candidates.

Run from the repository root::

    uv run --frozen python scripts/symbol_dead_code_audit.py
    uv run --frozen python scripts/symbol_dead_code_audit.py --json
    uv run --frozen python scripts/symbol_dead_code_audit.py --detail
    uv run --frozen python scripts/symbol_dead_code_audit.py --modules

Exit code is always 0 (inventory, not a gate).  The audit is deliberately
conservative: any symbol that is public, exported, registered, documented,
mentioned by name in a test/doc string, or otherwise dynamically visible is
**not** reported as dead.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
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
ARCHIVE_DOC_DIRS = ("audits", "superpowers", "agents", "verification")
DOC_DIRECTIVE_RE = re.compile(r"^\s*:::\s+(llm(?:\.[A-Za-z_]\w*)+)\s*$", re.MULTILINE)
LLM_DOTTED_RE = re.compile(r"(?<![\w.])llm(?:\.[A-Za-z_]\w*)+")
BACKTICK_RE = re.compile(r"`([^`\n]+)`")

DOTTED_STRING_CHARS = re.compile(r"^[A-Za-z_][\w.]*$")


@dataclass(frozen=True)
class Target:
    module: str
    symbol: str


@dataclass
class Ref:
    source: str
    lineno: int
    detail: str = ""


@dataclass
class Symbol:
    module: str
    path: Path
    name: str
    kind: str  # function | class | constant | typealias
    lineno: int
    end_lineno: int
    raw: int
    sloc: int
    decorators: tuple[str, ...] = ()
    in_all: bool = False
    weak: list[Ref] = field(default_factory=list)  # strings / bare docs / reflection
    dynamic: list[Ref] = field(default_factory=list)
    reachable: bool = False
    verdict: str = "alive"

    @property
    def public(self) -> bool:
        return not self.name.startswith("_")

    @property
    def location(self) -> str:
        return f"{self.path.relative_to(REPO_ROOT)}:{self.lineno}-{self.end_lineno}"


@dataclass
class ModuleCtx:
    name: str
    path: Path
    is_package: bool
    symbols: dict[str, Symbol]
    imports: dict[str, tuple[str, str, str]]  # local -> (kind, module, symbol)
    edges: dict[str, set[Target]]
    top_roots: set[Target]
    all_names: list[str]
    weak_strings: list[tuple[str, int]]
    registry_roots: set[str]
    docstring_strings: list[tuple[str, int]]


def _count_sloc(lines: list[str]) -> int:
    return sum(1 for line in lines if line.strip() and not line.strip().startswith("#"))


def _module_name(path: Path) -> tuple[str, bool]:
    rel = path.relative_to(PKG_ROOT).with_suffix("")
    parts = list(rel.parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    name = "llm" + (("." + ".".join(parts)) if parts else "")
    return name, is_package


def discover_modules() -> dict[str, tuple[Path, bool, list[str], ast.Module]]:
    modules: dict[str, tuple[Path, bool, list[str], ast.Module]] = {}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name, is_package = _module_name(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            continue
        modules[name] = (path, is_package, lines, tree)
    return modules


def _package_of(name: str, is_package: bool) -> str:
    return name if is_package else name.rpartition(".")[0]


def _resolve_import_from(node: ast.ImportFrom, module_name: str, is_package: bool) -> str:
    base = _package_of(module_name, is_package) if node.level else ""
    for _ in range(node.level - 1):
        base = base.rpartition(".")[0] if "." in base else ""
    if node.module:
        base = f"{base}.{node.module}" if base else node.module
    return base


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _decorator_name(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _iter_decorators(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> list[str]:
    return [_decorator_name(dec) for dec in node.decorator_list]


def _is_registration_decorator(name: str) -> bool:
    """Decorators that hand the decorated object to a framework/registry.

    HTTP verbs cover FastAPI/Starlette routers; ``command``/``callback`` cover
    the Typer CLI. Decorating a symbol with one of these makes it reachable
    through a dispatcher whose table is built at import time, not through a
    static name reference.
    """
    return name.startswith("register_") or name in {
        "register",
        "command",
        "callback",
        "fixture",
        "exception_handler",
        "route",
        "api_route",
        "websocket",
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "head",
        "options",
        "on_event",
        "middleware",
    }


def _targets_from_dotted(
    dotted: str, known_modules: dict[str, object], symbols_by_module: dict[str, dict[str, Symbol]]
) -> list[Target]:
    """Resolve ``llm.a.b.c.Symbol`` to a top-level ``(module, symbol)`` reference."""
    parts = dotted.split(".")
    for cut in range(len(parts), 1, -1):
        module = ".".join(parts[:cut])
        if module not in known_modules:
            continue
        rest = parts[cut:]
        if not rest:
            return []
        module_symbols = symbols_by_module.get(module, {})
        if rest[0] in module_symbols:
            return [Target(module, rest[0])]
        # ``llm.x.Class.method``: the class itself is referenced.
        if len(rest) >= 2 and rest[0] in module_symbols:
            return [Target(module, rest[0])]
        return []
    return []


def _collect_all_names(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                names.extend(_string_sequence(node.value))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            names.extend(_string_sequence(node.value))
    return names


def _string_sequence(node: ast.expr) -> list[str]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [elt.value for elt in node.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _string_sequence(node.left) + _string_sequence(node.right)
    return []


def _span(start: int, end: int, lines: list[str]) -> tuple[int, int]:
    """Raw / SLOC line count for a symbol span (1-based inclusive)."""
    chunk = lines[start - 1 : end]
    return len(chunk), _count_sloc(chunk)


def _symbols_from_module(name: str, path: Path, lines: list[str], tree: ast.Module) -> dict[str, Symbol]:
    symbols: dict[str, Symbol] = {}
    all_names = set(_collect_all_names(tree))
    for node in tree.body:
        start = node.lineno
        end = node.end_lineno or node.lineno
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            for dec in node.decorator_list:
                start = min(start, dec.lineno)
            kind = "function" if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) else "class"
            raw, sloc = _span(start, end, lines)
            symbols[node.name] = Symbol(
                module=name,
                path=path,
                name=node.name,
                kind=kind,
                lineno=start,
                end_lineno=end,
                raw=raw,
                sloc=sloc,
                decorators=tuple(_iter_decorators(node)),
                in_all=node.name in all_names,
            )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    raw, sloc = _span(start, end, lines)
                    symbols[target.id] = Symbol(
                        module=name,
                        path=path,
                        name=target.id,
                        kind="constant",
                        lineno=start,
                        end_lineno=end,
                        raw=raw,
                        sloc=sloc,
                        in_all=target.id in all_names,
                    )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            raw, sloc = _span(start, end, lines)
            symbols[node.target.id] = Symbol(
                module=name,
                path=path,
                name=node.target.id,
                kind="constant",
                lineno=start,
                end_lineno=end,
                raw=raw,
                sloc=sloc,
                in_all=node.target.id in all_names,
            )
        elif isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            raw, sloc = _span(start, end, lines)
            symbols[node.name.id] = Symbol(
                module=name,
                path=path,
                name=node.name.id,
                kind="typealias",
                lineno=start,
                end_lineno=end,
                raw=raw,
                sloc=sloc,
                in_all=node.name.id in all_names,
            )
    return symbols


class _LocalCollector(ast.NodeVisitor):
    """Names bound in one function scope (nested defs/classes contribute only their name)."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.globals: set[str] = set()

    def visit_Global(self, node: ast.Global) -> None:
        self.globals.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.globals.update(node.names)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self.names.add(node.id)

    def visit_arg(self, node: ast.arg) -> None:
        self.names.add(node.arg)

    def visit_alias(self, node: ast.alias) -> None:
        self.names.add(node.asname or node.name.split(".")[0])

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)


def _function_locals(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> set[str]:
    collector = _LocalCollector()
    args = node.args
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
        collector.names.add(arg.arg)
    if args.vararg:
        collector.names.add(args.vararg.arg)
    if args.kwarg:
        collector.names.add(args.kwarg.arg)
    body = node.body if isinstance(node.body, list) else [node.body]
    for stmt in body:
        collector.visit(stmt)
    return collector.names - collector.globals


class RefWalker(ast.NodeVisitor):
    """Collect references made from one module-level owner (or module top level)."""

    def __init__(
        self,
        ctx: ModuleCtx,
        known_modules: dict[str, object],
        symbols_by_module: dict[str, dict[str, Symbol]],
        owner: str | None,
    ) -> None:
        self.ctx = ctx
        self.known_modules = known_modules
        self.symbols_by_module = symbols_by_module
        self.owner = owner
        self.locals: list[set[str]] = []
        self.local_imports: dict[str, tuple[str, str, str]] = {}
        self.hits: set[Target] = set()

    # -- helpers ---------------------------------------------------------
    def _add(self, target: Target) -> None:
        if self.owner is not None and target.symbol == self.owner and target.module == self.ctx.name:
            return
        self.hits.add(target)

    def _add_name(self, name: str, lineno: int) -> None:
        if any(name in scope for scope in reversed(self.locals)):
            return
        if name in self.local_imports:
            kind, mod, sym = self.local_imports[name]
            if kind == "symbol":
                self._add(Target(mod, sym))
            return
        if name in self.ctx.symbols:
            self._add(Target(self.ctx.name, name))
            return
        if name in self.ctx.imports:
            kind, mod, sym = self.ctx.imports[name]
            if kind == "symbol":
                self._add(Target(mod, sym))
            return
        del lineno

    def _resolve_attribute(self, value: ast.expr, attr: str) -> Target | None:
        chain: list[str] = [attr]
        node: ast.expr = value
        while isinstance(node, ast.Attribute):
            chain.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        chain.append(node.id)
        chain.reverse()
        root = chain[0]
        if any(root in scope for scope in self.locals):
            return None
        root_target = self.local_imports.get(root) or self.ctx.imports.get(root)
        if root_target:
            kind, mod, _sym = root_target
            if kind != "module":
                return None
            rest = chain[1:]
            if not rest:
                return None
            return Target(mod, rest[0])
        if root != "llm":
            return None
        targets = _targets_from_dotted(".".join(chain), self.known_modules, self.symbols_by_module)
        return targets[0] if targets else None

    # -- visitors --------------------------------------------------------
    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._add_name(node.id, node.lineno)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        target = self._resolve_attribute(node.value, node.attr)
        if target:
            self._add(target)
            # A dotted module path can carry a further symbol, e.g.
            # ``llm.core.x.Symbol.attr``; only the first symbol is tracked.
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            first, second = node.args[0], node.args[1]
            if isinstance(second, ast.Constant) and isinstance(second.value, str):
                targets = self._module_targets(first, second.value)
                for target in targets:
                    self._add(target)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "register" and node.args:
            # ``REGISTRY.register("name", Symbol, ...)``: the symbol arguments are
            # references, but the *registered string key* is handled globally.
            for arg in node.args[1:]:
                if isinstance(arg, ast.Name):
                    self._add_name(arg.id, arg.lineno)
        self.generic_visit(node)

    def _module_targets(self, first: ast.expr, attr: str) -> list[Target]:
        if isinstance(first, ast.Name) and first.id in self.ctx.imports:
            kind, mod, _sym = self.ctx.imports[first.id]
            if kind == "module":
                return [Target(mod, attr)]
        if isinstance(first, ast.Attribute):
            # ``getattr(llm.core.x, "name")``
            dotted = _attribute_dotted(first)
            if dotted:
                targets = _targets_from_dotted(f"{dotted}.{attr}", self.known_modules, self.symbols_by_module)
                return targets
        return []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            if alias.name in self.known_modules:
                self.local_imports[local] = ("module", alias.name, "")
            elif alias.asname:
                self.local_imports[local] = ("unknown", alias.name, "")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = _resolve_import_from(node, self.ctx.name, self.ctx.is_package)
        if not base:
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            candidate = f"{base}.{alias.name}"
            if candidate in self.known_modules:
                self.local_imports[local] = ("module", candidate, "")
                continue
            if alias.name in self.symbols_by_module.get(base, {}):
                self.local_imports[local] = ("symbol", base, alias.name)
                self._add(Target(base, alias.name))
                continue
            self.local_imports[local] = ("unknown", base, alias.name)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.locals.append(_function_locals(node))
        for dec in node.decorator_list:
            self.visit(dec)
        self.visit(node.args)
        for stmt in node.body:
            self.visit(stmt)
        self.locals.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.locals.append(_function_locals(node))
        self.visit(node.body)
        self.locals.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for stmt in node.body:
            self.visit(stmt)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.visit(node.iter)
        self.locals.append(set())
        for name in ast.walk(node.target):
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                self.locals[-1].add(name.id)
        for if_clause in node.ifs:
            self.visit(if_clause)
        self.locals.pop()

    def visit_Constant(self, node: ast.Constant) -> None:
        del node


def _attribute_dotted(node: ast.expr) -> str | None:
    chain: list[str] = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    chain.append(node.id)
    return ".".join(reversed(chain))


def _collect_module_imports(
    name: str,
    is_package: bool,
    tree: ast.Module,
    known_modules: dict[str, object],
    symbols_by_module: dict[str, dict[str, Symbol]],
) -> dict[str, tuple[str, str, str]]:
    imports: dict[str, tuple[str, str, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known_modules:
                    imports[alias.asname or alias.name.split(".")[0]] = ("module", alias.name, "")
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(node, name, is_package)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                candidate = f"{base}.{alias.name}"
                if candidate in known_modules:
                    imports[local] = ("module", candidate, "")
                elif alias.name in symbols_by_module.get(base, {}):
                    imports[local] = ("symbol", base, alias.name)
                else:
                    imports[local] = ("unknown", base, alias.name)
    return imports


def _collect_module_refs(
    name: str,
    is_package: bool,
    tree: ast.Module,
    known_modules: dict[str, object],
    symbols_by_module: dict[str, dict[str, Symbol]],
    imports: dict[str, tuple[str, str, str]],
    symbols: dict[str, Symbol],
) -> tuple[dict[str, set[Target]], set[Target], set[str], list[tuple[str, int]], list[tuple[str, int]]]:
    """Return (edges, top_roots, registry_roots, weak_strings, docstrings)."""
    edges: dict[str, set[Target]] = defaultdict(set)
    top_roots: set[Target] = set()
    registry_roots: set[str] = set()
    weak_strings: list[tuple[str, int]] = []
    docstrings: list[tuple[str, int]] = []

    def scan(node: ast.AST, owner: str | None) -> tuple[set[Target], list[tuple[str, int]]]:
        walker = RefWalker(
            ModuleCtx(name, Path("<memory>"), is_package, symbols, imports, {}, set(), [], [], set(), []),
            known_modules,
            symbols_by_module,
            owner,
        )
        walker.local_imports.update(imports)
        walker.visit(node)
        weak = [
            (sub.value, sub.lineno)
            for sub in ast.walk(node)
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
        ]
        return walker.hits, weak

    def docstrings_of(node: ast.AST) -> list[tuple[str, int]]:
        found: list[tuple[str, int]] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Module):
                doc = ast.get_docstring(sub, clean=False)
                if doc:
                    base_line = getattr(sub, "lineno", 1)
                    for offset, line in enumerate(doc.splitlines()):
                        if line.strip():
                            found.append((line, base_line + offset))
        return found

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            owner = node.name
            hits, weak = scan(node, owner)
            edges[owner].update(hits)
            weak_strings.extend(weak)
            docstrings.extend(docstrings_of(node))
            decorators = _iter_decorators(node)
            if any(_is_registration_decorator(dec) for dec in decorators):
                registry_roots.add(owner)
            continue
        if isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(node, name, is_package)
            for alias in node.names:
                if alias.name == "*":
                    for candidate in symbols_by_module.get(base, {}).values():
                        if candidate.public and not _is_dunder(candidate.name):
                            top_roots.add(Target(base, candidate.name))
                    continue
                candidate = f"{base}.{alias.name}"
                if candidate in known_modules:
                    continue  # importing a submodule: no symbol reference
                if alias.name in symbols_by_module.get(base, {}):
                    top_roots.add(Target(base, alias.name))
            continue
        if isinstance(node, ast.Import):
            # ``import llm.x`` binds the top-level package only; it does not
            # reference any symbol.
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            owner = None
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    owner = target.id
                    break
            hits, weak = scan(node, owner)
            if owner is not None:
                edges[owner].update(hits)
            else:
                top_roots.update(hits)
            weak_strings.extend(weak)
            docstrings.extend(docstrings_of(node))
            continue
        # Any other module-level statement executes on import: its references
        # are module-init roots.
        hits, weak = scan(node, None)
        top_roots.update(hits)
        weak_strings.extend(weak)
        docstrings.extend(docstrings_of(node))

    return edges, top_roots, registry_roots, weak_strings, docstrings


def _scan_python_references(
    path: Path,
    known_modules: dict[str, object],
    symbols_by_module: dict[str, dict[str, Symbol]],
    source_label: str,
) -> tuple[list[Target], list[tuple[str, int]], list[str]]:
    """Return strong symbol refs, weak string literals, and starred-import modules."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError, UnicodeDecodeError:
        return [], [], []
    strong: list[Target] = []
    weak: list[tuple[str, int]] = []
    star_modules: list[str] = []
    imports: dict[str, tuple[str, str, str]] = {}

    # Pass 1: collect import bindings so alias-qualified attribute access
    # (``import llm.x as m; m.Symbol``) resolves. A flat map is enough here:
    # shadowing can only add conservative (alive) evidence.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known_modules:
                    imports[alias.asname or alias.name.split(".")[0]] = ("module", alias.name, "")
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_import_from(node, source_label, False)
            for alias in node.names:
                if alias.name == "*":
                    star_modules.append(base)
                    continue
                local = alias.asname or alias.name
                candidate = f"{base}.{alias.name}"
                if candidate in known_modules:
                    imports[local] = ("module", candidate, "")
                elif alias.name in symbols_by_module.get(base, {}):
                    imports[local] = ("symbol", base, alias.name)
                    strong.append(Target(base, alias.name))

    def attribute_target(node: ast.Attribute) -> list[Target]:
        chain: list[str] = []
        value: ast.expr = node
        while isinstance(value, ast.Attribute):
            chain.append(value.attr)
            value = value.value
        if not isinstance(value, ast.Name):
            return []
        chain.append(value.id)
        chain.reverse()
        root = chain[0]
        binding = imports.get(root)
        if binding:
            kind, module, _symbol = binding
            if kind == "module" and len(chain) >= 2:
                candidate = symbols_by_module.get(module, {}).get(chain[1])
                if candidate:
                    return [Target(module, chain[1])]
            return []
        return _targets_from_dotted(".".join(chain), known_modules, symbols_by_module)

    # Pass 2: resolve attribute/string-reflective references.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            strong.extend(attribute_target(node))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2:
                second = node.args[1]
                if isinstance(second, ast.Constant) and isinstance(second.value, str):
                    first = node.args[0]
                    if isinstance(first, ast.Attribute):
                        strong.extend(
                            Target(target_ref.module, second.value)
                            for target_ref in attribute_target(first)
                            if second.value in symbols_by_module.get(target_ref.module, {})
                        )
                    elif isinstance(first, ast.Name):
                        binding = imports.get(first.id)
                        if binding and binding[0] == "module":
                            module = binding[1]
                            if second.value in symbols_by_module.get(module, {}):
                                strong.append(Target(module, second.value))
            elif isinstance(func, ast.Attribute) and func.attr in {"setattr", "patch"} and len(node.args) >= 2:
                target = node.args[0]
                value = node.args[1]
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    if isinstance(target, ast.Attribute):
                        strong.extend(
                            Target(target_ref.module, value.value)
                            for target_ref in attribute_target(target)
                            if value.value in symbols_by_module.get(target_ref.module, {})
                        )
                    elif isinstance(target, ast.Name):
                        binding = imports.get(target.id)
                        if binding and binding[0] == "module":
                            module = binding[1]
                            if value.value in symbols_by_module.get(module, {}):
                                strong.append(Target(module, value.value))
                    elif isinstance(target, ast.Constant) and isinstance(target.value, str):
                        # monkeypatch.setattr("llm.mod.name", ...)
                        strong.extend(_targets_from_dotted(target.value, known_modules, symbols_by_module))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            weak.append((node.value, node.lineno))
    return strong, weak, star_modules


def _scan_text_references(
    path: Path,
    known_modules: dict[str, object],
    symbols_by_module: dict[str, dict[str, Symbol]],
) -> tuple[list[Target], list[str]]:
    """Return strong symbol refs and bare backticked identifiers from a text file."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError, OSError:
        return [], []
    strong: list[Target] = []
    bare: list[str] = []
    for match in DOC_DIRECTIVE_RE.finditer(text):
        module = match.group(1)
        if module in symbols_by_module:
            strong.extend(
                Target(module, symbol.name)
                for symbol in symbols_by_module[module].values()
                if symbol.public and not _is_dunder(symbol.name)
            )
    for match in LLM_DOTTED_RE.finditer(text):
        strong.extend(_targets_from_dotted(match.group(0), known_modules, symbols_by_module))
    for match in BACKTICK_RE.finditer(text):
        token = match.group(1).strip()
        if not token or " " in token:
            continue
        if DOTTED_STRING_CHARS.match(token) and token.startswith("llm."):
            strong.extend(_targets_from_dotted(token, known_modules, symbols_by_module))
        elif DOTTED_STRING_CHARS.match(token):
            bare.append(token)
    return strong, bare


def load_entry_point_targets(
    known_modules: dict[str, object], symbols_by_module: dict[str, dict[str, Symbol]]
) -> list[Target]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data.get("project", {})
    targets: list[Target] = []
    records = list(project.get("entry-points", {}).items()) + list(project.get("scripts", {}).items())
    for _group, entries in records:
        for name, target in entries.items() if isinstance(entries, dict) else []:
            module, _, attr = target.partition(":")
            module = module.strip()
            attr = attr.strip()
            if module not in known_modules or not attr:
                continue
            first = attr.split(".")[0]
            if first in symbols_by_module.get(module, {}):
                targets.append(Target(module, first))
            del name
    return targets


def _iter_python_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _source_hash(modules: dict[str, tuple[Path, bool, list[str], ast.Module]]) -> str:
    digest = hashlib.sha256()
    for name in sorted(modules):
        digest.update(name.encode())
        digest.update(modules[name][0].read_bytes())
    return digest.hexdigest()[:16]


def _symbol_json(symbol: Symbol, src_incoming: int = 0) -> dict[str, object]:
    return {
        "module": symbol.module,
        "name": symbol.name,
        "kind": symbol.kind,
        "loc": symbol.location,
        "lineno": symbol.lineno,
        "end_lineno": symbol.end_lineno,
        "raw": symbol.raw,
        "sloc": symbol.sloc,
        "public": symbol.public,
        "decorators": list(symbol.decorators),
        "weak": [{"source": ref.source, "line": ref.lineno, "detail": ref.detail} for ref in symbol.weak[:5]],
        "weak_count": len(symbol.weak),
        "src_incoming_refs": src_incoming,
        "in_all": symbol.in_all,
        "dynamic": [ref.detail for ref in symbol.dynamic],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine-readable summary")
    parser.add_argument("--detail", action="store_true", help="per-symbol evidence for dead/suspect symbols")
    parser.add_argument("--modules", action="store_true", help="counts grouped by module")
    parser.add_argument("--top", type=int, default=0, help="limit the suspects shown by --detail to the N largest")
    args = parser.parse_args(argv)

    raw_modules = discover_modules()
    known_modules: dict[str, object] = dict(raw_modules)
    symbols_by_module: dict[str, dict[str, Symbol]] = {}
    module_lines: dict[str, list[str]] = {}
    module_trees: dict[str, ast.Module] = {}
    for name, (_path, _is_pkg, lines, tree) in raw_modules.items():
        module_lines[name] = lines
        module_trees[name] = tree
        symbols_by_module[name] = _symbols_from_module(name, _path, lines, tree)

    total_raw = sum(len(lines) for lines in module_lines.values())
    total_sloc = sum(_count_sloc(lines) for lines in module_lines.values())

    # Per-module structure + edges.
    contexts: dict[str, ModuleCtx] = {}
    for name, (path, is_package, _lines, tree) in raw_modules.items():
        symbols = symbols_by_module[name]
        imports = _collect_module_imports(name, is_package, tree, known_modules, symbols_by_module)
        edges, top_roots, registry_roots, weak_strings, docstrings = _collect_module_refs(
            name, is_package, tree, known_modules, symbols_by_module, imports, symbols
        )
        contexts[name] = ModuleCtx(
            name=name,
            path=path,
            is_package=is_package,
            symbols=symbols,
            imports=imports,
            edges=edges,
            top_roots=top_roots,
            all_names=[s.name for s in symbols.values() if s.in_all],
            weak_strings=weak_strings,
            registry_roots=registry_roots,
            docstring_strings=docstrings,
        )

    roots: set[Target] = set()
    for ctx in contexts.values():
        roots.update(ctx.top_roots)
        for name in ctx.registry_roots:
            roots.add(Target(ctx.name, name))
        for name in ctx.all_names:
            roots.add(Target(ctx.name, name))
        if "__all__" in ctx.symbols:
            # ``__all__`` is the module's declared export surface: reading it is
            # a public-API contract even when only tests/docs do so.
            roots.add(Target(ctx.name, "__all__"))
    roots.update(load_entry_point_targets(known_modules, symbols_by_module))

    # External strong references.
    external_strong: list[Target] = []
    external_weak: list[tuple[str, int, str]] = []  # text, line, source
    star_modules: set[str] = set()
    for path in _iter_python_files(TESTS_ROOT):
        strong, weak, stars = _scan_python_references(path, known_modules, symbols_by_module, path.stem)
        external_strong.extend(strong)
        external_weak.extend((text, line, str(path.relative_to(REPO_ROOT))) for text, line in weak)
        star_modules.update(stars)
    for root_dir in (EXAMPLES_ROOT, SCRIPTS_ROOT, GITHUB_ROOT):
        for path in _iter_python_files(root_dir):
            strong, weak, stars = _scan_python_references(path, known_modules, symbols_by_module, path.stem)
            external_strong.extend(strong)
            external_weak.extend((text, line, str(path.relative_to(REPO_ROOT))) for text, line in weak)
            star_modules.update(stars)

    doc_files = sorted(DOCS_ROOT.rglob("*.md")) if DOCS_ROOT.exists() else []
    doc_files += [REPO_ROOT / name for name in TOP_LEVEL_DOCS if (REPO_ROOT / name).exists()]
    bare_doc: list[tuple[str, str]] = []  # token, source
    archive_weak: list[tuple[Target, str]] = []
    for path in doc_files:
        # Never let this audit's own report become evidence for (or against)
        # the symbols it reports on: the measurement must be independent of
        # its output.
        if path.name == "symbol-dead-code.md":
            continue
        strong, bare = _scan_text_references(path, known_modules, symbols_by_module)
        rel = str(path.relative_to(REPO_ROOT))
        tier = "archive" if any(part in ARCHIVE_DOC_DIRS for part in path.parts) else "published"
        if tier == "published":
            external_strong.extend(strong)
        else:
            # Historical/agent/verification docs are not part of the rendered
            # docs site: their mentions are weak evidence, never a contract root.
            archive_weak.extend((target, rel) for target in strong)
        bare_doc.extend((token, f"{rel} [{tier}]") for token in bare)

    for target in external_strong:
        roots.add(target)
    for module in star_modules:
        for symbol in symbols_by_module.get(module, {}).values():
            if symbol.public and not _is_dunder(symbol.name):
                roots.add(Target(module, symbol.name))

    # Weak evidence: strings (src/tests/docs) and bare doc identifiers.
    name_to_symbols: dict[str, list[Target]] = defaultdict(list)
    for module, symbols in symbols_by_module.items():
        for symbol in symbols.values():
            name_to_symbols[symbol.name].append(Target(module, symbol.name))

    def add_weak(text: str, source: str, lineno: int, detail: str) -> None:
        resolved = _targets_from_dotted(text, known_modules, symbols_by_module)
        if resolved:
            for target in resolved:
                symbol = symbols_by_module.get(target.module, {}).get(target.symbol)
                if symbol:
                    symbol.weak.append(Ref(source, lineno, detail))
            return
        if text in name_to_symbols:
            for target in name_to_symbols[text]:
                symbol = symbols_by_module.get(target.module, {}).get(target.symbol)
                if symbol:
                    symbol.weak.append(Ref(source, lineno, detail))

    for ctx in contexts.values():
        for text, lineno in ctx.weak_strings:
            if len(text) >= 3:
                add_weak(text, f"src/llm/{ctx.name.removeprefix('llm.').replace('.', '/')}.py", lineno, "src string")
        for text, lineno in ctx.docstring_strings:
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text):
                add_weak(token, f"src/llm/{ctx.name.removeprefix('llm.').replace('.', '/')}.py", lineno, "docstring")
    for text, lineno, source in external_weak:
        if len(text) >= 3:
            add_weak(text, source, lineno, "string")
    for token, source in bare_doc:
        for candidate in _bare_doc_symbols(token, known_modules, symbols_by_module):
            symbol = symbols_by_module.get(candidate.module, {}).get(candidate.symbol)
            if symbol:
                symbol.weak.append(Ref(source, 0, "docs bare mention"))
    for target, source in archive_weak:
        symbol = symbols_by_module.get(target.module, {}).get(target.symbol)
        if symbol:
            symbol.weak.append(Ref(source, 0, "archive docs mention"))

    # Third-party dynamic discovery: the safe-globals allowlist walks whole
    # packages and keeps every ``nn.Module`` subclass found in ``vars(module)``.
    walked = ("llm.core", "llm.models", "llm.quantization", "llm.multimodal")
    for module, symbols in symbols_by_module.items():
        if not any(module == p or module.startswith(p + ".") for p in walked):
            continue
        for symbol in symbols.values():
            if symbol.kind != "class":
                continue
            tree = module_trees[module]
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == symbol.name:
                    base_names = {_decorator_name(base) for base in node.bases}
                    if base_names & {"Module", "nn.Module"} or any("Module" in b for b in base_names):
                        symbol.dynamic.append(
                            Ref(
                                "src/llm/utils/serialization.py",
                                31,
                                "vars(module) nn.Module discovery (safe-globals allowlist)",
                            )
                        )

    # Reachability from roots.
    reachable: set[Target] = set()
    stack = list(roots)
    while stack:
        current = stack.pop()
        if current in reachable:
            continue
        reachable.add(current)
        ctx = contexts.get(current.module)
        if ctx is None:
            continue
        stack.extend(ctx.edges.get(current.symbol, ()))

    incoming: dict[Target, int] = defaultdict(int)
    for ctx in contexts.values():
        for targets in ctx.edges.values():
            for target in targets:
                incoming[target] += 1

    dead: list[Symbol] = []
    suspects: list[Symbol] = []
    alive = 0
    for module, symbols in symbols_by_module.items():
        for symbol in symbols.values():
            target = Target(module, symbol.name)
            if target in reachable:
                symbol.reachable = True
                symbol.verdict = "alive"
                alive += 1
                continue
            if symbol.weak or symbol.dynamic or symbol.public or symbol.in_all:
                symbol.verdict = "suspect"
                suspects.append(symbol)
            else:
                symbol.verdict = "dead"
                dead.append(symbol)

    dead.sort(key=lambda s: (-s.sloc, s.module, s.name))
    suspects.sort(key=lambda s: (-s.sloc, s.module, s.name))
    total_symbols = sum(len(s) for s in symbols_by_module.values())
    dead_sloc = sum(s.sloc for s in dead)
    dead_raw = sum(s.raw for s in dead)
    suspect_sloc = sum(s.sloc for s in suspects)
    public_symbols = sum(1 for symbols in symbols_by_module.values() for s in symbols.values() if s.public)
    private_symbols = total_symbols - public_symbols

    summary = {
        "source_tree_hash": _source_hash(raw_modules),
        "modules": len(raw_modules),
        "src_raw": total_raw,
        "src_sloc": total_sloc,
        "symbols": total_symbols,
        "symbols_by_kind": dict(
            sorted(
                {
                    kind: sum(1 for symbols in symbols_by_module.values() for s in symbols.values() if s.kind == kind)
                    for kind in ("function", "class", "constant", "typealias")
                }.items()
            )
        ),
        "alive": alive,
        "dead": len(dead),
        "suspect": len(suspects),
        "public_symbols": public_symbols,
        "private_symbols": private_symbols,
        "dead_raw": dead_raw,
        "dead_sloc": dead_sloc,
        "dead_sloc_pct": (dead_sloc / total_sloc) if total_sloc else 0.0,
        "suspect_sloc": suspect_sloc,
        "dead_symbols": [_symbol_json(s, incoming.get(Target(s.module, s.name), 0)) for s in dead],
        "suspect_symbols": [_symbol_json(s, incoming.get(Target(s.module, s.name), 0)) for s in suspects],
    }

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.modules:
        for module in sorted(symbols_by_module):
            symbols = symbols_by_module[module]
            dead_n = sum(1 for s in symbols.values() if s.verdict == "dead")
            suspect_n = sum(1 for s in symbols.values() if s.verdict == "suspect")
            if dead_n or suspect_n:
                print(f"{module:<46} symbols={len(symbols):>3} dead={dead_n:>2} suspect={suspect_n:>2}")
        return 0

    if args.detail:
        shown_suspects = suspects[: args.top] if args.top else suspects
        for symbol in dead + shown_suspects:
            print(f"\n## [{symbol.verdict}] {symbol.module}.{symbol.name}  ({symbol.kind}, {symbol.sloc} SLOC)")
            print(f"   {symbol.location}")
            print(
                f"   evidence: src-incoming-refs={incoming.get(Target(symbol.module, symbol.name), 0)}, "
                f"in __all__={symbol.in_all}, weak={len(symbol.weak)}, dynamic={len(symbol.dynamic)}"
            )
            if symbol.decorators:
                print(f"   decorators: {', '.join(symbol.decorators)}")
            if symbol.weak:
                print(f"   weak refs: {len(symbol.weak)}")
                for ref in symbol.weak[:5]:
                    print(f"     - {ref.source}:{ref.lineno} {ref.detail}")
            if symbol.dynamic:
                print(f"   dynamic: {symbol.dynamic[0].detail}")
        return 0

    print("=" * 78)
    print("src/llm top-level symbol audit")
    print("=" * 78)
    print(f"source tree hash: {summary['source_tree_hash']}")
    print(f"modules         : {len(raw_modules)}")
    print(f"src raw / SLOC  : {total_raw:,} / {total_sloc:,}")
    print(f"top-level symbols: {total_symbols:,} {summary['symbols_by_kind']}")
    print(f"  public/private : {public_symbols:,} / {private_symbols:,}")
    print(f"  alive         : {alive:,}")
    print(
        f"  dead          : {len(dead):,}   ({dead_raw:,} raw / {dead_sloc:,} SLOC = {dead_sloc / total_sloc:.3%} of src SLOC)"
    )
    print(f"  suspect       : {len(suspects):,} ({suspect_sloc:,} SLOC; weak/public/dynamic evidence)")
    print()
    print("Dead symbols (no reachable contract; private, no string/doc/dynamic mention):")
    if not dead:
        print("  (none)")
    for symbol in dead:
        print(f"  {symbol.sloc:>4} SLOC  {symbol.module}.{symbol.name:<38} {symbol.kind:<9} {symbol.location}")
    if suspects:
        print()
        print(f"Suspect symbols (NOT safe to delete; {len(suspects)} total):")
        for symbol in suspects[:20]:
            reason = "public" if symbol.public else ("weak-ref" if symbol.weak else "dynamic")
            print(f"  {symbol.sloc:>4} SLOC  {symbol.module}.{symbol.name:<38} {reason:<9} {symbol.location}")
        if len(suspects) > 20:
            print(f"  ... {len(suspects) - 20} more (run --detail)")
    print()
    print("Re-run: uv run --frozen python scripts/symbol_dead_code_audit.py [--json|--detail|--modules|--top N]")
    return 0


def _bare_doc_symbols(
    token: str, known_modules: dict[str, object], symbols_by_module: dict[str, dict[str, Symbol]]
) -> list[Target]:
    """Map a bare backticked name (or ``Class.member``) in docs to defined symbols."""
    del known_modules
    if "." in token:
        head = token.split(".")[0]
        return [
            Target(module, head)
            for module, symbols in symbols_by_module.items()
            if head in symbols and symbols[head].public
        ]
    if len(token) < 4 and not token.startswith("_"):
        return []
    return [
        Target(module, token)
        for module, symbols in symbols_by_module.items()
        if token in symbols and symbols[token].public
    ]


if __name__ == "__main__":
    raise SystemExit(main())
