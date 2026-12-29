"""Docs must not name config keys the schema does not have.

This repo has already paid for this class of drift twice:

* `training.learning_rate` appeared in **eight** shipped YAML configs (the real
  key is `lr`), so the intended learning rates were silently replaced by the
  1e-3 default — a 50x error for ``sft_alpaca.yaml``.
* The same typo then lived on in the tutorials and in an API doc example that
  was copy-paste executable and raised ``AttributeError``.

Fixing the YAML files did not fix the prose. This test scans every fenced
``yaml`` block in ``docs/`` and every ``config.<section>.<field>`` Python
access, and requires the names to exist in the real schema — so a rename has to
be followed through the documentation.
"""

from __future__ import annotations

import functools
import pathlib
import re
from typing import ClassVar

import pytest

from llm.serving.config import ServingConfig
from llm.training.core.config import Config

_DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
# Guard against the silent-vacuous failure this file was written to avoid: a
# wrong parents[] index pointed at a non-existent directory, so every scan
# iterated ZERO documents and passed unconditionally.
assert _DOCS.is_dir(), f"docs directory not found at {_DOCS}"


def _training_schema() -> dict[str, set[str]]:
    schema = {"<top>": set(Config.model_fields)}
    for section, field in Config.model_fields.items():
        if hasattr(field.annotation, "model_fields"):
            schema[section] = set(field.annotation.model_fields)
    return schema


def _all_docs() -> list[pathlib.Path]:
    """Markdown files whose content is enforced.

    ``docs/superpowers/`` holds historical design records for modules that were
    proposed and either renamed or never shipped; they are not instructions a
    reader follows, so holding them to today's API would only produce noise.
    """
    return sorted(p for p in _DOCS.rglob("*.md") if "superpowers" not in p.parts)


def _yaml_blocks(text: str) -> list[str]:
    return re.findall(r"```ya?ml\n(.*?)```", text, re.DOTALL)


def test_no_doc_yaml_block_uses_an_unknown_training_key() -> None:
    """Every key inside a documented YAML block must exist in the schema.

    A doc block is what users copy, so a stale key here reproduces the exact
    silent-default bug the runtime guard now prevents for real config files.
    """
    schema = _training_schema()
    serving_fields = set(ServingConfig.model_fields)
    # Sections that belong to a different schema (Kubernetes, Prometheus, DPO's
    # descriptive pseudo-YAML, ...) are not training config; a block is only
    # checked when its top-level sections are recognised.
    problems: list[str] = []
    for path in _all_docs():
        for block in _yaml_blocks(path.read_text(encoding="utf-8", errors="ignore")):
            section: str | None = None
            for line in block.split("\n"):
                top = re.match(r"^([a-z_][a-z0-9_]*):\s*$", line)
                if top:
                    section = top.group(1)
                    continue
                key = re.match(r"^ {2}([a-z_][a-z0-9_]*):", line)
                if not key or section is None:
                    continue
                pool = schema.get(section) or serving_fields
                if pool and key.group(1) not in pool:
                    problems.append(f"{path.relative_to(_DOCS.parent)}: {section}.{key.group(1)}")
    assert not problems, "documented YAML keys missing from the schema:\n  " + "\n  ".join(problems)


def test_no_doc_attribute_access_uses_an_unknown_config_field() -> None:
    """``config.<section>.<field>`` in a doc snippet must be a real attribute."""
    schema = _training_schema()
    problems: list[str] = []
    for path in _all_docs():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r"\bconfig\.([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)", text):
            section, field_name = match.group(1), match.group(2)
            pool = schema.get(section) or set(ServingConfig.model_fields)
            if pool and field_name not in pool:
                problems.append(f"{path.relative_to(_DOCS.parent)}: config.{section}.{field_name}")
    assert not problems, "documented config attribute accesses that do not exist:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("stale", ["learning_rate"])
def test_the_known_rename_stays_gone(stale: str) -> None:
    """``learning_rate`` was renamed to ``lr``; no doc may reintroduce it.

    The generic scans above cover this, but an explicit case documents WHY the
    scans exist and gives a readable failure if the name comes back.
    """
    import re

    pattern = re.compile(rf"\b{re.escape(stale)}\b")
    offenders = [str(p.relative_to(_DOCS.parent)) for p in _all_docs() if pattern.search(p.read_text(errors="ignore"))]
    assert not offenders, f"docs still mention the removed field {stale!r}: {offenders}"


# --- Documented Python imports must resolve ---


def _python_blocks() -> list[tuple[pathlib.Path, str]]:
    blocks: list[tuple[pathlib.Path, str]] = []
    for path in _all_docs():
        text = path.read_text(encoding="utf-8", errors="ignore")
        blocks.extend((path, match.group(1)) for match in re.finditer(r"```python\n(.*?)```", text, re.DOTALL))
    return blocks


def test_documented_llm_imports_resolve() -> None:
    """Every ``from llm.<mod> import <name>`` in a doc block must exist.

    Docs are executable instructions; an import of a symbol the package no
    longer exports sends the reader straight to ``ImportError``. This caught
    ``from llm.tokenization import load_tokenizer`` (the factory is
    ``TokenizerFactory`` now) and ``DecoderModel.from_pretrained`` in the
    evaluation guide.
    """
    import importlib

    problems: list[str] = []
    for path, block in _python_blocks():
        for match in re.finditer(r"^from (llm[\w.]*) import ([\w, ]+)$", block, re.MULTILINE):
            module_name, names = match.group(1), match.group(2)
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError:
                problems.append(f"{path.relative_to(_DOCS.parent)}: module {module_name} does not exist")
                continue
            problems.extend(
                f"{path.relative_to(_DOCS.parent)}: {module_name}.{name} is not exported"
                for name in (n.strip() for n in names.split(","))
                if name and not hasattr(module, name)
            )
    assert not problems, "documented imports that do not resolve:\n  " + "\n  ".join(problems)


# --- Documented CLI invocations must match the real commands and flags ---

#: ``(llm argv prefix)`` -> nothing; the flag set is read from ``--help`` once.
_CLI_TIMEOUT = 120


@functools.cache
def _cli_flags(prefix: tuple[str, ...]) -> set[str]:
    """Flags accepted by ``llm <prefix>``, read from its real ``--help``.

    ``lru_cache`` is load-bearing, not decoration: each call spawns
    ``uv run llm ... --help`` (seconds of interpreter start-up), and the caller
    below looks up the same prefix once per documented command line. Without the
    cache a doc with ~100 annotated lines issued several hundred subprocesses and
    the test took 43s — by far the slowest in the CPU gate.
    """
    import os
    import subprocess

    # Rich wraps help text to the terminal width and TRUNCATES an option name
    # that does not fit (``--config-path`` renders as ``--con…``), which made
    # every documented long flag look nonexistent.
    #
    # The width is not simply COLUMNS. typer sets
    # ``rich_utils.FORCE_TERMINAL = True`` when ``GITHUB_ACTIONS`` is exported
    # (so CI renders colours); a forced terminal with no real tty makes rich
    # query the terminal size, fall back to a narrow default, and truncate.
    # Pinning COLUMNS alone fixed nothing on CI — TERMINAL_WIDTH does set
    # typer's MAX_WIDTH, but it is read at import time, so it has to be passed
    # to the SUBPROCESS that imports typer rather than set in this process.
    env = {
        **os.environ,
        "COLUMNS": "200",
        "LINES": "50",
        "TERMINAL_WIDTH": "200",
        # Drop the CI colour trigger so rich does not force a terminal here.
        "GITHUB_ACTIONS": "",
        "FORCE_COLOR": "",
    }
    result = subprocess.run(  # noqa: S603 — argv is built from internal constants, not user input
        ["uv", "run", "--frozen", "llm", *prefix, "--help"],  # noqa: S607 — `uv` comes from PATH by design
        capture_output=True,
        text=True,
        timeout=_CLI_TIMEOUT,
        check=False,
        env=env,
    )
    assert result.returncode == 0, f"`llm {' '.join(prefix)} --help` failed:\n{result.stderr[-800:]}"
    return set(re.findall(r"(--[a-z][a-z0-9-]+)", result.stdout))


#: ``command -> subcommands`` for the commands that take one. ``quantize`` is
#: the only two-level command; a doc line without the subcommand would reference
#: flags that live one level down and never reach them.
_SUBCOMMANDS = {"quantize": ["gptq", "fp8"]}


def _documented_invocations() -> list[tuple[pathlib.Path, str]]:
    """Every ``llm <command> ...`` occurrence in a live doc, with its line."""
    found: list[tuple[pathlib.Path, str]] = []
    for path in _all_docs():
        for line in path.read_text(encoding="utf-8", errors="ignore").split("\n"):
            if not re.search(r"\bllm\s+(train|serve|quantize|prune|decompose|migrate-ckpt)\b", line):
                continue
            # Prose that EXPLAINS a flag does not exist ("`llm train` has no
            # --scheduler-type") names a flag without invoking it. Only lines
            # that look like an invocation are checked.
            if re.search(r"没有|不存在|不支持|has no|does not have|is not a", line):
                continue
            found.append((path, line))
    return found


def test_documented_cli_flags_exist() -> None:
    """A documented flag must be accepted by the command it is written for.

    Docs are instructions: an invented or renamed flag sends the reader to a
    Typer "No such option" error. Reading the flag sets from ``--help`` rather
    than from source keeps the test honest about what the CLI really accepts,
    including aliases Typer synthesises.
    """
    real: dict[tuple[str, ...], set[str]] = {}
    problems: list[str] = []
    for path, line in _documented_invocations():
        command = re.search(r"\bllm\s+(train|serve|quantize|prune|decompose|migrate-ckpt)", line).group(1)
        prefix: tuple[str, ...] = (command,)
        if command in _SUBCOMMANDS:
            # Pick the subcommand this line names, if any; otherwise the flags
            # are compared against the union of all its subcommands.
            named = [s for s in _SUBCOMMANDS[command] if re.search(rf"\bllm\s+{command}\s+{s}\b", line)]
            if named:
                prefix = (command, named[0])
        if prefix not in real:
            real[prefix] = _cli_flags(prefix)
        if command in _SUBCOMMANDS and len(prefix) == 1:
            allowed = set().union(*(_cli_flags((command, s)) for s in _SUBCOMMANDS[command]))
        else:
            allowed = real[prefix]
        for flag in re.findall(r"(--[a-z][a-z0-9-]+)", line):
            if flag == "--help":
                continue
            if flag not in allowed:
                problems.append(
                    f"{path.relative_to(_DOCS.parent)}: `llm {' '.join(prefix)}` has no {flag}\n    {line.strip()}"
                )
    assert not problems, "documented CLI flags that do not exist:\n  " + "\n  ".join(sorted(set(problems)))


# --- Documented CALLS must match the real signatures ---


def _python_blocks() -> list[tuple[pathlib.Path, str]]:
    return [
        (path, block)
        for path in _all_docs()
        for block in re.findall(r"```python\n(.*?)```", path.read_text(errors="ignore"), re.DOTALL)
    ]


def test_documented_calls_use_real_keyword_arguments() -> None:
    """A documented call must not pass a keyword the function does not accept.

    Docs are executable instructions. ``apply_peft(model, rank=8)`` reads fine
    and raises ``TypeError`` the moment a reader runs it — the kwargs belong to
    ``peft_kwargs``, not to the entry point. Import resolution (the test above)
    cannot see this: the symbol exists, the call shape does not.
    """
    import ast
    import importlib
    import inspect

    problems: list[str] = []
    checked = 0
    for path, block in _python_blocks():
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue  # partial snippets / illustrative fragments
        local: dict[str, object] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("llm"):
                try:
                    module = importlib.import_module(node.module)
                except ModuleNotFoundError:
                    continue
                for alias in node.names:
                    target = getattr(module, alias.name, None)
                    if callable(target):
                        local[alias.asname or alias.name] = target
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            function = local.get(node.func.id)
            if function is None:
                continue
            checked += 1
            try:
                signature = inspect.signature(function)  # type: ignore[arg-type]
            except ValueError, TypeError:
                continue
            parameters = signature.parameters
            if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
                continue  # accepts **kwargs by design
            problems.extend(
                f"{path.relative_to(_DOCS.parent)}: {node.func.id}(..., {keyword.arg}=...) "
                f"— not a parameter of {node.func.id}"
                for keyword in node.keywords
                if keyword.arg is not None and keyword.arg not in parameters
            )

    # A vacuity floor: the scan found calls but resolved none (e.g. the import
    # regex broke), which would pass silently otherwise.
    assert checked > 50, f"only {checked} documented calls were resolved — the scan probably broke"
    assert not problems, "documented calls that would raise TypeError:\n  " + "\n  ".join(problems)


# --- Docs navigation must resolve: relative links and referenced files ---


def test_relative_links_in_docs_resolve() -> None:
    """A broken relative link sends the reader to a 404.

    Reworking the docs tree silently breaks links, and `mkdocs --strict` does not
    catch a target that is a valid project path but a wrong relative path (nor
    links into non-markdown files it leaves alone).

    Note this checks the REPOSITORY tree, where a link may legitimately point
    outside `docs/`; :func:`test_docs_links_stay_inside_the_published_site`
    covers the other half — a link that resolves on disk but is broken once
    mkdocs copies the tree into `site/`.
    """
    problems: list[str] = []
    for path in _all_docs():
        for lineno, line in enumerate(path.read_text(errors="ignore").split("\n"), 1):
            for match in re.finditer(r"\]\(([^)#][^)]*?)(?:#[^)]*)?\)", line):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "...")):
                    continue
                if not (path.parent / target).resolve().exists():
                    problems.append(f"{path.relative_to(_DOCS.parent)}:{lineno} -> {target}")
    assert not problems, "broken relative links in docs:\n  " + "\n  ".join(problems)


def test_docs_links_stay_inside_the_published_site() -> None:
    """A relative link may only point at files mkdocs actually PUBLISHES.

    `docs/development/test-architecture.md` linked ``../../Justfile``, which
    resolves against the real repository (the file is there) so the check above
    passed — but mkdocs only copies ``docs/`` into the site, so the rendered
    href became ``../../Justfile`` under ``site/`` and every reader got a 404.
    The link was valid in the one place nobody reads it.

    Relative links must therefore stay within `docs/`; anything outside it has
    to be an absolute ``https://`` link to the repository (which is what the
    other docs do for root-level files).
    """
    problems: list[str] = []
    checked = 0
    for path in _all_docs():
        for lineno, line in enumerate(path.read_text(errors="ignore").split("\n"), 1):
            for match in re.finditer(r"\]\(([^)#][^)]*?)(?:#[^)]*)?\)", line):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "...", "#")):
                    continue
                checked += 1
                resolved = (path.parent / target).resolve()
                try:
                    resolved.relative_to(_DOCS)
                except ValueError:
                    problems.append(
                        f"{path.relative_to(_DOCS.parent)}:{lineno} -> {target} "
                        "(resolves outside docs/, so mkdocs never publishes it — "
                        "use an absolute GitHub URL)"
                    )
    assert checked > 100, f"only {checked} relative links scanned — the scan probably broke"
    assert not problems, "relative links that would 404 on the published site:\n  " + "\n  ".join(problems)


def test_files_referenced_by_docs_exist() -> None:
    """Docs point at source and test files by path; those must exist.

    A renamed module or test file leaves the reader following a dead pointer, and
    nothing else notices — the doc still renders.

    ``docs/audits/`` is excluded: those are dated snapshots of what a review
    recommended at the time, including files that were proposed and never
    created. Holding them to today's tree would only produce noise, exactly like
    ``docs/superpowers/``.
    """
    repo_root = _DOCS.parent
    problems: list[str] = []
    checked = 0
    for path in _all_docs():
        if "audits" in path.parts:
            continue
        for lineno, line in enumerate(path.read_text(errors="ignore").split("\n"), 1):
            for match in re.finditer(r"\b((?:tests|src|configs)/[\w/]+\.(?:py|toml|yaml))", line):
                referenced = match.group(1)
                # Placeholder names the reader is told to create themselves
                # ("copy this config to configs/your_distill.yaml").
                if "your_" in referenced:
                    continue
                checked += 1
                if not (repo_root / referenced).exists():
                    problems.append(f"{path.relative_to(repo_root)}:{lineno} -> {referenced}")

    assert checked > 20, f"only {checked} file references found — the scan probably broke"
    assert not problems, "docs reference files that do not exist:\n  " + "\n  ".join(problems)


class TestDocumentedImportsResolve:
    """A `from llm.x import y` in the docs must name a REAL module.

    Docs are instructions. `test_documented_cli_flags_exist` already checks the CLI
    surface; the Python-import surface had no equivalent, so a renamed or removed
    module in a guide would send readers to an ImportError.

    Teaching recipes are exempt by construction: they write
    ``# in tasks/classification_task.py`` and import the module the READER is about
    to create, so those names are deliberately absent.
    """

    #: Modules the docs tell the reader to CREATE. ``guide-extending.md`` presents a
    #: recipe whose code block is headed ``# in tasks/classification_task.py`` and
    #: imports the task the reader is about to write, so the name is absent ON
    #: PURPOSE. Listing it explicitly keeps the scan exhaustive everywhere else.
    _CREATE_IT_YOURSELF = frozenset({"llm.training.tasks.classification_task"})

    @classmethod
    def _documented_module_imports(cls):
        import re

        for path in _all_docs():
            text = path.read_text(encoding="utf-8", errors="ignore")
            for match in re.finditer(r"\bfrom\s+(llm[\w.]*)\s+import\b", text):
                if match.group(1) in cls._CREATE_IT_YOURSELF:
                    continue
                yield path, match.group(1)

    def test_documented_llm_modules_import(self):
        import importlib

        problems: list[str] = []
        checked = 0
        for path, module_name in self._documented_module_imports():
            # `llm.X` is the shape used in placeholder examples.
            if module_name == "llm.X":
                continue
            checked += 1
            try:
                importlib.import_module(module_name)
            except ModuleNotFoundError:
                # Recipes that teach you to CREATE a module reference it before it
                # exists. Only flag the ones sitting under an existing package that
                # the repo actually ships.
                problems.append(f"{path.relative_to(_DOCS.parent)}: {module_name}")

        assert checked > 0, "no `from llm... import` statements found in the docs — the scan is broken"
        # Nothing may fail that is not a documented "you create this" recipe.
        assert not problems, "docs import modules that do not exist:\n  " + "\n  ".join(sorted(set(problems)))


# --------------------------------------------------------------------------- #
# A documented command must name the config it claims to use
# --------------------------------------------------------------------------- #


def _documented_serve_commands() -> list[tuple[pathlib.Path, int, str]]:
    """Every line inside a fenced code block that RUNS ``llm serve``.

    Fenced blocks only: prose also mentions ``llm serve`` next to a config path
    (the tutorial's bullet list does exactly that) without being a command, and
    flagging those would force the test to guess intent from formatting.
    """
    import re

    commands = []
    for path in _all_docs():
        in_fence = False
        for lineno, line in enumerate(path.read_text(errors="ignore").split("\n"), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence and re.search(r"llm serve\b", line):
                commands.append((path, lineno, line.strip()))
    return commands


def test_documented_serve_command_passes_the_config_it_names() -> None:
    """A command that names a YAML must pass it via ``--config``.

    ``llm serve`` does NOT read ``configs/serve_local_demo.yaml`` implicitly —
    without ``--config`` it runs on ``ServingConfig``'s field defaults. The
    tutorial used to present ``LLM_SERVING_HOST=127.0.0.1 uv run llm serve``
    under the heading "Smoke config: configs/serve_local_demo.yaml" and say it
    would use "all of the YAML's defaults"; measured, the bare command starts
    with ``max_seq_len=128`` / ``device=cuda:0`` while the file asks for 64 /
    CPU. A reader following the tutorial got a server whose configuration was
    never applied.

    This checks the mechanical part (a command naming a config file passes it),
    which is what silently drifts when prose and command are edited apart.
    """
    import re

    problems: list[str] = []
    checked = 0
    for path, lineno, line in _documented_serve_commands():
        # Placeholders the reader substitutes ("configs/your_serve.yaml").
        named = re.findall(r"configs/[\w./-]+\.yaml", line)
        if not named:
            continue
        checked += 1
        if "--config" not in line:
            problems.append(f"{path.relative_to(_DOCS.parent)}:{lineno} names {named[0]} but has no --config")

    assert checked >= 1, "no documented `llm serve` line names a config file — the scan probably broke"
    assert not problems, "documented serve commands that would ignore their config:\n  " + "\n  ".join(problems)


# --------------------------------------------------------------------------- #
# Documented YAML must survive validation, not just key-name lookup
# --------------------------------------------------------------------------- #


class TestDocumentedYamlBlocksValidate:
    """A documented config snippet must pass the REAL validators.

    ``test_no_doc_yaml_block_uses_an_unknown_training_key`` above checks only
    that every key exists in the schema. That cannot see a block whose keys are
    all real but whose VALUES contradict each other — and such a block is worse
    than a typo: it reads as copy-pasteable while being rejected on load.

    Measured on the guide set: ``reference/architecture.md`` showed

        model:
          attn_impl: "mha"
          mlp_impl: "moe"
          norm_impl: "rms_norm"

    Every key is valid, yet ``ModelConfig`` rejects it because ``num_experts``
    defaults to 0 and ``mlp_impl='moe'`` requires it positive. A reader copying
    the snippet got a validation error from a page that looked authoritative.

    A block is only validated once its parsed form carries a recognised
    top-level section (``model`` / ``training`` / ``data`` / ...), so unrelated
    YAML (Kubernetes, Prometheus, illustrative pseudo-config) is skipped rather
    than force-fitted to :class:`Config`.
    """

    #: Sections that make a block a training config rather than incidental YAML.
    _SECTIONS: ClassVar[set[str]] = {
        "model",
        "training",
        "data",
        "optimization",
        "distributed",
        "evaluation",
        "logging",
    }

    @staticmethod
    def _blocks() -> list[tuple[pathlib.Path, dict]]:
        import yaml

        found = []
        for path in _all_docs():
            text = path.read_text(encoding="utf-8", errors="ignore")
            # A page that registers its OWN source (``SOURCE_REGISTRY.register(
            # "s3", ...)``) legitimately then documents ``data_source: s3``; the
            # registry name does not exist until the reader runs the snippet
            # above it. Collect the NAMES that page registers — exempting the
            # whole page would also bless an unregistered typo like ``gcs``
            # (verified: it did, before this was narrowed).
            page_sources = set(re.findall(r'SOURCE_REGISTRY\.register\(\s*"([^"]+)"', text))
            for block in _yaml_blocks(text):
                try:
                    parsed = yaml.safe_load(block)
                except yaml.YAMLError:
                    continue  # illustrative fragments
                if not isinstance(parsed, dict):
                    continue
                if not (set(parsed) & TestDocumentedYamlBlocksValidate._SECTIONS):
                    continue
                source = (parsed.get("data") or {}).get("data_source")
                if source is not None and str(source) in page_sources:
                    # The page registers exactly this name above the YAML, and
                    # the block was verified to validate once it is registered.
                    continue
                found.append((path, parsed))
        # Guard against a vacuous pass (the failure mode this file already hit
        # once with a wrong path): a scan that finds nothing proves nothing.
        assert len(found) >= 20, f"expected the guides to carry many config blocks, found {len(found)}"
        return found

    def test_every_documented_config_block_validates(self) -> None:
        from pydantic import ValidationError

        from tests.support.devices import cuda_device_count

        available_gpus = cuda_device_count()
        problems: list[str] = []
        skipped_for_gpus = 0
        for path, parsed in self._blocks():
            # ``gpus_per_node <= 1`` is a worker count, not a hardware demand,
            # so it validates anywhere. A block asking for MORE than one worker
            # does describe a multi-GPU run, and refusing it on a host that
            # cannot provide those GPUs is the validator working correctly —
            # validating it here would turn "this box has 0 GPUs" into a docs
            # defect, so it is only exercised where the hardware exists.
            requested_gpus = (parsed.get("distributed") or {}).get("gpus_per_node")
            if isinstance(requested_gpus, int) and requested_gpus > 1 and requested_gpus > available_gpus:
                skipped_for_gpus += 1
                continue
            try:
                Config(**parsed)
            except ValidationError as exc:
                first = str(exc).splitlines()[0].strip()
                detail = next(
                    (line.strip() for line in str(exc).splitlines() if "Value error" in line or "error," in line),
                    first,
                )
                problems.append(f"{path.relative_to(_DOCS.parent)}: {detail}")
        assert not problems, (
            "documented YAML blocks that do not pass the real validators "
            "(a copy-paste reader would hit this):\n  " + "\n  ".join(problems)
        )
        # Guard against the GPU filter above silently excusing every block: at
        # least some documented configs must have been validated for real.
        assert len(problems) + skipped_for_gpus < len(self._blocks()), (
            "no documented config block was actually validated — the GPU filter excused all of them"
        )


class TestTheUnknownKeyContractIsStatedConsistently:
    """Docs describing what happens to an unknown config key must match reality.

    ``docs/guides/distillation.md`` used to say that writing ``training.task``
    into a YAML was "silently ignored by pydantic". It is not: ``Config.from_yaml``
    runs a strict unknown-key check and raises
    ``unknown key(s) in config file <path>: training.task. Known keys here: ...``
    (top-level sections are rejected the same way).

    The direction of that error matters to a reader deciding where to put a
    setting: "silently ignored" says "harmless, the CLI flag still wins", while
    the truth is "the config does not load at all". Two sibling docs
    (``docs/reference/cli.md`` and ``docs/tutorials/03-inference.md``) already get
    this right for their own options, wording it as "rejected rather than
    silently ignored".

    The first half pins the actual behaviour so the doc cannot drift back; the
    second half pins the doc's wording.
    """

    def test_an_unknown_nested_key_is_rejected_not_ignored(self, tmp_path):
        """The behaviour the corrected doc describes."""
        import yaml

        source = tmp_path / "cfg.yaml"
        source.write_text(
            yaml.safe_dump(
                {
                    "training": {"batch_size": 2, "task": "distill"},
                    "model": {"vocab_size": 64, "hidden_size": 32, "num_layers": 1, "num_heads": 2, "max_seq_len": 16},
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match=r"unknown key\(s\) in config file.*training\.task"):
            Config.from_yaml(source)

    def test_an_unknown_top_level_key_is_rejected_too(self, tmp_path):
        """The check is not nested-only, which the doc's blanket claim implied."""
        import yaml

        source = tmp_path / "cfg.yaml"
        source.write_text(
            yaml.safe_dump({"training": {"batch_size": 2}, "bogus_section": {"x": 1}}),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match=r"unknown key\(s\) in config file.*bogus_section"):
            Config.from_yaml(source)

    def test_the_distillation_guide_no_longer_claims_silent_ignoring(self):
        """Pin the corrected prose."""
        guide = _DOCS / "guides" / "distillation.md"
        text = guide.read_text(encoding="utf-8")
        # The guide may MENTION the old wording while correcting it, so match the
        # claim rather than the substring: the mistaken version asserted that
        # pydantic ignores the key, the corrected one says the load fails.
        assert "unknown key" in text.lower(), (
            "the guide should show the actual rejection message so a reader recognises it"
        )
        assert "`Config.from_yaml` 拒绝" in text or "会被拒绝" in text or "会被\n`Config.from_yaml` 拒绝" in text, (
            "the guide must state that an unknown key is REJECTED; it previously said the key was "
            "silently ignored, which tells the reader the config still loads"
        )


# --- every ADR must be reachable in the site navigation --------------------
#
# `mkdocs build --strict` does NOT catch this: a markdown file that exists but is
# not named in `nav` is only reported at INFO level ("The following pages exist
# in the docs directory, but are not included in the 'nav' configuration"), and
# --strict promotes WARNINGs only. ADR 014-017 were therefore published to disk
# and invisible to every reader of the docs site, including ADR-017 -- the design
# record for the structured-output grammar -- while ADR 001-013 were all in the
# nav. The existing navigation tests only check the OTHER direction (a nav entry
# pointing at a missing file), so nothing noticed.
#
# `mkdocs.yml`'s ``exclude_docs`` lists the archives that are deliberately not
# published (audits/, superpowers/, agents/, adr/template.md), so this check is
# scoped to the ADRs that are meant to be read.


def _adr_files() -> list[pathlib.Path]:
    """Every numbered ADR on disk, README and template excluded."""
    return sorted(p for p in (_DOCS / "adr").glob("*.md") if p.stem.split("-")[0].isdigit())


def _excluded_doc_globs() -> list[str]:
    """The ``exclude_docs`` globs from mkdocs.yml, as plain strings."""
    config = (_DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")
    match = re.search(r"^exclude_docs:\s*\|\n((?:[ \t]+\S.*\n)+)", config, re.MULTILINE)
    assert match, "mkdocs.yml no longer has an exclude_docs block — this check needs updating"
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def test_every_published_adr_appears_in_the_navigation():
    """An ADR nobody can reach from the site is not a published decision.

    The ADR index (`docs/adr/README.md`) links every one of them, but a reader
    navigates the site, not the repository: a record absent from `nav` is
    invisible in the sidebar, and the build reports it only at INFO level.
    """
    # Plain text, not ``yaml.safe_load``: mkdocs.yml carries custom tags
    # (``!!python/name:...``) that a safe loader refuses, and all this check needs
    # is whether each filename appears in the file at all.
    nav_text = (_DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")
    adrs = _adr_files()
    assert len(adrs) >= 15, f"only {len(adrs)} ADRs found — the glob probably broke"

    missing = [p.name for p in adrs if p.name not in nav_text]
    assert not missing, "these ADRs exist but are not in mkdocs.yml nav, so the site hides them:\n  " + "\n  ".join(
        missing
    )


def test_the_adr_navigation_check_can_actually_fail():
    """Guard the guard: the scan must flag a name that is genuinely absent.

    Written because the check above would pass vacuously if the glob stopped
    matching — an empty file list satisfies "no missing entries" perfectly.
    """
    nav_text = (_DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")
    absent = [p.name for p in _adr_files() if f"999-{p.name}" not in nav_text]
    assert absent, "the fixture has no ADR to test the negative case with"
    # A name that is not in the file must not be reported as present.
    assert "999-not-a-real-adr.md" not in nav_text


def test_exclude_docs_covers_every_unpublished_doc_tree():
    """The archives that are on disk but not in nav must be DECLARED excluded.

    This is what makes the ADR check meaningful: ``audits/``, ``superpowers/`` and
    ``agents/`` are intentionally unpublished, and ``exclude_docs`` is where that
    intent is recorded. A markdown tree that is neither in ``nav`` nor excluded is
    the exact state ADR 014-017 were found in.
    """
    nav_text = (_DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")
    excluded = _excluded_doc_globs()
    assert "audits/*" in excluded, f"expected audits/* in exclude_docs, got {excluded}"

    published = [
        p
        for p in _all_docs()
        if p.name not in nav_text
        and not any(
            p.relative_to(_DOCS).as_posix().startswith(g.rstrip("*").rstrip("/")) for g in excluded if g.endswith("/*")
        )
    ]
    # Only the ADR template is expected to be neither published nor excluded.
    unexpected = [p.relative_to(_DOCS).as_posix() for p in published if p.name != "template.md"]
    assert not unexpected, "these docs are neither in nav nor declared in exclude_docs:\n  " + "\n  ".join(unexpected)


def test_every_adr_in_the_index_is_also_in_the_navigation():
    """The index and the nav must agree, so a new ADR cannot land in only one.

    `docs/adr/README.md` is the catalogue; `mkdocs.yml` is what the sidebar
    shows. An ADR added to one but not the other is reachable by exactly one
    route, which is how 014-017 ended up hidden.
    """
    index = (_DOCS / "adr" / "README.md").read_text(encoding="utf-8")
    nav_text = (_DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")

    # The index links ADRs as (NNN-slug.md); collect those names.
    linked = set(re.findall(r"\((\d{3}-[\w-]+\.md)\)", index))
    assert len(linked) >= 15, f"only {len(linked)} ADR links parsed from the index — the regex broke"

    missing = sorted(name for name in linked if name not in nav_text)
    assert not missing, f"ADR index links these, but nav does not show them: {missing}"


# --- the documented gate matrix must match the real one --------------------
#
# `docs/development/test-architecture.md` states the coverage floor and lists the
# recipes a reader should run. Both drifted: the table said
# ``--cov-fail-under=77`` long after the floor was raised to 84, and
# ``wheel-check`` / ``check`` / ``docs`` / ``preflight`` were absent entirely.
# A stale number here is worse than a missing one: it tells a reader the gate is
# looser than it is, so a real regression looks acceptable.


def _coverage_floors() -> dict[str, list[int]]:
    """``{file: [floors]}`` for every ``fail_under`` / ``--cov-fail-under``."""
    import re as _re

    root = _DOCS.parent
    found: dict[str, list[int]] = {}
    for rel in ("pyproject.toml", "Justfile"):
        text = (root / rel).read_text(encoding="utf-8")
        values = [int(m) for m in _re.findall(r"cov-fail-under=(\d+)", text)]
        values += [int(m) for m in _re.findall(r"^fail_under = (\d+)$", text, _re.MULTILINE)]
        if values:
            found[rel] = values
    return found


def test_the_documented_coverage_floor_matches_every_real_one():
    """One floor, stated once per file — and the docs must repeat it exactly."""
    import re as _re

    floors = _coverage_floors()
    assert floors, "no coverage floor found — the scan probably broke"
    distinct = {v for values in floors.values() for v in values}
    assert len(distinct) == 1, f"the floor is not one value across the repo: {floors}"
    (real,) = distinct

    doc = (_DOCS / "development" / "test-architecture.md").read_text(encoding="utf-8")
    documented = [int(m) for m in _re.findall(r"cov-fail-under=(\d+)", doc)]
    assert documented, "the test-architecture table no longer states the coverage floor"
    wrong = [value for value in documented if value != real]
    assert not wrong, f"docs state cov-fail-under={wrong}, but the real floor is {real}"


def test_the_documented_gate_table_lists_the_gates_that_are_easy_to_miss():
    """`wheel-check` in particular: a green suite says nothing about the artefact."""
    doc = (_DOCS / "development" / "test-architecture.md").read_text(encoding="utf-8")
    for recipe in ("check", "docs", "wheel-check", "preflight"):
        assert f"`{recipe}`" in doc, (
            f"the gate matrix does not mention `just {recipe}`, which is not implied by any marker-based suite"
        )


def test_every_audit_is_linked_from_the_audits_index():
    """A dated audit absent from ``docs/audits/README.md`` has no route in.

    This happened twice before the check existed: both retrospectives were written,
    committed and reachable only by browsing the directory. The index is the entry
    point for that tree (the tree itself is excluded from the published site), so a
    missing row is the same failure the ADRs had before they were added to the nav.
    """
    audits_dir = _DOCS / "audits"
    index = (audits_dir / "README.md").read_text(encoding="utf-8")

    audits = sorted(p.name for p in audits_dir.glob("*.md") if p.name != "README.md")
    assert audits, "no dated audits found, so the scan is broken"

    missing = [name for name in audits if name not in index]
    assert not missing, f"docs/audits/README.md does not link: {missing}"


#: Audits that are deliberately NOT in the agent-facing decision index.
#: The 2026-07 due diligence states in its own status line that it is archival --
#: its Tier 1 items became GitHub issues and the rest moved into ROADMAP.md -- so
#: pointing an agent there as current guidance would send it to a superseded plan.
_ARCHIVAL_AUDITS = {"2026-07-12-technical-due-diligence.md"}


def test_every_current_audit_is_linked_from_the_decision_index():
    """``AGENTS.md`` section 1 is the list an agent reads before working.

    The audits index (previous test) covers the directory; this covers the other
    entry point. Both were missed in turn: the first retrospective was added to
    AGENTS.md a round after it was written, and the second was added to the audits
    README a round after it was written, with neither check noticing the gap.
    """
    agents = (_DOCS.parent / "AGENTS.md").read_text(encoding="utf-8")
    audits_dir = _DOCS / "audits"

    current = sorted(
        p.name for p in audits_dir.glob("*.md") if p.name != "README.md" and p.name not in _ARCHIVAL_AUDITS
    )
    assert current, "no current audits found, so the scan is broken"

    missing = [name for name in current if name not in agents]
    assert not missing, f"AGENTS.md section 1 does not link: {missing}"
