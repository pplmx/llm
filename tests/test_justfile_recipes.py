"""Every ``just`` recipe must present a usable one-line description.

``just --list`` is the discovery surface for this repo's commands — ``AGENTS.md``
points every contributor at the Justfile, and the recipes are how CI and laptops
run the same thing. ``just`` shows the LAST comment line above a recipe as its
description, so a multi-line comment that wraps mid-sentence produces a fragment:

    test-cov-fast # those are now excluded here and run in test/heavy/e2e/full).
    test-gpu      # auto-skip individually when too few usable GPUs (tests/conftest.py).

Four recipes read that way — the listing was telling readers what a command does
*not* do, with the subject left on an earlier line. The fix is to end each block
with a self-contained summary line. This test pins the outcome (a description
that reads like a sentence, not a continuation) rather than the comment style,
and it also fences the ``dev`` recipe's CUDA requirement, which is the one place
where following the list blindly costs minutes of compilation.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
JUSTFILE = REPO_ROOT / "Justfile"

pytestmark = pytest.mark.skipif(shutil.which("just") is None, reason="`just` is not installed")


def _listed() -> dict[str, str]:
    """Map recipe name -> description as ``just --list`` renders it."""
    just = shutil.which("just")
    assert just is not None  # guarded by pytestmark
    # S603: the argv is fixed (this binary, this repo's Justfile), no user input.
    proc = subprocess.run(  # noqa: S603
        [just, "--list", "--justfile", str(JUSTFILE)],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    out: dict[str, str] = {}
    for line in proc.stdout.split("\n"):
        if "#" not in line or not line.startswith("    "):
            continue
        name_part, _, desc = line.partition("#")
        # Some recipes take arguments: ``name arg`` in the listing.
        name = name_part.strip().split()[0] if name_part.strip() else ""
        if name:
            out[name] = desc.strip()
    return out


def test_the_listing_has_descriptions_for_the_core_recipes():
    """Anti-vacuity floor: the parse must find the recipes people actually use."""
    listed = _listed()
    assert len(listed) >= 20, f"only {len(listed)} recipes listed with descriptions"
    for required in ("test-fast", "check", "docs", "dev", "test-cov-fast", "test-gpu"):
        assert required in listed, f"{required} missing from `just --list`"


@pytest.mark.parametrize("name", _listed() or ["test-fast"])
def test_no_description_starts_mid_sentence(name: str):
    """A description opening with a conjunction or a closing bracket is a fragment.

    These are the exact shapes the four broken recipes had: they began with
    ``those``/``the``/``auto``/``Each`` (a continuation) or ended with ``).``
    (the tail of a parenthetical from an earlier line).
    """
    listed = _listed()
    if name not in listed:
        pytest.skip(f"{name} not listed")
    desc = listed[name]
    # The signal that a block wrapped mid-sentence is a description that STARTS
    # with a continuation word, or one whose parentheses do not balance (the
    # opener landed on an earlier line). "Ends with `)`" is NOT a signal — a
    # complete sentence may legitimately close with a parenthetical, e.g.
    # "Heavy resource tests only (slow, memory/CPU-intensive; separate job)."
    lowered = desc.split()[0].lower() if desc.split() else ""
    assert lowered not in {"those", "this", "each", "marked", "auto", "and", "or"}, (
        f"`{name}` description starts mid-sentence: {desc!r}"
    )
    assert desc.count("(") == desc.count(")"), (
        f"`{name}` description has unbalanced parentheses — it is the tail of a comment block that wrapped: {desc!r}"
    )


def test_every_description_is_a_plausible_sentence():
    """Cheap shape check: a summary must be non-empty, long enough, and word-led.

    This is a floor, not a prose linter. The reliable fragment signal is the
    continuation-word rule in the test above; a wrapped sentence whose last line
    happens to start with a capital ("CPU-only hosts (CI / laptops). GPU tests
    belong to ...") is indistinguishable from a deliberate summary by any cheap
    rule, so this test does not pretend to catch it.
    """
    for name, desc in _listed().items():
        assert desc, f"`{name}` has no description"
        assert len(desc) >= 8, f"`{name}` description too short to be useful: {desc!r}"
        # A description may legitimately open with an identifier rather than
        # prose: ``--cov-fail-under`` leads `test-cov`'s line, and `ty` opens
        # `ty`'s line ("ty type check"). Only reject something that is neither
        # capitalised nor a code/identifier token.
        lead = desc[0]
        assert lead.isupper() or lead.isdigit() or lead in "`-" or desc.split()[0].isidentifier(), (
            f"`{name}` description does not start with a word, capital, or code span: {desc!r}"
        )


def test_the_perf_extra_comes_from_the_astral_gpu_index():
    """`perf` (flash-attn) must resolve to a pre-built wheel, not an sdist build.

    PyPI ships flash-attn as an sdist only, and compiling it needs `nvcc`, takes
    many minutes, and fails outright on Python 3.14 + CUDA 13. `pyproject.toml`
    therefore declares the Astral GPU index, which carries a wheel per CUDA +
    torch pair. This test pins the declaration, its version floor (the indexes
    stop at 2.8.3.post1), and the fact that the recipe set exposes a way to sync
    just that extra.
    """
    import tomllib

    root = pathlib.Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))

    indexes = pyproject["tool"]["uv"].get("index", [])
    astral = [i for i in indexes if "wheels.astral.sh" in i.get("url", "")]
    assert astral, (
        "pyproject.toml declares no Astral GPU index, so `uv sync --extra perf` "
        "falls back to building flash-attn from its sdist"
    )

    # Declaring the index is not enough: uv's dependency-confusion protection stops
    # at the first index that carries a package, so PyPI's sdist would still win.
    # `[tool.uv.sources]` is what routes flash-attn to the Astral index, and it is
    # the half that hand-editing drops (`uv add --optional perf flash-attn
    # --index ...` writes both).
    sources = pyproject["tool"]["uv"].get("sources", {})
    assert sources.get("flash-attn", {}).get("index") == astral[0]["name"], (
        "pyproject.toml declares the Astral index but does not route flash-attn to "
        f"it via [tool.uv.sources] (found {sources.get('flash-attn')!r}); PyPI's "
        "sdist would win and the CUDA source build returns"
    )

    perf = pyproject["project"]["optional-dependencies"]["perf"]
    floors = [req for req in perf if req.startswith("flash-attn")]
    assert floors, f"the perf extra no longer lists flash-attn: {perf!r}"
    # The Astral CUDA indexes top out at 2.8.3.post1; a post2 floor cannot be met
    # by any pre-built wheel and silently reintroduces the source build.
    assert "post2" not in floors[0], (
        f"perf requires {floors[0]!r}, but the Astral GPU indexes stop at "
        "2.8.3.post1 — no pre-built wheel satisfies a post2 floor"
    )

    listed = _listed()
    assert "sync-perf" in listed, (
        "no `sync-perf` recipe, so there is no documented way to install flash-attn without `--all-extras`"
    )


# --- `uv sync` must never rewrite uv.lock ---------------------------------
#
# `uv sync` resolves first and rewrites uv.lock, and it honours a user-level
# uv.toml. On a machine whose uv.toml sets a regional mirror as the default
# index, that rewrites every `registry` URL in the lock from pypi.org to the
# mirror — measured on this repo, 2916 URLs — undoing the state CI resolves
# against. `--frozen` installs exactly what the lock says and leaves the file
# byte-identical, while still reading the user config.
#
# This is easy to lose: `just sync` is the obvious way to set up an environment,
# so a missing flag is silent and shows up later as an enormous unrelated diff.


def _recipe_bodies() -> dict[str, list[str]]:
    """Map recipe name -> the command lines of its body."""
    bodies: dict[str, list[str]] = {}
    current: str | None = None
    for raw in JUSTFILE.read_text(encoding="utf-8").split("\n"):
        line = raw.rstrip()
        if line.startswith("#") or not line.strip():
            continue
        if not line[0].isspace():
            head = line.split(":")[0].strip()
            # `name arg="x"` and `name:` both count as recipes.
            current = head.split()[0] if head else None
            if current:
                bodies[current] = []
            continue
        if current is not None:
            bodies[current].append(line.strip())
    return bodies


def test_every_uv_sync_recipe_passes_frozen():
    """No recipe may run a bare `uv sync`: it re-locks against the user's index."""
    offenders: list[str] = []
    for name, body in _recipe_bodies().items():
        for command in body:
            if "uv sync" not in command:
                continue
            if "--frozen" not in command:
                offenders.append(f"{name}: {command}")
    assert not offenders, (
        "these recipes run `uv sync` without --frozen, which re-locks uv.lock "
        f"against the user's configured index: {offenders}"
    )


def test_the_frozen_flag_actually_reaches_a_uv_sync_recipe():
    """Anti-vacuity: the scan above must see the sync recipes it is guarding."""
    bodies = _recipe_bodies()
    syncing = [name for name, body in bodies.items() if any("uv sync" in c for c in body)]
    assert {"sync", "dev", "sync-perf", "sync-full"} <= set(syncing), (
        f"the recipe scan found no `uv sync` in the expected recipes (found {syncing})"
    )


def test_the_wheel_check_recipe_installs_and_runs_the_artefact():
    """A recipe that only builds would not catch an uninstallable wheel.

    The retrospective's checklist says to install the built artefact and use it,
    and records why: a release shipped a CLI that could not start at all because
    a dependency was only transitive, and nothing had ever installed the wheel.

    Read from the raw file rather than `_recipe_bodies`: that helper stops a
    body at the first line starting with a non-space character, which an
    embedded heredoc's payload is.
    """
    text = JUSTFILE.read_text(encoding="utf-8")
    start = text.index("\nwheel-check:")
    # The body runs until the next recipe (a non-indented, non-comment line).
    body_lines = []
    for line in text[start + 1 :].split("\n")[1:]:
        if line and not line[0].isspace() and not line.startswith("#"):
            break
        body_lines.append(line)
    body = "\n".join(body_lines)

    assert body.strip(), "the wheel-check recipe is gone"
    assert "uv pip install" in body, "wheel-check never installs the wheel"
    assert "llm --version" in body, "wheel-check does not run the installed CLI"
    assert "import llm" in body, "wheel-check does not import the package from the venv"
    assert "uv build" in body, "wheel-check does not build the wheel it installs"


#: Recipes that ARE gates: each answers "is this change safe to land".
#: ``AGENTS.md`` section 5 is the list an agent reads before declaring work done,
#: so a gate missing from it is a gate nobody runs — which is exactly what
#: happened to ``verify-guards`` (four rounds recorded a new guard while the
#: command was absent from the list) and to ``wheel-check``.
GATE_RECIPES = {
    "test",
    "test-fast",
    "test-gpu",
    "test-heavy",
    "test-e2e",
    "test-quick",
    "test-cov-fast",
    "test-cov",
    "test-doc",
    "check",
    "ruff",
    "ty",
    "docs",
    "build",
    "wheel-check",
    "verify-guards",
    "preflight",
    "determinism",
}


#: ``test-*`` recipes that are NOT gates: they re-run a marker set another recipe
#: already covers, changing only how it is executed. ``test-parallel`` runs the
#: same CPU-clean selection as ``test-fast`` through xdist, so listing it beside
#: the gates would suggest it proves something extra. (It also needs a host whose
#: GPUs can host the worker count -- ``-n 8`` contends on this one.)
NOT_GATES = {"test-parallel"}


def test_agents_md_lists_every_gate_recipe() -> None:
    """A gate absent from the agent-facing list is a gate nobody runs."""
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    listed = _listed()
    missing_recipes = sorted(name for name in GATE_RECIPES if name not in listed)
    assert not missing_recipes, f"GATE_RECIPES names recipes that do not exist: {missing_recipes}"

    # Pull every backticked span out of the file and look for the recipe name as a
    # WHOLE token inside one. Matching the raw text is not enough: the table
    # groups related recipes as "`just test-gpu` / `test-heavy` / `test-e2e` /
    # `test-quick`", so only the first carries the "just " prefix and the others
    # appear as bare names; requiring either form on its own reported real
    # entries as missing in both directions.
    mentioned = {token for span in re.findall(r"`([^`]+)`", agents) for token in re.split(r"[\s/]+", span.strip())}
    absent = sorted(name for name in GATE_RECIPES if name not in mentioned)
    assert not absent, (
        "AGENTS.md section 5 is the list an agent follows before declaring work done, "
        f"but it does not mention: {absent}"
    )


def test_the_gate_set_covers_the_recipes_that_run_tests() -> None:
    """Guard the guard: every ``test-*`` recipe must be classified.

    A new ``test-<something>`` recipe added later would otherwise sit outside this
    check entirely, which is the same blind spot that let three gates go unlisted.
    """
    test_recipes = {name for name in _listed() if name.startswith("test-")}
    unclassified = sorted(test_recipes - GATE_RECIPES - NOT_GATES)

    assert not unclassified, f"these test-* recipes are neither in GATE_RECIPES nor deliberately exempt: {unclassified}"


def _marker_selection(recipe: str) -> str | None:
    """The ``-m`` expression a recipe passes to pytest, or None if it passes none."""
    body = JUSTFILE.read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(recipe)}:\n((?:[ \t].*\n|\n)*)", body, re.MULTILINE)
    if not match:
        return None
    found = re.search(r"""pytest[^\n]*\s-m\s+(?:"([^"]+)"|(\S+))""", match.group(1))
    if not found:
        return None
    return found.group(1) or found.group(2)


def test_the_documented_marker_selection_matches_the_justfile() -> None:
    """``docs/development/test-architecture.md`` must state each gate's real selection.

    The table is how a reader decides which recipe answers their question, and the
    selections are not guessable from the names: ``-m gpu`` collects 4 tests while
    ``just test-gpu`` runs 38, because the recipe also selects ``multi_gpu``,
    ``need_gpu`` and ``full_cluster``. That difference cost a round of this series
    -- the docs already said so and the table was not consulted.
    """
    documented = {
        "test-quick": "quick",
        "test-fast": "not heavy/e2e/gpu/multi_gpu/need_gpu/full_cluster",
        "test-gpu": "gpu OR multi_gpu OR need_gpu OR full_cluster",
        "test-heavy": "heavy",
        "test-e2e": "e2e",
    }
    doc = (REPO_ROOT / "docs" / "development" / "test-architecture.md").read_text(encoding="utf-8")

    for recipe, wording in documented.items():
        assert f"`{wording}`" in doc or wording in doc, f"the doc no longer describes {recipe} as {wording!r}"

    # And the recipe really uses the markers the table claims.
    assert _marker_selection("test-quick") == "quick"
    assert _marker_selection("test-gpu") == "gpu or multi_gpu or need_gpu or full_cluster"
    assert _marker_selection("test-heavy") == "heavy"
    assert _marker_selection("test-e2e") == "e2e"
    fast = _marker_selection("test-fast")
    assert fast is not None, "test-fast no longer passes a -m expression"
    assert "not heavy" in fast, fast
    assert "not e2e" in fast, fast

    # The two coverage gates are the pair a reader most easily mixes up: one
    # narrows to the CPU-clean set, the other runs everything. The doc says "same
    # as test-fast + coverage" and "all markers + coverage", so the recipes must
    # stay in that relationship.
    assert _marker_selection("test-cov-fast") == fast, "test-cov-fast must select exactly what test-fast selects"
    assert _marker_selection("test-cov") is None, (
        "test-cov must not pass -m: it is the deep gate that runs every marker"
    )

    # The two remaining recipes select everything for a different reason: `test`
    # IS the full suite, and `test-doc` runs doctests, which no marker describes.
    # Both must stay selection-free, and `test-doc` must keep its doctest flag --
    # without it the recipe would silently become a second `test`.
    assert _marker_selection("test") is None, "test must run the whole suite"
    assert _marker_selection("test-doc") is None, "test-doc selects no markers"
    doc_recipe = re.search(r"^test-doc:\n((?:[ \t].*\n)*)", JUSTFILE.read_text(encoding="utf-8"), re.MULTILINE)
    assert doc_recipe is not None, "the test-doc recipe is missing"
    assert "--doctest-modules" in doc_recipe.group(1), (
        "test-doc without --doctest-modules is just pytest, so it would duplicate `test`"
    )


def test_preflight_runs_the_gates_in_the_documented_order() -> None:
    """The recipe's step list and the docs must name the same gates, in order.

    `preflight` is the one-command gate, so its coverage is what a contributor
    actually verifies. A step silently dropped from it -- or a doc claiming one
    that the recipe does not run -- would go unnoticed, because the run still ends
    with "preflight passed".
    """
    body = JUSTFILE.read_text(encoding="utf-8")
    recipe = re.search(r"^preflight:\n((?:[ \t].*\n|\n)*)", body, re.MULTILINE)
    assert recipe is not None, "the preflight recipe is missing"
    # The enumerated step markers ("1/6 check", "2/6 docs", ...) are the contract.
    steps = re.findall(r'^\s*echo ">>> \d+/\d+ ([a-z0-9-]+)', recipe.group(1), re.MULTILINE)
    assert steps, "preflight no longer announces numbered steps"
    assert steps == ["check", "docs", "test-fast", "test-gpu", "test-heavy", "test-e2e"], steps

    doc = (REPO_ROOT / "docs" / "development" / "test-architecture.md").read_text(encoding="utf-8")
    documented = re.search(r"\| `preflight`\s*\|([^|]+)\|", doc)
    assert documented is not None, "the gate table no longer describes preflight"
    for gate in steps:
        assert gate in documented.group(1), f"the doc's preflight row omits {gate}"
