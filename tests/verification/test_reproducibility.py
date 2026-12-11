"""Reproducibility regressions for the invariant evidence.

Round 8 (task-18):

* REPRO-1 — fresh Python processes with different ``PYTHONHASHSEED`` values
  produce the same observable state for the hash-order-sensitive-looking core
  state machines (block allocator, registry, streaming shard cursors). This is
  tested, not proved for every seed: three explicit seeds are compared.
* REPRO-2 — the verdicts of the exhaustive checkers are stable when the
  operation alphabets are reversed (the sequences are the same set, only the
  enumeration order changes).
* An ADR-evidence audit keeps the Verification sections' invariant IDs, files
  and test names live (no drift after renames).

Run with::

    uv run --frozen pytest tests/verification/test_reproducibility.py -q
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.quick

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# REPRO-1: PYTHONHASHSEED independence of core deterministic state machines
# ---------------------------------------------------------------------------

_DIGEST_SCRIPT = r"""
import importlib.util
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])

def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

block_allocator = load("_repro_block_allocator", "src/llm/core/paged_attention/block_allocator.py")
registry_module = load("_repro_registry", "src/llm/runtime/registry.py")
stream_state = load("_repro_stream_state", "src/llm/data/stream_state.py")

allocator = block_allocator.BlockAllocator(5)
blocks = [allocator.allocate() for _ in range(3)]
allocator.fork(blocks[0])
allocator.pin(blocks[1])
fresh = allocator.copy_on_write(blocks[0])
allocator.free(blocks[0])
allocator.free(blocks[1])
allocator.unpin(blocks[1])

registry = registry_module.Registry("digest")
for name in ("delta", "alpha", "gamma"):
    registry.register(name, name.upper())
registry.replace("beta", "BETA")

state = stream_state.StreamDataState()
keys = [state.shard_key(rank, worker, 3) for rank in range(3) for worker in range(3)]
state.get_shard(2, 1, 3).line_index = 7

print(json.dumps({
    "free": list(allocator.free_blocks),
    "refs": sorted(allocator.ref_counts.items()),
    "pins": sorted(allocator.pin_counts.items()),
    "fresh": fresh,
    "names": registry.names(),
    "values": [registry.get(name) for name in registry.names()],
    "keys": keys,
    "state": state.to_dict(),
}, sort_keys=True))
"""


def test_repro_1_hashseed_does_not_change_core_state_machine_results():
    """REPRO-1 (tested): PYTHONHASHSEED=0/1/2 gives an identical digest.

    Three fresh interpreters load the modules directly by file path (no torch
    import) and run the same deterministic operation sequence. Any dependence on
    string hash order in registry names, free-list/refcount dictionaries or
    shard-cursor dict ordering would change the JSON digest.
    """
    digests = []
    for seed in ("0", "1", "2"):
        environment = {**os.environ, "PYTHONHASHSEED": seed}
        completed = subprocess.run(  # noqa: S603 - sys.executable with a static script
            [sys.executable, "-c", _DIGEST_SCRIPT, str(ROOT)],
            capture_output=True,
            text=True,
            env=environment,
            cwd=ROOT,
            timeout=120,
            check=False,
        )
        assert completed.returncode == 0, f"seed {seed}: subprocess failed: {completed.stderr}"
        digests.append(completed.stdout.strip())
    assert digests[0], "digest subprocess produced no output"
    assert len(set(digests)) == 1, f"hash-seed-dependent digest: {digests}"
    parsed = json.loads(digests[0])
    assert parsed["names"] == ["alpha", "beta", "delta", "gamma"]
    assert len(parsed["keys"]) == 9


# ---------------------------------------------------------------------------
# REPRO-2: exhaustive checker verdicts do not depend on alphabet order
# ---------------------------------------------------------------------------


def test_repro_2_exhaustive_checkers_are_invariant_under_reversed_alphabet(monkeypatch: pytest.MonkeyPatch):
    """REPRO-2 (tested): reverse the op alphabet, rerun five+ checkers, still pass.

    The checkers enumerate ``itertools.product`` over a declared alphabet; the
    verdict (all invariants hold over the same set of sequences) must not depend
    on the enumeration order. The modules are imported and their alphabet
    globals reversed in place; the original checkers then rerun.
    """
    allocator_module = importlib.import_module("tests.verification.test_exhaustive_block_allocator")
    scheduler_module = importlib.import_module("tests.verification.test_exhaustive_scheduler")
    registry_module = importlib.import_module("tests.verification.test_exhaustive_registry")

    monkeypatch.setattr(allocator_module, "_ALLOCATOR_OPS", tuple(reversed(allocator_module._ALLOCATOR_OPS)))
    monkeypatch.setattr(allocator_module, "_MANAGER_OPS", tuple(reversed(allocator_module._MANAGER_OPS)))
    monkeypatch.setattr(allocator_module, "_LIFECYCLE_OPS", tuple(reversed(allocator_module._LIFECYCLE_OPS)))
    monkeypatch.setattr(scheduler_module, "_SLOT_OPS", tuple(reversed(scheduler_module._SLOT_OPS)))
    monkeypatch.setattr(scheduler_module, "_SCHED_OPS", tuple(reversed(scheduler_module._SCHED_OPS)))
    monkeypatch.setattr(registry_module, "_OPS", tuple(reversed(registry_module._OPS)))

    allocator_module.test_block_allocator_matches_the_reference_over_every_operation_sequence()
    allocator_module.test_block_manager_matches_the_reference_over_every_operation_sequence()
    allocator_module.test_block_manager_lifecycle_scan_depth_four()
    scheduler_module.test_slot_allocator_matches_the_reference_over_every_operation_sequence()
    scheduler_module.test_scheduler_matches_the_reference_over_every_operation_sequence()
    registry_module.test_registry_matches_the_reference_over_every_operation_sequence()


# ---------------------------------------------------------------------------
# ADR Verification evidence audit
# ---------------------------------------------------------------------------

_ADR_FILES = (
    "docs/adr/004-paged-attention-serving.md",
    "docs/adr/009-awq-integration.md",
    "docs/adr/011-gguf-export.md",
    "docs/adr/014-zero-stage-2-activation-sharding.md",
    "docs/adr/017-structured-output-json-grammar.md",
)


def test_adr_verification_evidence_ids_files_and_names_are_live():
    """Audit: ADR Verification sections point at real invariants/files/tests.

    Parses every ``## Verification (invariants report)`` section: invariant IDs
    must exist in the report's index, ``tests/**/*.py`` paths must exist, and
    every ``test_*`` name must appear as a function or a test-file stem. This is
    the no-drift check for the Round-7 ADR updates.
    """
    report = (ROOT / "docs/verification/invariants.md").read_text(encoding="utf-8")
    report_ids = set(re.findall(r"^\|\s*([A-Z]+(?:-[A-Z]+)?-\d+)\s*\|", report, re.MULTILINE))
    test_files = {path: path.read_text(encoding="utf-8") for path in (ROOT / "tests").rglob("test_*.py")}

    checked = 0
    for relative in _ADR_FILES:
        text = (ROOT / relative).read_text(encoding="utf-8")
        marker = "## Verification (invariants report)"
        assert marker in text, f"{relative}: missing Verification section"
        section = text[text.index(marker) :]
        # Evidence IDs quoted in the section must be catalogued invariants.
        for identifier in re.findall(r"`([A-Z]+(?:-[A-Z]+)?-\d+)`", section):
            assert identifier in report_ids, f"{relative}: unknown invariant ID {identifier}"
            checked += 1
        # File evidence must exist.
        for path in re.findall(r"`(tests/[\w/\-.]+\.py)`", section):
            assert (ROOT / path).is_file(), f"{relative}: missing evidence file {path}"
            checked += 1
        # Test names must be a function or a test-file stem.
        for name in re.findall(r"`(test_[a-z0-9_]+)`", section):
            if any(f"def {name}(" in source for source in test_files.values()):
                checked += 1
                continue
            assert any(path.stem == name for path in test_files), f"{relative}: unknown test evidence {name}"
            checked += 1
    assert len(_ADR_FILES) >= 5
    assert checked >= 4, f"only {checked} ADR evidence references audited"
