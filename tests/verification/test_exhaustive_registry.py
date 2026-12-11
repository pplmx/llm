"""Exhaustive operation-sequence checks for the runtime plugin registry.

Evidence for REG-1..REG-4 and FAC-1 in ``docs/verification/invariants.md``.

The checker enumerates every operation sequence of length ``DEPTH`` over a
closed alphabet (names ``a``/``b``/``c``, register/replace/get/names/contains/
reset), compares the registry against an independent dict-backed reference
model after every transition, and re-asserts the registry invariants. A second
group of tests pins the warm-up lifecycle (run-once, failure-retry, re-entrancy,
reset-to-cold) and the model factory's instance isolation.

Run with::

    uv run --frozen pytest tests/verification/test_exhaustive_registry.py -q
"""

from __future__ import annotations

import itertools
import threading

import pytest

from llm.runtime.registry import Registry

pytestmark = pytest.mark.quick

DEPTH = 4

VALUE_A = object()
VALUE_B = object()
VALUE_A2 = object()

_OPS = (
    "register_a",
    "register_b",
    "register_dup_a",
    "replace_a",
    "get_a",
    "get_b",
    "get_c",
    "names",
    "contains_a",
    "contains_c",
    "reset",
)


class _RefRegistry:
    """Dict-backed reference model of the documented registry contract."""

    def __init__(self) -> None:
        self.entries: dict[str, object] = {}

    def apply(self, op: str) -> tuple[str, object]:
        match op:
            case "register_a" | "register_b":
                name, value = ("a", VALUE_A) if op == "register_a" else ("b", VALUE_B)
                if name in self.entries:
                    return "err", ValueError
                self.entries[name] = value
                return "ok", value
            case "register_dup_a":
                if "a" in self.entries:
                    return "err", ValueError
                self.entries["a"] = VALUE_A
                return "ok", VALUE_A
            case "replace_a":
                self.entries["a"] = VALUE_A2
                return "ok", VALUE_A2
            case "get_a" | "get_b" | "get_c":
                name = op[-1]
                if name not in self.entries:
                    return "err", ValueError
                return "ok", self.entries[name]
            case "names":
                return "ok", sorted(self.entries)
            case "contains_a" | "contains_c":
                return "ok", op[-1] in self.entries
            case "reset":
                self.entries.clear()
                return "ok", None
            case _:  # pragma: no cover - alphabet is closed
                raise AssertionError(op)


def _apply_registry_op(registry: Registry[object], op: str) -> tuple[str, object]:
    try:
        match op:
            case "register_a":
                return "ok", registry.register("a", VALUE_A)
            case "register_b":
                return "ok", registry.register("b", VALUE_B)
            case "register_dup_a":
                return "ok", registry.register("a", VALUE_A)
            case "replace_a":
                return "ok", registry.replace("a", VALUE_A2)
            case "get_a" | "get_b" | "get_c":
                return "ok", registry.get(op[-1])
            case "names":
                return "ok", registry.names()
            case "contains_a" | "contains_c":
                return "ok", op[-1] in registry
            case "reset":
                registry.reset_for_testing()
                return "ok", None
            case _:  # pragma: no cover
                raise AssertionError(op)
    except ValueError as exc:
        return "err", type(exc)


def _registry_state(registry: Registry[object]) -> dict[str, object]:
    return {name: registry.get(name) for name in registry.names()}


def test_registry_matches_the_reference_over_every_operation_sequence():
    """Exhaustive: all ``11**4`` op sequences from the empty registry.

    REG-1..REG-3: duplicate registration is rejected without mutating state;
    ``get`` returns the exact registered object (identity, not a copy);
    ``names`` is sorted and insertion-order independent; ``replace`` overrides;
    ``reset_for_testing`` returns to the cold, empty state.
    """
    checked = 0
    for sequence in itertools.product(_OPS, repeat=DEPTH):
        registry: Registry[object] = Registry("Verification")
        reference = _RefRegistry()
        for op in sequence:
            expected_outcome, expected_result = reference.apply(op)
            outcome, result = _apply_registry_op(registry, op)
            assert outcome == expected_outcome, f"outcome mismatch for {op!r}: {outcome} vs {expected_outcome}"
            if outcome == "err":
                assert result is expected_result, f"wrong exception type for {op!r}: {result}"
            else:
                assert result == expected_result, f"return value mismatch for {op!r}: {result!r}"
            state = _registry_state(registry)
            assert state == reference.entries, f"state mismatch after {op!r}"
            assert registry.names() == sorted(reference.entries)
            for name, value in reference.entries.items():
                assert registry.get(name) is value, "get must return the registered object itself"
                assert name in registry
            assert ("c" in registry) == ("c" in reference.entries)
            checked += 1
    assert checked == len(_OPS) ** DEPTH * DEPTH


def test_duplicate_register_is_rejected_without_mutating_the_registry():
    """REG-1: a rejected duplicate leaves the existing binding and namespace intact."""
    registry: Registry[object] = Registry("Dup")
    registry.register("a", VALUE_A)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("a", VALUE_A2)
    assert registry.get("a") is VALUE_A
    assert registry.names() == ["a"]
    # Unknown lookup names the registry and lists the sorted available names.
    with pytest.raises(ValueError, match=r"not found in Dup registry. Available: a"):
        registry.get("missing")


def test_warmup_runs_once_on_success_and_is_retried_after_failure():
    """REG-4: lazy bootstrap semantics.

    A successful bootstrap is remembered and never re-run; a bootstrap that
    raises is NOT marked complete, so the next read retries instead of leaving
    the registry permanently empty.
    """
    calls: list[int] = []
    registry: Registry[object] = Registry("Warm")

    def warmup() -> None:
        calls.append(1)
        registry.register("builtin", VALUE_A)

    registry.set_warmup(warmup)
    assert registry.names() == ["builtin"]
    assert calls == [1]
    assert registry.get("builtin") is VALUE_A
    assert "builtin" in registry
    assert calls == [1], "a completed bootstrap must not run again on later reads"

    registry.reset_for_testing()
    assert registry.names() == ["builtin"]
    assert calls == [1, 1], "reset_for_testing must return to the cold state so the bootstrap repopulates it"

    failing: list[int] = []
    retry: Registry[object] = Registry("Retry")

    def flaky_warmup() -> None:
        failing.append(1)
        if len(failing) == 1:
            raise RuntimeError("transient bootstrap failure")
        retry.register("recovered", VALUE_B)

    retry.set_warmup(flaky_warmup)
    with pytest.raises(RuntimeError, match="transient bootstrap failure"):
        retry.names()
    assert retry.names() == ["recovered"]
    assert failing == [1, 1], "a failed bootstrap must be retried by the next read"


def test_warmup_is_reentrant_on_the_bootstrap_thread():
    """REG-4: a bootstrap may read its own registry without deadlocking."""
    registry: Registry[object] = Registry("Reentrant")
    seen: list[object] = []

    def warmup() -> None:
        registry.register("first", VALUE_A)
        seen.append(registry.get("first"))
        seen.append("first" in registry)

    registry.set_warmup(warmup)
    assert registry.names() == ["first"]
    assert seen == [VALUE_A, True]


def test_concurrent_cold_reads_observe_the_completed_registry():
    """REG-4 (tested): concurrent readers wait for one bootstrap, not partial state."""
    registry: Registry[object] = Registry("Concurrent")
    calls: list[int] = []
    barrier = threading.Barrier(4)
    results: list[list[str]] = []

    def warmup() -> None:
        calls.append(1)
        registry.register("only", VALUE_A)

    registry.set_warmup(warmup)

    def reader() -> None:
        barrier.wait()
        results.append(registry.names())

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [["only"]] * 4, "a concurrent reader observed a partial/empty registry"
    assert calls == [1], "the bootstrap ran more than once under concurrent cold reads"


def test_model_factory_returns_independent_instances_and_rejects_unknown_names():
    """FAC-1: ``build`` resolves through the registry and every call is a new object."""
    from llm.core.mlp import MLP
    from llm.models.config import ModelConfig
    from llm.runtime.model_factory import ModelFactory

    kwargs = {"vocab_size": 16, "hidden_size": 8, "num_layers": 1, "num_heads": 2, "max_seq_len": 8}
    first = ModelFactory.build("decoder", **kwargs)
    second = ModelFactory.build("decoder", **kwargs)
    assert first is not second, "the factory reused one builder instance across calls"

    config = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1, num_heads=2, max_seq_len=8)
    from_config_first = ModelFactory.from_config(config)
    from_config_second = ModelFactory.from_config(config)
    assert from_config_first is not from_config_second
    assert type(from_config_first) is type(second)
    assert first.state_dict().keys() == second.state_dict().keys(), "same config must produce the same architecture"

    with pytest.raises(ValueError, match="not found in Model registry"):
        ModelFactory.build("no-such-builder")

    # Non-decoder builders receive the signature-shaped kwargs, not decoder kwargs.
    mlp = ModelFactory.from_config(config, model_type="regression_mlp")
    assert isinstance(mlp, MLP)
    assert mlp.hidden_size == config.hidden_size
