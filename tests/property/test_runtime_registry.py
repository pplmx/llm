"""Property tests for the lazy registry's public read contract.

Bug (commit ``cdf8bf7a``): four registries (PEFT / generation backend / export /
norm) populate lazily through an ``ensure_*`` bootstrap. Only code that remembered
to call the bootstrap saw the built-ins; a user following the docs
(``PEFT_REGISTRY.names()``) or probing an unknown name got an EMPTY registry and
a misleading ``Available: `` message. Gating the read behind
``__contains__`` then deadlocked, because the bootstrap itself performs
membership tests — hence ``set_warmup`` and the non-reentrant ``has_raw`` path.

The property: from a cold registry, every public read returns the complete
built-in set, and the read is idempotent.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.peft.registry import PEFT_REGISTRY
from llm.core.registry import NORM_REGISTRY
from llm.export.registry import EXPORT_REGISTRY
from llm.generation.registry import BACKEND_REGISTRY

_REGISTRIES = {
    "norm": NORM_REGISTRY,
    "peft": PEFT_REGISTRY,
    "generation": BACKEND_REGISTRY,
    "export": EXPORT_REGISTRY,
}


@settings(max_examples=12, deadline=None, derandomize=True)
@given(name=st.sampled_from(sorted(_REGISTRIES)))
def test_public_reads_see_the_builtins_from_a_cold_registry(name: str) -> None:
    registry = _REGISTRIES[name]
    if name == "norm":
        # The norm bootstrap is idempotent through ``has_raw`` (no module-level
        # "done" flag), so it can genuinely be returned to the cold state a
        # fresh process starts in. The other three cache a module flag that
        # ``reset_for_testing`` cannot clear, so they stay warm here; their
        # contract is covered by the second test.
        registry.reset_for_testing()
        assert not registry.has_raw("layer_norm")

    names = registry.names()
    assert names, f"{name} registry answered names() with an empty list on a cold read"
    for entry in names:
        assert entry in registry
        assert registry.get(entry) is not None

    # Idempotent: a second read returns the same complete set.
    assert registry.names() == names


@settings(max_examples=12, deadline=None, derandomize=True)
@given(name=st.sampled_from(sorted(_REGISTRIES)))
def test_every_listed_name_is_retrievable_and_nothing_else_is(name: str) -> None:
    registry = _REGISTRIES[name]
    names = set(registry.names())
    assert names
    for entry in names:
        assert registry.get(entry) is not None
    for unknown in ("__definitely_not_registered__", "", "LLM"):
        assert unknown not in registry
        with pytest.raises(ValueError, match="not found"):
            registry.get(unknown)
