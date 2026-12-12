"""DEF-10: mixed compiled/plain state-dict keys must not overwrite silently.

``_strip_compile_prefix({"_orig_mod.a": 1, "a": 2})`` used a dict comprehension:
both keys mapped to ``"a"`` and one value was silently dropped. Loading such a
checkpoint reports success but leaves a parameter missing. Normalization now
rejects the ambiguous namespace with the conflicting key in the message.
"""

from __future__ import annotations

import pytest

from llm.training.distributed.parallel import _align_state_dict_keys, _strip_compile_prefix

pytestmark = pytest.mark.quick


def test_strip_rejects_duplicate_compiled_and_plain_keys() -> None:
    with pytest.raises(ValueError, match=r"conflicting compiled/plain keys for 'a'"):
        _strip_compile_prefix({"_orig_mod.a": 1, "a": 2})


def test_align_rejects_duplicate_compiled_and_plain_keys() -> None:
    with pytest.raises(ValueError, match=r"conflicting compiled/plain keys for 'a'"):
        _align_state_dict_keys({"_orig_mod.a": 1, "a": 2}, ["a"])


def test_unique_mixed_namespace_still_normalizes() -> None:
    mixed = {"_orig_mod.a": 1, "b": 2}

    assert _strip_compile_prefix(mixed) == {"a": 1, "b": 2}
    assert _align_state_dict_keys(mixed, ["a", "b"]) == {"a": 1, "b": 2}
    assert _align_state_dict_keys(mixed, ["_orig_mod.a", "_orig_mod.b"]) == {"_orig_mod.a": 1, "_orig_mod.b": 2}


def test_values_are_preserved_by_normalization() -> None:
    sentinel = object()
    assert _strip_compile_prefix({"_orig_mod.x": sentinel}) == {"x": sentinel}
    assert _align_state_dict_keys({"x": sentinel}, ["_orig_mod.x"]) == {"_orig_mod.x": sentinel}
