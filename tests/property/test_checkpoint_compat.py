"""Property tests for checkpoint sidecar compatibility and stem resolution.

Bugs (guards ``dotted-stem``, ``legacy-sidecar-rule``, ``attn-sparse-guarded``
and ``padding-idx-is-recorded``; commits ``7ceeee13``, ``f9b4759f``,
``b094bcd8`` and ``56e7e5fc``):

* resolving a checkpoint name with ``Path.with_suffix`` truncated at the LAST
  dot, so ``run.2026-12-05.pt`` became ``run.pt`` and the migration wrote a trio
  the loader could not find (``--in-place`` then deleted the only copy);
* a sidecar that predates a compat field was skipped silently, so a resume over
  a changed behavioural flag loaded weights into a different function;
* ``padding_idx`` was model state (``nn.Embedding`` zeroes the row and freezes
  its gradient) but had no field in the sidecar mapping.

The properties are the documented contracts of those helpers, checked over
arbitrary names, fields and values rather than one example each.
"""

from __future__ import annotations

from typing import Any

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from llm.checkpoint.format import (
    _CONFIG_COMPAT_FIELDS,
    _LEGACY_VALUE_FOR_ABSENT_FIELD,
    _MISSING,
    _model_config_mismatches,
    _resolve_checkpoint_paths,
)
from llm.runtime.model_factory import decoder_kwargs_from_config
from llm.training.core.config import ModelConfig

_SUFFIXES = (".safetensors", ".meta.json", ".extra_state.pt", ".pt")


@settings(max_examples=80, deadline=None)
@given(
    stem=st.text(alphabet="abcXYZ0123456789._-", min_size=1, max_size=14),
    suffix=st.sampled_from(_SUFFIXES),
)
def test_dotted_checkpoint_stems_are_never_truncated(stem: str, suffix: str) -> None:
    """Every sidecar of a checkpoint must share the caller's exact stem."""
    assume(stem.strip(".") != "")
    legacy, safetensors, meta, extra_state = _resolve_checkpoint_paths(stem + suffix)
    expected = {
        stem + ".pt": legacy,
        stem + ".safetensors": safetensors,
        stem + ".meta.json": meta,
        stem + ".extra_state.pt": extra_state,
    }
    for name, path in expected.items():
        assert path.name == name, f"{stem + suffix!r} resolved to {path.name!r}, expected {name!r}"
    bare = _resolve_checkpoint_paths(stem)
    assert bare[0].name == stem + ".pt", f"bare stem {stem!r} lost its dots: {bare[0].name!r}"


@settings(max_examples=80, deadline=None)
@given(field=st.sampled_from(sorted(_LEGACY_VALUE_FOR_ABSENT_FIELD)))
def test_a_sidecar_without_an_optional_field_still_compares_it(field: str) -> None:
    """A missing behavioural field means "the then-default", not "unknown"."""
    assert field in _CONFIG_COMPAT_FIELDS, f"{field} is no longer compared, so its legacy value is dead"
    legacy = _LEGACY_VALUE_FOR_ABSENT_FIELD[field]
    if legacy is _MISSING:
        # Shape fields: a real difference is refused by the state-dict load.
        assert _model_config_mismatches({field: "changed-shape"}, {}) == {}
        return
    assert _model_config_mismatches({field: legacy}, {}) == {}, f"legacy value {legacy!r} reported as a mismatch"
    mismatch = _model_config_mismatches({field: "changed-behaviour"}, {})
    assert field in mismatch, f"an absent {field!r} sidecar value did not report a changed expectation"


def test_every_compared_field_has_a_legacy_rule() -> None:
    """Adding a compat field without deciding how old sidecars read it is a hole."""
    missing = [field for field in _CONFIG_COMPAT_FIELDS if field not in _LEGACY_VALUE_FOR_ABSENT_FIELD]
    assert not missing, f"compat fields with no legacy rule: {missing}"
    unused = [field for field in _LEGACY_VALUE_FOR_ABSENT_FIELD if field not in _CONFIG_COMPAT_FIELDS]
    assert not unused, f"legacy rules for fields that are never compared: {unused}"


@settings(max_examples=40, deadline=None)
@given(padding_idx=st.one_of(st.none(), st.integers(min_value=0, max_value=31)))
def test_padding_idx_reaches_the_decoder_constructor(padding_idx: int | None) -> None:
    """``padding_idx`` is model state, so it must be in the mapped kwargs."""
    config = ModelConfig(padding_idx=padding_idx)
    kwargs: dict[str, Any] = decoder_kwargs_from_config(config)
    assert "padding_idx" in kwargs, "the decoder kwargs dropped padding_idx, so a checkpoint cannot record it"
    assert kwargs["padding_idx"] == padding_idx
    assert "padding_idx" in _CONFIG_COMPAT_FIELDS
