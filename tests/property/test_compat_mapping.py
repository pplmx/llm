"""Property tests for the HuggingFace config mapping (compat loader).

Bugs (guards ``embedding-scale-flag`` and ``use-alibi-read-back``; commit
``bb7ba6f6``):

* ``weight_mapping.get_config_mapping`` did not read ``scale_embeddings`` or
  ``use_alibi`` back from a published HF config. An ALiBi model reloaded with
  ALiBi off, RoPE off and sinusoidal PE skipped — no positional information at
  all — while every tensor still matched by shape. An embedding-scale model
  reloaded with the scale off, so the residual stream entered layer 0 at a
  different magnitude with no error.
* ``norm_impl`` defaulted to ``layer_norm`` for an external checkpoint. Llama /
  Mistral / Qwen / Mixtral all carry ``rms_norm_eps`` and use RMSNorm; rebuilding
  them as LayerNorm added bias parameters the checkpoint does not have, which
  ``strict=False`` left at random init.
"""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.compat.weight_mapping import get_config_mapping


@settings(max_examples=40, deadline=None)
@given(value=st.booleans())
def test_embedding_scale_flag_is_honoured(value: bool) -> None:
    """An explicitly persisted flag must come back unchanged; absence means False."""
    mapped = get_config_mapping({"scale_embeddings": value})
    assert mapped["scale_embeddings"] is value
    # External checkpoints carry no such key; the HF convention is no scaling.
    assert get_config_mapping({})["scale_embeddings"] is False


@settings(max_examples=40, deadline=None)
@given(value=st.booleans())
def test_alibi_flag_is_honoured(value: bool) -> None:
    """Dropping the flag silently reloads an ALiBi model with no position encoding."""
    mapped = get_config_mapping({"use_alibi": value})
    assert mapped["use_alibi"] is value
    assert get_config_mapping({})["use_alibi"] is False


@settings(max_examples=60, deadline=None)
@given(
    explicit=st.one_of(st.none(), st.sampled_from(["rms_norm", "layer_norm"])),
    has_rms_marker=st.booleans(),
)
def test_norm_impl_is_inferred_from_the_rms_marker(explicit: str | None, has_rms_marker: bool) -> None:
    """An external RMSNorm checkpoint must not be rebuilt as LayerNorm."""
    config: dict[str, Any] = {}
    if explicit is not None:
        config["norm_impl"] = explicit
    if has_rms_marker:
        config["rms_norm_eps"] = 1e-6
    expected = explicit if explicit is not None else ("rms_norm" if has_rms_marker else "layer_norm")
    assert get_config_mapping(config)["norm_impl"] == expected


@settings(max_examples=40, deadline=None)
@given(st.booleans(), st.sampled_from(["rms_norm", "layer_norm"]))
def test_an_explicit_norm_impl_always_wins(has_rms_marker: bool, explicit: str) -> None:
    """Our own publisher persists the explicit flag; inference is for externals only."""
    config = {"norm_impl": explicit}
    if has_rms_marker:
        config["rms_norm_eps"] = 1e-6
    assert get_config_mapping(config)["norm_impl"] == explicit
