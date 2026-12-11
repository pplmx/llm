"""Property tests for the HF architecture detection and config mapping.

Bugs:

* commit ``15b26343`` — ``detect_architecture`` routed ``qwen2_moe`` onto the
  DENSE Qwen2 rules (dropping every expert/router tensor) and ``qwen3`` onto the
  Qwen1 GPT-style rules, so both loaded from random init with warnings only.
* commit ``dc991088`` — ``get_weight_mapping`` silently fell back to Llama
  naming for the ``mixtral``/``unknown`` sentinels, mis-mapping every MoE/expert
  tensor instead of refusing.
* commit ``10ce123f`` — ``get_config_mapping`` dropped ``hidden_act``, so a
  gelu-trained model was rebuilt with silu across save → load with no error.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from llm.compat.weight_mapping import detect_architecture, get_config_mapping, get_weight_mapping

_ACTIVATIONS = st.sampled_from(["gelu", "relu", "silu", "leaky_relu"])


@settings(max_examples=40, deadline=None)
@given(activation=_ACTIVATIONS)
def test_hidden_act_is_mapped_to_the_mlp_activation(activation: str) -> None:
    assert get_config_mapping({"hidden_act": activation})["mlp_activation"] == activation
    # Real Llama/Mistral default to silu; an external checkpoint without the key
    # must not fall back to gelu.
    assert get_config_mapping({})["mlp_activation"] == "silu"


_FAMILY_CASES = st.sampled_from(
    [
        ("llama", "llama"),
        ("llama2", "llama"),
        ("llama-3.1", "llama"),
        ("mixtral", "mixtral"),
        ("mixtral-8x7b", "mixtral"),
        ("mistral", "mistral"),
        ("mistral-7b", "mistral"),
        ("qwen2", "qwen2"),
        ("qwen2-7b", "qwen2"),
        ("qwen", "qwen"),
        ("qwen-7b", "qwen"),
        ("gpt2", "unknown"),
        ("gemma", "unknown"),
        ("baichuan", "unknown"),
    ]
)


@settings(max_examples=40, deadline=None)
@given(_FAMILY_CASES)
def test_known_model_types_route_to_their_family(case: tuple[str, str]) -> None:
    """Each supported family keeps its mapping; unsupported ones are distinguishable."""
    model_type, expected = case
    assert detect_architecture({"model_type": model_type}) == expected


@settings(max_examples=30, deadline=None)
@given(
    model_type=st.sampled_from(
        ["qwen2_moe", "qwen2moe", "qwen3", "qwen3_moe", "qwen3moe"],
    )
)
def test_unsupported_qwen_variants_are_not_silently_mapped(model_type: str) -> None:
    """A MoE/HF variant must be refused loudly, not treated as its dense sibling."""
    assert detect_architecture({"model_type": model_type}) == "unknown"


_ARCHITECTURES = st.one_of(
    st.sampled_from(["mixtral", "unknown", "llama", "mistral", "qwen", "qwen2"]),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12),
)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(architecture=_ARCHITECTURES)
@example(architecture="mixtral")
@example(architecture="unknown")
def test_unsupported_sentinels_refuse_a_weight_mapping(architecture: str) -> None:
    """Every architecture either has a mapping or fails loud; MoE sentinels never get Llama rules."""
    if architecture in {"mixtral", "unknown"}:
        with pytest.raises(KeyError, match="no weight mapping"):
            get_weight_mapping(architecture)
    else:
        mapping = get_weight_mapping(architecture)
        assert mapping, f"{architecture!r} produced an empty mapping"
        assert all(isinstance(value, str) for value in mapping.values())
