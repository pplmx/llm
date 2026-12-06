"""Whole model families, as a user would actually configure them.

Every option here has its own test somewhere, and the validators that guard
cross-field rules are exercised on one field at a time. What no test covered is
a *combination*: `use_rope` + `rms_norm` + bias-free is what every Llama-family
checkpoint looks like, and it is the shape whose interactions matter (the RoPE
validator checks `attn_impl`, the bias flags change which weights exist, the
norm choice changes the state-dict keys).

These build, run a forward and a backward, and assert the model really carries
the flags it was given — so a plumbing change that silently drops one (the class
of defect this repo has hit repeatedly) fails here rather than in a user's run.
"""

from __future__ import annotations

import pytest
import torch

from llm.models.config import ModelConfig
from llm.models.decoder import DecoderModel
from llm.runtime.model_factory import decoder_kwargs_from_config

pytestmark = pytest.mark.quick

#: Configurations named after the model families they resemble. Each is a
#: combination a user would plausibly write, not a synthetic cross-product.
ARCHITECTURES: dict[str, dict] = {
    # RoPE + RMSNorm + SwiGLU + no biases: the Llama / Mistral shape.
    "llama": {
        "use_rope": True,
        "norm_impl": "rms_norm",
        "norm_first": True,
        "use_glu": True,
        "qkv_bias": False,
        "mlp_bias": False,
        "lm_head_bias": False,
    },
    # Same, plus sliding-window attention (Mistral).
    "mistral": {
        "use_rope": True,
        "norm_impl": "rms_norm",
        "use_glu": True,
        "window_size": 8,
        "qkv_bias": False,
        "mlp_bias": False,
        "lm_head_bias": False,
    },
    # Additive positions, LayerNorm, ungated MLP: the GPT shape.
    "gpt": {"use_rope": False, "norm_impl": "layer_norm", "norm_first": True, "use_glu": False},
    # Post-LN ordering, which changes where the residual lands.
    "post_ln": {"use_rope": True, "norm_impl": "layer_norm", "norm_first": False},
    # GQA: fewer KV heads than query heads.
    "gqa_rope": {"use_rope": True, "num_kv_heads": 2, "use_glu": True},
    # ALiBi instead of RoPE (BLOOM-style).
    "alibi": {"use_alibi": True, "attn_impl": "mha", "norm_impl": "layer_norm"},
    # Sparse attention layered on RoPE.
    "sparse_rope": {"use_rope": True, "attn_sparse": {"kind": "longformer", "window_size": 4}},
    # Sparse mixture-of-experts.
    "moe": {"num_experts": 4, "top_k": 2, "use_rope": True},
}


def _build(overrides: dict) -> DecoderModel:
    config = ModelConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, max_seq_len=16, **overrides)
    return DecoderModel(**decoder_kwargs_from_config(config))


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_the_configuration_is_accepted(name: str):
    """The validators must not contradict each other on a real combination."""
    config = ModelConfig(
        vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, max_seq_len=16, **ARCHITECTURES[name]
    )

    assert config.vocab_size == 64


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_the_model_builds_and_trains(name: str):
    """Forward and backward, because a config alone does not prove the wiring."""
    model = _build(ARCHITECTURES[name]).train()
    ids = torch.randint(0, 64, (2, 16))

    loss = model(ids).float().pow(2).mean()
    loss.backward()

    assert torch.isfinite(loss), f"{name}: loss is not finite"


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_the_model_carries_the_flags_it_was_given(name: str):
    """A flag that silently fails to reach the model is the recurring defect here.

    Measured before: `use_rope` and `norm_impl` were both dropped on the
    config-to-model path at different times, and `try / except` around a
    `hasattr` would have hidden it — so each flag is read back off the built
    object.
    """
    overrides = ARCHITECTURES[name]
    model = _build(overrides)

    for flag in ("use_rope", "use_alibi", "norm_impl", "norm_first", "window_size", "attn_sparse"):
        if flag in overrides:
            assert getattr(model, flag) == overrides[flag], f"{name}: {flag} was not carried through"

    for flag in ("qkv_bias", "mlp_bias", "lm_head_bias"):
        if flag in overrides:
            assert getattr(model, flag) == overrides[flag], f"{name}: {flag} was not carried through"


def test_the_bias_flags_actually_change_the_state_dict():
    """A bias flag that does not change the weights is inert.

    Scoped to the three flags' own tensors: LayerNorm carries its own bias,
    which is governed by ``norm_impl`` (RMSNorm has none, LayerNorm does), so a
    blanket "no ``.bias`` anywhere" assertion would be testing the wrong thing.
    """
    biased = _build({}).state_dict()
    unbiased = _build({"qkv_bias": False, "mlp_bias": False, "lm_head_bias": False}).state_dict()

    governed = ("qkv_proj.bias", "fc1.bias", "fc2.bias", "lm_head.bias")
    assert any(key.endswith(governed) for key in biased), "the control has no bias tensors at all"
    assert not any(key.endswith(governed) for key in unbiased), (
        f"a bias flag did not remove its tensors: {[k for k in unbiased if k.endswith(governed)][:3]}"
    )


def test_the_glu_flag_actually_changes_the_state_dict():
    """`use_glu` must add `gate_proj` tensors, not merely be stored."""
    gated = _build({"use_glu": True}).state_dict()
    ungated = _build({"use_glu": False}).state_dict()

    assert any("gate_proj" in key for key in gated)
    assert not any("gate_proj" in key for key in ungated)


def test_rms_norm_has_no_bias_where_layer_norm_does():
    """The norm choice changes the state-dict keys, which is why it must persist."""
    rms = _build({"norm_impl": "rms_norm"}).state_dict()
    layer = _build({"norm_impl": "layer_norm"}).state_dict()

    assert not any(key.startswith("transformer_blocks.0.norm1.bias") for key in rms)
    assert any(key.startswith("transformer_blocks.0.norm1.bias") for key in layer)
