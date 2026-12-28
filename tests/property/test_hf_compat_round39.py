"""Property tests for HF architecture detection, weight-role mapping, tied embeddings and MLA roundtrip.

Bugs (all ``example-guard`` records converted in round 39):

* ``7b54e183`` — ``detect_architecture`` collapsed ``mixtral`` into dense
  ``mistral`` and ``from_pretrained`` loaded it with every expert/router tensor
  dropped. Mixtral is now detected distinctly and rejected by the loader.
* ``fb4e84c3`` — unknown ``model_type`` (gpt2, gemma, ...) defaulted to the
  llama mapping while every unmapped weight stayed random-init. Unknown
  architectures now map to ``"unknown"`` and are refused.
* ``9926a23e`` — HF ``gate_proj`` is the activated path and ``up_proj`` the
  multiplier, while our GLU MLP calls them ``fc1`` (activated) and
  ``gate_proj`` (multiplier). Mapping by NAME swapped the roles; mapping is
  now by ROLE (gate_proj -> fc1, up_proj -> gate_proj).
* ``5de1f6c4`` — tied-embedding checkpoints ship no ``lm_head.weight`` and
  the HF ``attention_bias`` key maps onto qkv/mlp/lm_head biases. The loader
  now copies tied embeddings into the head and maps ``attention_bias``.
* ``fda8cfb2`` — ``save_pretrained`` did not persist ``attn_impl`` and the
  mapping lacked MLA tensors, so an MLA model rebuilt as MHA with every MLA
  tensor dropped. Both are now persisted/mapped.
"""

from __future__ import annotations

import json

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=8, deadline=None)
@given(
    model_type=st.sampled_from(
        ["mixtral", "mixtral-8x7b", "qwen2_moe", "qwen2moe", "qwen3", "qwen3_moe", "gpt2", "gemma", "baichuan"]
    )
)
def test_unsupported_architectures_are_detected_distinctly(model_type: str) -> None:
    """MoE and unknown model_types must not silently map to a dense architecture."""
    from llm.compat.weight_mapping import detect_architecture

    arch = detect_architecture({"model_type": model_type})
    if "mixtral" in model_type:
        assert arch == "mixtral"
    else:
        assert arch == "unknown", f"{model_type} must map to 'unknown', got {arch!r}"
    assert arch not in ("llama", "mistral", "qwen", "qwen2")


@settings(max_examples=6, deadline=None)
@given(model_type=st.sampled_from(["llama", "mistral", "qwen", "qwen2"]))
def test_supported_architectures_are_not_rejected(model_type: str) -> None:
    """The supported dense families keep their architecture token (not unknown/mixtral)."""
    from llm.compat.weight_mapping import detect_architecture

    arch = detect_architecture({"model_type": model_type})
    assert arch == model_type
    assert arch not in ("mixtral", "unknown")


@settings(max_examples=6, deadline=None)
@given(hidden=st.sampled_from([8, 16, 32]))
def test_from_pretrained_rejects_mixtral_and_unknown(hidden: int) -> None:
    """from_pretrained must refuse mixtral and unknown configs loudly."""
    import tempfile
    from pathlib import Path

    from llm.compat.hf_loader import from_pretrained

    for model_type, expected in (("mixtral", "Mixtral"), ("gpt2", "not supported")):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": model_type,
                        "hidden_size": hidden,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 2,
                        "vocab_size": 32,
                    }
                )
            )
            with pytest.raises((NotImplementedError, ValueError), match=expected):
                from_pretrained(str(p), device="cpu", dtype=torch.float32)


def test_hf_gate_up_map_by_role_not_name() -> None:
    """HF gate_proj is the ACTIVATED path (our fc1); up_proj is the multiplier."""
    from llm.compat.weight_mapping import get_weight_mapping

    mapping = get_weight_mapping("llama")
    assert "model.layers.{layer}.mlp.gate_proj.weight" in mapping
    assert mapping["model.layers.{layer}.mlp.gate_proj.weight"] == "transformer_blocks.{layer}.mlp.fc1.weight"
    assert mapping["model.layers.{layer}.mlp.up_proj.weight"] == "transformer_blocks.{layer}.mlp.gate_proj.weight"
    # Both mappings differ (role swap would make them identical/shared).
    assert mapping["model.layers.{layer}.mlp.gate_proj.weight"] != mapping["model.layers.{layer}.mlp.up_proj.weight"]


@settings(max_examples=6, deadline=None)
@given(attention_bias=st.booleans())
def test_attention_bias_maps_to_bias_flags(attention_bias: bool) -> None:
    """HF ``attention_bias`` feeds qkv/mlp/lm_head bias defaults."""
    from llm.compat.weight_mapping import get_config_mapping

    mapped = get_config_mapping({"attention_bias": attention_bias})
    assert mapped["qkv_bias"] is attention_bias
    assert mapped["mlp_bias"] is attention_bias
    assert mapped["lm_head_bias"] is attention_bias
    # Our own explicit flags take precedence over attention_bias.
    explicit = get_config_mapping({"qkv_bias": True, "attention_bias": False})
    assert explicit["qkv_bias"] is True


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(vocab=st.sampled_from([32, 64]))
def test_tied_checkpoint_copies_embeddings_into_lm_head(tmp_path, vocab: int) -> None:
    """A tied checkpoint (no lm_head.weight) must load the embedding into the head."""
    from llm.compat.hf_loader import from_pretrained
    from llm.compat.hf_publisher import save_pretrained
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    torch.manual_seed(0)
    model = DecoderModel(
        **decoder_model_kwargs(
            vocab_size=vocab,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            intermediate_size=32,
            max_seq_len=32,
            attn_impl="mha",
            mlp_impl="mlp",
        )
    )
    save_pretrained(model, tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["tie_word_embeddings"] = True
    config_path.write_text(json.dumps(config))
    weights_path = tmp_path / "model.safetensors"
    if not weights_path.exists():
        pytest.skip("safetensors not available")
    from safetensors.torch import load_file, save_file

    state_dict = dict(load_file(str(weights_path)))
    state_dict.pop("lm_head.weight", None)
    save_file(state_dict, str(weights_path))

    reloaded = from_pretrained(str(tmp_path), device="cpu", dtype=torch.float32)
    assert torch.equal(reloaded.lm_head.weight.data, reloaded.embedding_layer.token_embeddings.weight.data)


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(flag=st.booleans())
def test_mla_roundtrip_preserves_attn_impl(tmp_path, flag: bool) -> None:
    """save_pretrained -> from_pretrained must rebuild an MLA model as MLA."""
    from llm.compat.hf_loader import from_pretrained
    from llm.compat.hf_publisher import save_pretrained
    from llm.core.attn.mla import MultiLatentAttention
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    torch.manual_seed(0)
    model = DecoderModel(
        **decoder_model_kwargs(
            vocab_size=32,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            intermediate_size=32,
            max_seq_len=32,
            attn_impl="mla",
            mlp_impl="mlp",
            use_glu=flag,
        )
    )
    model.eval()
    save_pretrained(model, tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config.get("attn_impl") == "mla"
    reloaded = from_pretrained(str(tmp_path), device="cpu", dtype=torch.float32)
    assert isinstance(reloaded.transformer_blocks[0].self_attn, MultiLatentAttention)
