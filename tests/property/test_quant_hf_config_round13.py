"""Property tests for GGUF quantizers, HF config persistence and dtype sniffing.

Bugs:

* ``82cf5d31`` — a constant-valued block quantized to zero for Q4_K/Q2_K/Q5_K:
  the generic ``d = span / (15 * 63)`` has no range to work with, so ``d`` and
  ``dmin`` were 0 and every level collapsed. Measured: a constant ``3.5`` block
  round-tripped to ``0.0``.
* ``cc202f47`` — the Q3_K writer derived each group's scale from the *transposed*
  index order, i.e. a different group's data, giving up to ~100% error.
* ``27b7e8fb`` / ``caadede8`` / ``19ca2ee8`` — the HF publisher dropped
  ``norm_impl``, sliding-window size and bias flags from ``config.json``; a
  save->load roundtrip then rebuilt an RMSNorm model as LayerNorm, ran a
  windowed model full-context, or gave a bias-free model random biases.
* ``fdc60049`` — the published ``torch_dtype`` sniff read
  ``model.lm_head.weight.dtype`` unconditionally; a quantized model replaced
  the head with an integer-weight layer that has no ``weight`` attribute, so
  save_pretrained crashed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.compat.hf_publisher import _build_hf_config, _model_weight_dtype
from llm.export.gguf.quant import _k_block_scales, dequantize_q3_k, quantize_q3_k
from llm.models.decoder import DecoderModel


@settings(max_examples=20, deadline=None)
@given(value=st.floats(min_value=0.1, max_value=100.0))
def test_a_constant_positive_block_keeps_its_value(value: float) -> None:
    groups = np.full((8, 32), value, dtype=np.float32)
    dval, dminval, spans = _k_block_scales(groups)
    assert spans.max() == 0.0
    assert dval > 0.0, "a constant positive block needs a span term, not the all-zero encoding"
    assert dminval == 0.0
    # d * sc * q decodes the constant exactly (sc = 1, q = 15).
    assert dval * 1.0 * 15.0 == pytest.approx(value, rel=1e-6)


@settings(max_examples=20, deadline=None)
@given(value=st.floats(min_value=0.1, max_value=100.0))
def test_a_constant_negative_block_keeps_its_value(value: float) -> None:
    groups = np.full((8, 32), -value, dtype=np.float32)
    dval, dminval, spans = _k_block_scales(groups)
    assert spans.max() == 0.0
    assert dval == 0.0
    assert dminval > 0.0
    # -dmin * m decodes the constant exactly (m = 63).
    assert -dminval * 63.0 == pytest.approx(-value, rel=1e-6)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_the_q3_k_roundtrip_is_accurate_per_group(seed: int) -> None:
    data = (np.random.default_rng(seed).random(256, dtype=np.float32) - 0.5) * 4.0
    decoded = dequantize_q3_k(quantize_q3_k(data), 256)
    error = float(np.abs(decoded - data).max())
    scale = float(np.abs(data).max())
    assert error <= 0.22 * scale, f"Q3_K error {error:.3f} exceeds the 3-bit step for scale {scale:.3f}"


@settings(max_examples=10, deadline=None)
@given(norm_impl=st.sampled_from(["layer_norm", "rms_norm"]))
def test_the_hf_config_persists_the_norm_impl(norm_impl: str) -> None:
    model = DecoderModel(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=16,
        norm_impl=norm_impl,
    )
    assert _build_hf_config(model)["norm_impl"] == norm_impl


@settings(max_examples=10, deadline=None)
@given(window_size=st.integers(min_value=2, max_value=16))
def test_the_hf_config_persists_the_sliding_window(window_size: int) -> None:
    model = DecoderModel(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=16,
        window_size=window_size,
    )
    assert _build_hf_config(model)["sliding_window"] == window_size


@settings(max_examples=10, deadline=None)
@given(bias=st.booleans())
def test_the_hf_config_persists_every_bias_flag(bias: bool) -> None:
    model = DecoderModel(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=16,
        qkv_bias=bias,
        mlp_bias=bias,
        lm_head_bias=bias,
    )
    config = _build_hf_config(model)
    assert config["qkv_bias"] is bias
    assert config["mlp_bias"] is bias
    assert config["lm_head_bias"] is bias


class _IntegerWeightHead(torch.nn.Module):
    """Stands in for a quantized lm_head: integer weights, no ``weight`` attribute."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight_quantized", torch.zeros(4, 4, dtype=torch.int8))


class _QuantizedModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm_head = _IntegerWeightHead()
        self.embedding_layer = torch.nn.Module()
        self.embedding_layer.token_embeddings = torch.nn.Embedding(4, 4).half()


def test_the_published_dtype_falls_back_to_the_embedding_for_a_quantized_head() -> None:
    model = _QuantizedModel()
    assert _model_weight_dtype(model) == torch.float16


def test_the_published_dtype_follows_a_dense_lm_head() -> None:
    model = DecoderModel(vocab_size=16, hidden_size=8, num_layers=1, num_heads=1, max_seq_len=16)
    assert _model_weight_dtype(model) == model.lm_head.weight.dtype
