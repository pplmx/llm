"""Property tests for config/decoder guards, PEFT refusal, RoPE positions and AdaLoRA.

Bugs:

* ``2f4c15dc`` — a sparse/streaming scheme combined with ``attn_impl='flash_attn'``
  was accepted, but flash_attn ignores ``attn_mask``: the mask was silently
  ignored and the model ran dense attention under a sparse config.
* ``eebb4bc9`` — a tokenizer whose vocabulary exceeds ``model.vocab_size`` trained
  until it emitted an out-of-range id: ``IndexError`` on CPU, a CUDA assertion
  (SIGABRT) on GPU, neither naming the vocabulary.
* ``8f04402e`` — ``apply_peft`` reported success on a model where the method
  adapted nothing (e.g. LoRA on a model whose linears were already replaced by
  quantized layers), so callers saved an "adapter" that was never applied.
* ``a59efa3a`` — ``_rope_positions`` returned a 0-d tensor ``start_pos``
  unchanged; RoPE then indexed its cos/sin table with a scalar and lost the
  sequence axis, failing later with an invalid reshape.
* ``73709db1`` — AdaLoRA's QR orthonormalization ran ``torch.linalg.qr`` in the
  base layer's half precision, which is not implemented on CPU, so an fp16/bf16
  model crashed on every forward/merge.
* ``74243aa2`` — ``orth_reg_loss`` penalised the QR-orthonormalized factors
  instead of the raw ``P``/``Q`` parameters, so a degenerate rank-1 matrix
  scored the same as an orthonormal one and the regularizer had no gradient.
"""

from __future__ import annotations

import types

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.adalora import AdaLoRALinear, _orthonormalize
from llm.core.attn.mha import MultiHeadAttention
from llm.core.peft.registry import apply_peft
from llm.models.config import ModelConfig
from llm.models.decoder import DecoderModel
from llm.training.core.config import Config
from llm.training.train import _check_tokenizer_fits_model_vocabulary

_SPARSE = {"kind": "streaming", "num_sink": 1, "window_size": 2}


@settings(max_examples=10, deadline=None)
@given(attn_impl=st.sampled_from(["mha", "mla"]))
def test_a_sparse_scheme_requires_a_backend_that_honours_the_mask(attn_impl: str) -> None:
    """flash_attn ignores the boolean sparse mask, so combining them must be refused."""
    model = DecoderModel(
        vocab_size=32,
        hidden_size=8,
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        max_seq_len=16,
        attn_impl=attn_impl,
        attn_sparse=_SPARSE,
    )
    assert model is not None

    with pytest.raises(NotImplementedError, match="flash_attn"):
        DecoderModel(
            vocab_size=32,
            hidden_size=8,
            num_layers=1,
            num_heads=2,
            num_kv_heads=2,
            max_seq_len=16,
            attn_impl="flash_attn",
            attn_sparse=_SPARSE,
        )


@settings(max_examples=50, deadline=None)
@given(model_vocab=st.integers(min_value=1, max_value=200), tokenizer_vocab=st.integers(min_value=1, max_value=200))
def test_a_tokenizer_larger_than_the_model_vocabulary_is_refused(model_vocab: int, tokenizer_vocab: int) -> None:
    config = Config(model=ModelConfig(vocab_size=model_vocab))
    tokenizer = types.SimpleNamespace(vocab_size=tokenizer_vocab)
    if tokenizer_vocab > model_vocab:
        with pytest.raises(ValueError, match=r"vocab_size"):
            _check_tokenizer_fits_model_vocabulary(config, tokenizer)
    else:
        _check_tokenizer_fits_model_vocabulary(config, tokenizer)


def test_an_opaque_tokenizer_skips_the_vocabulary_check() -> None:
    """No ``vocab_size`` attribute means nothing to compare; do not guess."""
    _check_tokenizer_fits_model_vocabulary(Config(model=ModelConfig(vocab_size=16)), object())


@settings(max_examples=10, deadline=None)
@given(adaptable=st.booleans())
def test_apply_peft_refuses_a_model_where_the_method_adapts_nothing(adaptable: bool) -> None:
    if adaptable:
        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        before = sum(parameter.numel() for parameter in model.parameters())
        returned = apply_peft(model, "lora")
        assert returned is model
        assert sum(parameter.numel() for parameter in model.parameters()) > before
    else:
        model = torch.nn.Sequential(torch.nn.Embedding(4, 4))
        with pytest.raises(ValueError, match=r"no nn.Linear"):
            apply_peft(model, "lora")


@settings(max_examples=30, deadline=None)
@given(batch=st.integers(min_value=1, max_value=3), seq=st.integers(min_value=1, max_value=4), base=st.integers(0, 6))
def test_rope_positions_handle_an_int_or_scalar_tensor_start(batch: int, seq: int, base: int) -> None:
    """A traced scalar must behave like the Python int the decode path passes."""
    attention = MultiHeadAttention(8, num_heads=2, include_norm_residual=False)
    device = torch.device("cpu")

    assert attention._rope_positions(batch, seq, None, device) is None
    expected = None if base == 0 else torch.arange(base, base + seq, dtype=torch.long).expand(batch, -1)
    for start in (base, torch.tensor(base)):
        positions = attention._rope_positions(batch, seq, start, device)
        if expected is None:
            assert positions is None
        else:
            assert torch.equal(positions, expected)

    grid = torch.arange(batch * seq, dtype=torch.long).reshape(batch, seq)
    assert torch.equal(attention._rope_positions(batch, seq, grid, device), grid)


@settings(max_examples=30, deadline=None)
@given(
    rows=st.integers(min_value=1, max_value=6),
    cols=st.integers(min_value=1, max_value=6),
    dtype=st.sampled_from([torch.float16, torch.bfloat16, torch.float32]),
)
def test_orthonormalization_works_in_low_precision(rows: int, cols: int, dtype: torch.dtype) -> None:
    """``linalg.qr`` has no Half/BFloat16 CPU kernel; upcast, then cast back."""
    matrix = torch.randn(rows, cols, dtype=dtype)
    factor = _orthonormalize(matrix)
    assert factor.dtype == dtype
    assert torch.isfinite(factor.float()).all()
    gram = factor.float().T @ factor.float()
    rank = min(rows, cols)
    tolerance = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4
    torch.testing.assert_close(gram, torch.eye(rank), atol=tolerance, rtol=0)


@settings(max_examples=30, deadline=None)
@given(scale=st.floats(min_value=0.2, max_value=3.0, allow_nan=False, allow_infinity=False))
def test_orth_reg_loss_penalises_the_raw_parameters(scale: float) -> None:
    """Scaling a raw singular vector must cost more than 0, unlike its QR factor."""
    layer = AdaLoRALinear(torch.nn.Linear(8, 6), init_rank=3)
    with torch.no_grad():
        layer.lora_P.copy_(torch.eye(6, 3) * scale)
        layer.lora_Q.copy_(torch.eye(3, 8))
    loss = float(layer.orth_reg_loss().item())
    if abs(scale - 1.0) < 1e-6:
        assert loss == pytest.approx(0.0, abs=1e-6)
    else:
        assert loss > 0.0, f"a raw P scaled by {scale} must not score as orthonormal"
