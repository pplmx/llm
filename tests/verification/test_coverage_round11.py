"""Round-11 coverage audit: distributed state-dict/pipeline edges, GPTQ
quantization edges, and ONNX generation-helper contracts.

Evidence for PP-3 (OPEN, DEF-9), STATE-1/STATE-2, QUANT-5/QUANT-6 and
ONNX-1/ONNX-2 in ``docs/verification/invariants.md``.

PP-3 is pinned with a strict xfail: the pipeline loss returns NaN for an
all-ignored batch and for ``scale <= 0`` instead of failing loud.

Run with::

    uv run --frozen pytest tests/verification/test_coverage_round11.py -q
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from llm.export.onnx import _cache_geometry, _model_context_window, _reject_rope_models_for_generation_export
from llm.quantization._gptq_layer import GPTQQuantizedLinear, _pack_4bit
from llm.quantization.awq import _group_quantize_dequant
from llm.quantization.gptq import GPTQConfig
from llm.training.distributed.parallel import (
    _align_state_dict_keys,
    _strip_compile_prefix,
    _strip_peft_adapter_state,
)
from llm.training.distributed.pipeline import lm_shift_loss

pytestmark = pytest.mark.quick


# ---------------------------------------------------------------------------
# PP-3 (open): pipeline loss must reject non-finite/all-ignored batches
# ---------------------------------------------------------------------------


def test_pp_3_pipeline_loss_rejects_all_ignored_targets_and_nonpositive_scale():
    """PP-3/DEF-9 fixed: label- and scale-contract checks run before CE.

    An all-``-100`` shifted-label tensor makes CE ``0/0``; a non-positive or
    non-finite accumulation scale divides by zero / flips the sign. The fix
    raises ``ValueError`` for both contracts before the schedule can feed NaN
    into backward, and leaves a healthy loss scaled exactly once. The guard is
    deliberately label/scale-based rather than ``isfinite(loss)`` — torch's
    pipeline metadata inference calls this loss with empty inference targets
    whose logits are all NaN (see LIMIT-PIPE-2). Lead regression counterpart:
    ``tests/training/distributed/test_pipeline_loss_guards.py`` (6 tests,
    guard 48).
    """
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    logits = torch.randn(2, 4, 5)
    all_ignored = torch.full((2, 4), -100, dtype=torch.long)
    with pytest.raises(ValueError, match="no valid next-token targets"):
        lm_shift_loss(logits, all_ignored, criterion)

    valid = torch.tensor([[1, 2, -100, -100], [3, 4, 0, -100]])
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale must be finite and > 0"):
            lm_shift_loss(logits, valid, criterion, scale=scale)

    unscaled = lm_shift_loss(logits, valid, criterion)
    scaled = lm_shift_loss(logits, valid, criterion, scale=4.0)
    assert torch.isfinite(scaled)
    assert torch.equal(scaled, unscaled / 4.0)

    # A length-1 sequence still has no next-token target and raises.
    with pytest.raises(ValueError, match="sequence length must be > 1"):
        lm_shift_loss(torch.randn(1, 1, 5), torch.tensor([[1]]), criterion)


# ---------------------------------------------------------------------------
# STATE-1: compile-prefix / FSDP expected-key namespace normalization
# ---------------------------------------------------------------------------


def test_state_1_compile_prefix_and_expected_key_alignment_are_namespace_bijections():
    """STATE-1: prefix normalization is value-preserving and reversible.

    ``_strip_compile_prefix`` removes ``_orig_mod.`` from every key when any key
    has it (mixed dicts normalize as a whole), leaves plain dicts untouched,
    and preserves values/identity. ``_align_state_dict_keys`` adds the prefix
    exactly when the expected namespace has it, strips it when only the state
    has it, and is a no-op when both agree; strip∘align returns the plain
    namespace. Enumerated over the four prefix combinations plus the empty dict.
    """
    plain = {"a": 1, "b": 2}
    prefixed = {"_orig_mod.a": 1, "_orig_mod.b": 2}
    mixed = {"_orig_mod.a": 1, "b": 2}

    assert _strip_compile_prefix(plain) is plain
    assert _strip_compile_prefix(prefixed) == plain
    assert _strip_compile_prefix(mixed) == {"a": 1, "b": 2}
    assert _strip_compile_prefix({}) == {}

    assert _align_state_dict_keys(plain, ["a", "b"]) == plain
    assert _align_state_dict_keys(prefixed, ["a", "b"]) == plain
    assert _align_state_dict_keys(plain, ["_orig_mod.a", "_orig_mod.b"]) == prefixed
    assert _align_state_dict_keys(prefixed, ["_orig_mod.a", "_orig_mod.b"]) == prefixed
    aligned = _align_state_dict_keys(plain, ["_orig_mod.a", "_orig_mod.b"])
    assert _strip_compile_prefix(aligned) == plain
    assert list(_align_state_dict_keys({}, ["_orig_mod.a"])) == []


# ---------------------------------------------------------------------------
# STATE-2: PEFT adapter namespace stripping
# ---------------------------------------------------------------------------


def test_state_2_peft_adapter_state_strip_is_precise_and_idempotent():
    """STATE-2: only adapter tensors/base_layer prefixes are removed.

    Base weights are renamed ``...base_layer.weight`` -> ``...weight``;
    ``lora_A``/``lora_B`` (and any ``.lora_`` tensor) are dropped because the
    adapter sidecar carries them; unrelated keys pass through with their values
    unchanged. A non-PEFT dict is returned unchanged; a second strip is a no-op.
    """
    state = {
        "blocks.0.base_layer.weight": "base-w",
        "blocks.0.base_layer.bias": "base-b",
        "blocks.0.lora_A": "a",
        "blocks.0.lora_B": "b",
        "lm_head.weight": "head",
        "blocks.1.self_attn.lora_alpha_tensor": "unused",
    }
    stripped = _strip_peft_adapter_state(state)
    assert stripped == {
        "blocks.0.weight": "base-w",
        "blocks.0.bias": "base-b",
        "lm_head.weight": "head",
    }
    assert _strip_peft_adapter_state(stripped) is stripped
    assert not any(".lora_" in key or ".base_layer." in key for key in stripped)
    plain = {"lm_head.weight": "head"}
    assert _strip_peft_adapter_state(plain) is plain


# ---------------------------------------------------------------------------
# QUANT-5: group quantization zero safety and config/pack validation
# ---------------------------------------------------------------------------


def test_quant_5_group_quantize_zero_safety_and_config_validation():
    """QUANT-5: zero groups dequantize to finite zeros; invalid configs fail.

    All-zero weights (all bits, per-channel and non-dividing group sizes) have
    a floored positive scale, so the output is exactly zero and finite — no
    ``0/0``. ``GPTQConfig`` rejects unsupported bits and a zero group size;
    ``_pack_4bit`` rejects odd lengths and values outside [0, 15].
    """
    for shape in ((2, 8), (3, 7), (1, 5)):
        zeros = torch.zeros(shape)
        for bits in (4, 8):
            for group_size in (-1, 2, 3, 4, 8):
                out = _group_quantize_dequant(zeros, bits, group_size)
                assert out.shape == shape
                assert torch.equal(out, torch.zeros(shape))
                assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="bits must be 4 or 8"):
        GPTQConfig(bits=3)
    with pytest.raises(ValueError, match="group_size"):
        GPTQConfig(bits=4, group_size=0)
    with pytest.raises(ValueError, match="even"):
        _pack_4bit(torch.zeros(3, dtype=torch.int8))
    with pytest.raises(ValueError, match=r"\[0, 15\]"):
        _pack_4bit(torch.full((4,), 16, dtype=torch.int8))


# ---------------------------------------------------------------------------
# QUANT-6: GPTQ layer zero-scale edge and geometry
# ---------------------------------------------------------------------------


def test_quant_6_gptq_zero_scale_is_finite_and_geometry_preserved():
    """QUANT-6: zero scales/zero weights produce finite zeros, correct shape.

    4-bit packed zeros (unsigned 8 = signed 0) and 8-bit zeros, with zero
    scales, dequantize to zeros for any row geometry; the output shape follows
    ``(..., in_features) -> (..., out_features)``. Asymmetric mode is refused.
    """
    identity = torch.eye(8)
    for bits in (4, 8):
        for group_size, scales_shape in ((-1, (2, 1)), (4, (2, 2)), (8, (2, 1))):
            if bits == 4:
                packed = _pack_4bit(torch.full((16,), 8, dtype=torch.int8))
            else:
                packed = torch.zeros(16, dtype=torch.int8)
            layer = GPTQQuantizedLinear(
                in_features=8,
                out_features=2,
                bias=False,
                weight_packed=packed,
                scales=torch.zeros(scales_shape),
                zeros=None,
                bits=bits,
                group_size=group_size,
                sym=True,
            )
            out = layer(identity)
            assert out.shape == (8, 2)
            assert torch.equal(out, torch.zeros(8, 2))
            assert torch.isfinite(out).all()

    asymmetric = GPTQQuantizedLinear(
        in_features=8,
        out_features=2,
        bias=False,
        weight_packed=torch.zeros(16, dtype=torch.int8),
        scales=torch.zeros(2, 1),
        zeros=None,
        bits=8,
        group_size=-1,
        sym=False,
    )
    with pytest.raises(NotImplementedError, match="Asymmetric"):
        asymmetric(identity)


# ---------------------------------------------------------------------------
# ONNX-1: context-window/cache-geometry helpers
# ---------------------------------------------------------------------------


def test_onnx_1_context_window_and_cache_geometry_contracts():
    """ONNX-1: generation helpers read only documented attributes and fail loud.

    ``_model_context_window`` reads ``max_seq_len`` from the model, a ``model``
    attribute, or a nested ``config.max_seq_len``; non-int/missing -> None.
    ``_cache_geometry`` returns ``(num_kv_heads, hidden_size // num_heads)`` and
    raises for no transformer blocks, no attention module, or missing
    num_kv_heads/num_heads/embedding_dim.
    """
    from llm.models.decoder import DecoderModel

    model = DecoderModel(vocab_size=32, hidden_size=8, num_layers=2, num_heads=2, num_kv_heads=1, max_seq_len=8)
    assert _model_context_window(model) == 8
    assert _cache_geometry(model) == (1, 4)

    class _Nested:
        def __init__(self, inner):
            self.model = inner

    assert _model_context_window(_Nested(model)) == 8

    class _Config:
        max_seq_len = 12

    class _WithConfig:
        config = _Config()

    assert _model_context_window(_WithConfig()) == 12
    assert _model_context_window(object()) is None

    with pytest.raises(ValueError, match="transformer_blocks"):
        _cache_geometry(nn.Linear(3, 3))

    class _NoAttention:
        transformer_blocks = (nn.Identity(),)

    with pytest.raises(ValueError, match="attention module"):
        _cache_geometry(_NoAttention())

    class _IncompleteAttention:
        num_kv_heads = 2

    class _IncompleteBlock:
        attention = _IncompleteAttention()

    class _IncompleteModel:
        transformer_blocks = (_IncompleteBlock(),)
        embedding_layer = None

    with pytest.raises(ValueError, match="cannot resolve"):
        _cache_geometry(_IncompleteModel())


# ---------------------------------------------------------------------------
# ONNX-2: RoPE generation-export rejection walks every layer
# ---------------------------------------------------------------------------


def _block(use_rope: bool):
    class _Attention:
        pass

    class _Block:
        pass

    attention = _Attention()
    attention.use_rope = use_rope
    block = _Block()
    block.attention = attention
    return block


def test_onnx_2_rope_generation_export_rejects_at_the_offending_layer():
    """ONNX-2: the two-graph generation export refuses any RoPE layer.

    The rejection walks all transformer blocks (not a single model flag), names
    the offending layer index, and leaves non-RoPE/empty-block models alone.
    Tested over a no-RoPE model, a first-layer RoPE model, and a model where
    only a later layer uses RoPE.
    """

    class _Model:
        def __init__(self, blocks):
            self.transformer_blocks = blocks

    _reject_rope_models_for_generation_export(_Model([_block(False), _block(False)]))
    with pytest.raises(ValueError, match="layer 0 uses rotary"):
        _reject_rope_models_for_generation_export(_Model([_block(True)]))
    with pytest.raises(ValueError, match="layer 1 uses rotary"):
        _reject_rope_models_for_generation_export(_Model([_block(False), _block(True)]))
    _reject_rope_models_for_generation_export(_Model([]))
    _reject_rope_models_for_generation_export(object())
