"""Property tests for prefix-tuning layout, PTQ scale checks and generation bounds.

Bugs (all ``example-guard`` records converted in round 15):

* ``06d78951`` — prefix-tuning K/V reshape permuted the head and position axes:
  a bare ``.view`` reinterpreted the ``[pos, head, dim]`` buffer as
  ``[head, pos, dim]``, so with ``num_kv_heads > 1`` and ``prefix_len > 1`` every
  head attended to K/V computed from the wrong prefix positions. The fix
  reshapes to ``[pos][head][dim]`` and permutes the position/head axes.
* ``02b00617`` — ``QuantizedLinear.from_linear(per_channel=True, scale=scalar)``
  accepted a scalar scale and silently quantized per-tensor while declaring
  per-channel: a 0-dim tensor broadcasts to every row. A scalar (or a
  wrong-length tensor) must be rejected instead of silently mis-scaling.
* ``027b35e4`` — SmoothQuant's alpha search upcast ``x`` and ``w`` to fp32 but
  left ``bias`` fp16/bf16, so ``F.linear(fp32, fp32, fp16_bias)`` raised a dtype
  mismatch on any ``model.half()`` layer with ``search_alpha=True``.
* ``0c8f93d8`` — a scalar string ``until`` was split per character by a bare
  ``list(until)``, so ``_strip_stop_strings`` trimmed completions at the first
  occurrence of any single character (massive over-trimming).
* ``024fda0f`` — ``training.weight_decay`` was unconstrained: negative values
  reached ``torch.optim.AdamW`` from inside the optimizer constructor, and
  ``inf`` was accepted by torch and turned every weight into ``-inf`` on the
  first step.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from llm.core.attn.base import PrefixCapableAttention
from llm.quantization.ptq import QuantConfig, QuantizedLinear
from llm.quantization.smooth import _eval_layer_error
from llm.training.core.config import TrainingConfig


class _StubAttn(torch.nn.Module):
    def __init__(self, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, hidden_states, prefix_kv=None, **kwargs):
        return hidden_states


@settings(max_examples=40, deadline=None)
@given(
    num_heads=st.integers(min_value=1, max_value=4),
    head_dim=st.integers(min_value=1, max_value=6),
    prefix_len=st.integers(min_value=1, max_value=5),
)
def test_prefix_tuning_expand_maps_every_position_head_dim(num_heads: int, head_dim: int, prefix_len: int) -> None:
    """The expanded K/V must be indexed [batch, head, position, dim] exactly.

    The buggy bare ``view(1, num_kv_heads, prefix_len, head_dim)`` turns the
    row-major ``[pos][head][dim]`` buffer into ``[head][pos][dim]``, so for
    heads and positions whose flat index differs every element is wrong.
    """
    from llm.core.prefix_tuning import PrefixTuningAttention

    base = _StubAttn(num_kv_heads=num_heads, head_dim=head_dim)
    assert isinstance(base, PrefixCapableAttention)
    wrapper = PrefixTuningAttention(base, prefix_len=prefix_len, reparam_hidden=max(1, prefix_len))
    kv_dim = num_heads * head_dim
    flat = torch.arange(prefix_len * kv_dim, dtype=torch.float32).reshape(prefix_len, kv_dim)
    expanded_k, expanded_v = wrapper._expand_to_attn_shape(flat, flat.clone(), batch_size=2)

    assert tuple(expanded_k.shape) == (2, num_heads, prefix_len, head_dim)
    for head in range(num_heads):
        for pos in range(prefix_len):
            expected = flat[pos, head * head_dim : (head + 1) * head_dim]
            assert torch.equal(expanded_k[0, head, pos], expected), f"K head={head} pos={pos} misaligned"
            assert torch.equal(expanded_v[1, head, pos], expected), f"V head={head} pos={pos} misaligned"


@settings(max_examples=40, deadline=None)
@given(
    out_features=st.integers(min_value=1, max_value=8),
    in_features=st.integers(min_value=1, max_value=8),
    value=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
)
def test_per_channel_quantization_rejects_a_scalar_scale(out_features: int, in_features: int, value: float) -> None:
    """A scalar scale has no per-channel meaning and must fail fast.

    The pre-fix path broadcast the 0-dim scalar through ``as_tensor`` to every
    output row, silently quantizing per-tensor while still declaring
    per-channel.
    """
    config = QuantConfig(bits=8, per_channel=True)
    linear = torch.nn.Linear(in_features, out_features)
    with pytest.raises(ValueError, match="per_channel"):
        QuantizedLinear.from_linear(linear, config, scale=value)


@settings(max_examples=40, deadline=None)
@given(
    out_features=st.integers(min_value=1, max_value=6),
    in_features=st.integers(min_value=1, max_value=6),
    length=st.integers(min_value=0, max_value=3),
)
def test_per_channel_quantization_rejects_a_wrong_length_scale(
    out_features: int, in_features: int, length: int
) -> None:
    """A per-channel scale must have one value per output row."""
    if length == out_features:
        return
    config = QuantConfig(bits=8, per_channel=True)
    linear = torch.nn.Linear(in_features, out_features)
    with pytest.raises(ValueError, match="per output channel"):
        QuantizedLinear.from_linear(linear, config, scale=torch.ones(length))


@settings(max_examples=30, deadline=None)
@given(
    out_features=st.integers(min_value=1, max_value=4),
    in_features=st.integers(min_value=1, max_value=4),
    batch=st.integers(min_value=1, max_value=3),
    dtype=st.sampled_from([torch.float16, torch.bfloat16]),
)
def test_smoothquant_alpha_error_accepts_a_low_precision_bias(
    out_features: int, in_features: int, batch: int, dtype: torch.dtype
) -> None:
    """A half/bf16 bias must not raise a dtype mismatch in the alpha search.

    ``_eval_layer_error`` upcasts x and w to fp32; the pre-fix code passed the
    fp16/bf16 bias straight to ``F.linear``, which raised
    "self and mat2 must have the same dtype".
    """
    torch.manual_seed(0)
    w = torch.randn(out_features, in_features)
    act_max = torch.rand(in_features) + 0.1
    batches = [torch.randn(batch, in_features)]
    bias = torch.randn(out_features, dtype=dtype)

    error = _eval_layer_error(w, act_max, batches, 0.5, bias)
    assert math.isfinite(error)
    assert error >= 0.0


@settings(max_examples=30, deadline=None)
@given(
    tokens=st.integers(min_value=1, max_value=5),
)
def test_smoothquant_alpha_error_with_fp16_bias_matches_fp32(tokens: int) -> None:
    """Casting the bias is lossless: same reconstruction error as fp32 input."""
    torch.manual_seed(1)
    w = torch.randn(3, 4)
    act_max = torch.rand(4) + 0.1
    batches = [torch.randn(tokens, 4)]
    bias_fp16 = torch.randn(3, dtype=torch.float16)

    assert _eval_layer_error(w, act_max, batches, 0.25, bias_fp16) == _eval_layer_error(
        w, act_max, batches, 0.25, bias_fp16.float()
    )


@settings(max_examples=30, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.just(float("nan")),
    )
)
def test_training_weight_decay_must_be_finite_and_non_negative(bad: float) -> None:
    """Negative / non-finite weight decay must be rejected at config time.

    Pre-fix ``training.weight_decay`` was unconstrained: a negative value made
    torch's AdamW raise from inside the optimizer constructor, and ``inf`` was
    accepted and turned every weight into ``-inf`` on the first step.
    """
    with pytest.raises(ValidationError, match="weight_decay"):
        TrainingConfig(weight_decay=bad)


@settings(max_examples=30, deadline=None)
@given(
    good=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_training_weight_decay_accepts_finite_non_negative_values(good: float) -> None:
    assert TrainingConfig(weight_decay=good).weight_decay == good


class _CharTok:
    """Token id -> letter, with an EOS id that never appears in generation."""

    eos_token_id = 99
    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [1]

    def decode(self, ids: list[int]) -> str:
        return "".join("a" if i == 1 else "\u0000" for i in ids)


class _FixedModel:
    """Always emits token 1 ('a') — a deterministic lm_eval model stub."""

    max_seq_len = 32
    vocab_size = 16

    def __init__(self) -> None:
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._dummy])

    def eval(self):
        return self

    def __call__(self, input_ids, use_cache=None):
        bsz, seq = input_ids.shape
        logits = torch.full((bsz, seq, self.vocab_size), -10.0)
        logits[..., 1] = 10.0
        return logits


class _Req:
    def __init__(self, args) -> None:
        self.args = args


@pytest.fixture
def lm_eval_adapter(monkeypatch):
    """Import the adapter with a stand-in ``lm_eval`` when it is not installed."""
    import importlib.machinery
    import sys
    import types

    from llm.evaluation.harness import lm_eval_lm

    if not lm_eval_lm.LM_EVAL_AVAILABLE:
        for name, is_package in (
            ("lm_eval", True),
            ("lm_eval.api", True),
            ("lm_eval.api.model", False),
            ("lm_eval.tasks", False),
            ("lm_eval.evaluator", False),
        ):
            module = types.ModuleType(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_package)
            if is_package:
                module.__path__ = []
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(lm_eval_lm, "LM_EVAL_AVAILABLE", True)
    return lm_eval_lm


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    budget=st.integers(min_value=1, max_value=5),
    extra=st.integers(min_value=1, max_value=3),
)
def test_a_scalar_string_until_is_not_split_per_character(lm_eval_adapter, budget: int, extra: int) -> None:
    """A scalar ``until`` must be one stop string, not a list of characters.

    Pre-fix ``list(until)`` split ``"aaa..."`` into per-character stops: the
    first generated 'a' matched immediately and ``_strip_stop_strings`` cut at
    the first 'a', returning "". The fixed code keeps the whole string as one
    stop: with a stop longer than the generated text nothing is cut.
    """
    lm = lm_eval_adapter.LlamaLmEvalLM(_FixedModel(), _CharTok(), batch_size=1, max_length=32)
    until = "a" * (budget + extra)
    out = lm.generate_until([_Req(("ctx", {"until": until, "max_gen_toks": budget}))])
    assert out == ["a" * budget], f"scalar until was split per-character: {out!r}"
