"""Property tests for RMSNorm precision, reward harvesting, quantization guards and sdpA masks.

Bugs:

* ``eca728ce`` — RMSNorm accumulated the mean square in the layer's own dtype.
  For fp16, ``x.pow(2)`` overflows past |x| ~ 256 (max 65504), the mean-square
  becomes inf and the layer collapses to all-zeros with no error.
* ``6e5d2583`` — ``RewardModel`` harvested the last non-padding hidden state via
  ``attention_mask.sum(dim=1) - 1``; a fully-masked row yields ``-1``, which
  Python indexes as the LAST element, so the padding token was rewarded
  silently.
* ``ef7537ce`` — AWQ/GPTQ accepted non-finite weights; one NaN survived into the
  packed scales and the quantized layer returned NaN for ~3% of its outputs.
* ``a2b99c55`` — GPTQ used ``config.group_size`` for the divisibility check
  instead of the effective (clamped) group size, so a group larger than the row
  — a legitimate single-group config — was rejected.
* ``9fe6e479`` — quantized layer forwards returned fp32 into half-precision
  residual streams; ``nn.Linear`` returns the input dtype, and a drop-in
  replacement must too.
* ``9a00c90c`` — the sdpA complex path (causal + caller mask / window) silently
  dropped a float additive mask, so the caller's mask was ignored.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.attn.sdpa import sdpa
from llm.core.rms_norm import RMSNorm
from llm.models.decoder import DecoderModel
from llm.quantization._gptq_layer import GPTQQuantizedLinear
from llm.quantization.awq import AWQConfig, AWQQuantizer
from llm.quantization.gptq import GPTQConfig, GPTQQuantizer
from llm.training.tasks.reward_task import RewardModel


@settings(max_examples=30, deadline=None)
@given(
    dim=st.integers(min_value=2, max_value=8),
    scale=st.floats(min_value=100.0, max_value=2000.0),
    dtype=st.sampled_from([torch.float16, torch.bfloat16]),
)
def test_rms_norm_does_not_collapse_large_half_precision_inputs(dim: int, scale: float, dtype: torch.dtype) -> None:
    norm = RMSNorm(dim, dtype=dtype)
    hidden = torch.randn(2, dim, dtype=dtype) * scale
    output = norm(hidden)
    # The layer accumulates in fp32, so half input promotes; the contract under
    # test is that the result stays finite instead of collapsing to zeros.
    assert output.dtype in (torch.float32, dtype)
    assert torch.isfinite(output).all(), f"RMSNorm produced non-finite output at scale {scale}"
    assert torch.count_nonzero(output) > 0, "RMSNorm collapsed a large fp16 input to all zeros"

    reference_input = hidden.float()
    reference = reference_input / torch.sqrt(reference_input.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    reference = reference * norm.weight.float()
    tolerance = 2e-2 if dtype == torch.float16 else 5e-2
    torch.testing.assert_close(output.float(), reference, atol=tolerance, rtol=1e-2)


@settings(max_examples=20, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=3),
    length=st.integers(min_value=1, max_value=4),
    masked_row=st.integers(min_value=0, max_value=2),
)
def test_reward_model_refuses_a_fully_masked_row(batch: int, length: int, masked_row: int) -> None:
    base = DecoderModel(vocab_size=16, hidden_size=8, num_layers=1, num_heads=1, max_seq_len=8)
    model = RewardModel(base)
    if masked_row >= batch:
        masked_row = 0
    input_ids = torch.randint(0, 16, (batch, length))
    attention_mask = torch.ones(batch, length, dtype=torch.long)
    attention_mask[masked_row, :] = 0
    with pytest.raises(ValueError, match="fully-masked"):
        model(input_ids, attention_mask)

    attention_mask[masked_row, 0] = 1
    rewards = model(input_ids, attention_mask)
    assert tuple(rewards.shape) == (batch,)
    assert torch.isfinite(rewards).all()


@settings(max_examples=20, deadline=None)
@given(
    which=st.sampled_from(["awq", "gptq"]),
    bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
def test_quantizers_refuse_non_finite_weights(which: str, bad: float) -> None:
    layer = torch.nn.Linear(4, 4)
    with torch.no_grad():
        layer.weight[1, 2] = bad
    config_class = AWQConfig if which == "awq" else GPTQConfig
    quantizer_class = AWQQuantizer if which == "awq" else GPTQQuantizer
    with pytest.raises(ValueError, match="non-finite"):
        quantizer_class(layer, config_class())

    clean = torch.nn.Linear(4, 4)
    quantizer_class(clean, config_class())


@settings(max_examples=40, deadline=None)
@given(
    in_features=st.sampled_from([4, 6, 10]),
    group_size=st.sampled_from([-1, 1, 2, 4, 8, 16, 32]),
)
def test_group_size_is_validated_against_the_effective_clamped_group(in_features: int, group_size: int) -> None:
    """A group larger than the row is a single group; it must not be rejected."""
    layer = torch.nn.Linear(in_features, in_features)
    valid = group_size == -1 or in_features % min(group_size, in_features) == 0
    if valid:
        GPTQQuantizer(layer, GPTQConfig(group_size=group_size))
    else:
        with pytest.raises(ValueError, match="group_size"):
            GPTQQuantizer(layer, GPTQConfig(group_size=group_size))


@settings(max_examples=20, deadline=None)
@given(
    dtype=st.sampled_from([torch.float16, torch.float32]),
    values=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=8,
    ),
)
def test_a_quantized_forward_returns_the_input_dtype(dtype: torch.dtype, values: list[float]) -> None:
    """A drop-in ``nn.Linear`` replacement must not emit fp32 into a half residual."""
    layer = GPTQQuantizedLinear(
        4,
        3,
        False,
        torch.randint(-8, 8, (3, 4), dtype=torch.int8),
        torch.full((3, 1), 0.05),
        None,
        bits=8,
        group_size=-1,
        sym=True,
    )
    reference = layer.float()
    quantized = layer.to(dtype)
    hidden = torch.tensor(values, dtype=dtype).reshape(2, 4)
    output = quantized(hidden)
    assert output.dtype == dtype
    assert tuple(output.shape) == (2, 3)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), reference(hidden.float()), atol=2e-2, rtol=1e-2)


@settings(max_examples=20, deadline=None)
@given(
    seq_len=st.integers(min_value=2, max_value=4),
    heads=st.integers(min_value=1, max_value=2),
    dropout=st.just(0.0),
)
def test_a_float_additive_mask_matches_its_boolean_equivalent(seq_len: int, heads: int, dropout: float) -> None:
    """The causal+mask path must honour a float additive mask, not drop it."""
    head_dim = 4
    query = torch.randn(1, heads, seq_len, head_dim)
    key = torch.randn(1, heads, seq_len, head_dim)
    value = torch.randn(1, heads, seq_len, head_dim)
    bool_mask = torch.zeros(1, 1, seq_len, seq_len, dtype=torch.bool)
    bool_mask[0, 0, :, -1] = True  # mask out the last key for every query
    additive = torch.where(bool_mask, float("-inf"), 0.0)

    with_bool = sdpa(query, key, value, attn_mask=bool_mask, dropout_p=dropout, is_causal=True)
    with_float = sdpa(query, key, value, attn_mask=additive, dropout_p=dropout, is_causal=True)
    torch.testing.assert_close(with_float, with_bool, atol=1e-6, rtol=0)


def test_the_reference_rms_matches_the_definition() -> None:
    """Guard the reference: RMSNorm divides by sqrt(mean(x^2) + eps), not by the mean."""
    norm = RMSNorm(4, eps=1e-6)
    hidden = torch.tensor([[3.0, -4.0, 0.0, 0.0]])
    expected_rms = math.sqrt((9.0 + 16.0 + 0.0 + 0.0) / 4 + 1e-6)
    torch.testing.assert_close(norm(hidden), hidden / expected_rms, atol=1e-6, rtol=0)
