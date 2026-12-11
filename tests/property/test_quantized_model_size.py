"""Property tests for ``compute_model_size`` over quantized layers.

Bugs:

* commit ``e96ee532`` — GPTQ / AWQ / SmoothQuant / FP8 layers replace
  ``nn.Linear`` entirely, and ``compute_model_size`` only knew the plain PTQ
  ``QuantizedLinear``. A quantized model reported zero parameters and zero
  bytes.
* commit ``344c0eaa`` — for 4-bit GPTQ/AWQ the packed int8 buffer stores two
  weights per byte, and ``total_params`` counted bytes. A 4-bit layer reported
  half its true weight count.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.quantization._fp8_layer import quantize_fp8_linear
from llm.quantization._gptq_layer import GPTQQuantizedLinear
from llm.quantization.ptq import compute_model_size


def _gptq(in_features: int, out_features: int, bits: int) -> GPTQQuantizedLinear:
    packed = torch.zeros(out_features, in_features * bits // 8, dtype=torch.int8)
    scales = torch.zeros(out_features, in_features // 2, dtype=torch.float32)
    return GPTQQuantizedLinear(
        in_features,
        out_features,
        False,
        packed,
        scales,
        None,
        bits=bits,
        group_size=max(in_features // 2, 1),
    )


@settings(max_examples=30, deadline=None)
@given(
    in_features=st.integers(min_value=2, max_value=8).map(lambda value: value * 2),
    out_features=st.integers(min_value=1, max_value=4),
    bits=st.sampled_from([4, 8]),
)
def test_every_quantized_layer_flavour_is_counted(in_features: int, out_features: int, bits: int) -> None:
    """A quantized model must not report zero parameters (e96ee532)."""
    layer = _gptq(in_features, out_features, bits)
    model = torch.nn.Sequential(layer)
    size = compute_model_size(model)
    assert size["quantized_layers"] == 1
    expected = layer.weight_packed.numel() * (2 if bits == 4 else 1)
    assert size["total_params"] == expected
    assert size["total_bytes"] >= layer.weight_packed.numel()

    fp8_layer = quantize_fp8_linear(torch.nn.Linear(in_features, out_features))
    mixed = torch.nn.Sequential(fp8_layer)
    mixed_size = compute_model_size(mixed)
    assert mixed_size["quantized_layers"] == 1
    assert mixed_size["total_params"] == in_features * out_features


@settings(max_examples=30, deadline=None)
@given(
    in_features=st.integers(min_value=2, max_value=8).map(lambda value: value * 2),
    out_features=st.integers(min_value=1, max_value=4),
)
def test_four_bit_layers_report_true_weights_not_packed_bytes(in_features: int, out_features: int) -> None:
    """``total_params`` is the unpacked weight count; ``total_bytes`` is packed (344c0eaa)."""
    four_bit = _gptq(in_features, out_features, bits=4)
    eight_bit = _gptq(in_features, out_features, bits=8)
    size_four = compute_model_size(torch.nn.Sequential(four_bit))
    size_eight = compute_model_size(torch.nn.Sequential(eight_bit))

    assert four_bit.weight_packed.numel() == in_features * out_features // 2
    assert size_four["total_params"] == in_features * out_features
    assert size_eight["total_params"] == in_features * out_features
    assert size_four["total_bytes"] < size_eight["total_bytes"], "4-bit storage must be smaller than 8-bit"
