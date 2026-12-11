"""Property tests for the FP8 activation-range clamp.

Bug (guard ``fp8-clamp``, commit ``bd17c7fd``): ``_quantize_activations`` cast
``x / scale`` straight to the FP8 dtype. E4M3FN saturates at 448, but E5M2 is
IEEE and has infinities, so with a STATIC ``activation_scale`` — captured over
a small calibration sample by construction — any inference input above the
calibrated absmax overflowed: measured on a 64-wide tensor calibrated at 3.10
and evaluated at 4.66, E5M2 produced **8099 inf and 93 NaN** while the fp32
reference had ``max|.|`` 2.693.

The property: for any finite input and either format, a quantize/dequantize
round trip must stay finite.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.quantization._fp8_layer import quantize_fp8_linear

_FLOATS = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)


@settings(max_examples=60, deadline=None)
@given(
    dtype_name=st.sampled_from(["e4m3", "e5m2"]),
    scale=st.sampled_from([1e-8, 1e-4, 0.01, 1.0]),
    values=st.lists(_FLOATS, min_size=4, max_size=4),
)
def test_static_activation_scale_never_overflows_the_format(dtype_name: str, scale: float, values: list[float]) -> None:
    layer = torch.nn.Linear(4, 3)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 12 - 0.4)
        layer.bias.zero_()
    quantized = quantize_fp8_linear(
        layer,
        dtype_name=dtype_name,
        per_channel=False,
        activation_scale=torch.tensor(scale, dtype=torch.float32),
    )
    x = torch.tensor(values, dtype=torch.float32).reshape(1, 4)

    out = quantized(x)
    assert torch.isfinite(out).all(), (
        f"{dtype_name} produced a non-finite output for finite input {values} at activation scale {scale}"
    )

    with torch.no_grad():
        dequantized = quantized._quantize_activations(x)
    assert torch.isfinite(dequantized).all()
    fmax = 448.0 if dtype_name == "e4m3" else 57344.0
    assert float(dequantized.abs().max()) <= fmax * scale * 1.001 + 1e-6


def test_a_calibrated_e5m2_scale_does_not_destroy_a_larger_input() -> None:
    """The measured counterexample: calibrated absmax 3.10, evaluated at 4.66."""
    layer = torch.nn.Linear(4, 1)
    with torch.no_grad():
        layer.weight.fill_(0.5)
        layer.bias.zero_()
    scale = torch.tensor(3.10 / 57344.0, dtype=torch.float32)
    quantized = quantize_fp8_linear(layer, dtype_name="e5m2", per_channel=False, activation_scale=scale)
    out = quantized(torch.full((1, 4), 4.66))
    assert torch.isfinite(out).all(), f"e5m2 overflowed to {out}"
    # Values above the calibrated range saturate at the format maximum; what the
    # fix guarantees is that they do not turn the artifact into inf/NaN.
    assert 0.0 < float(out.detach().sum()) <= 0.5 * 4 * 3.10 * 1.01
