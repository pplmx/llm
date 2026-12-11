"""Invariants for the quantization helpers (fake quant + AWQ group round-trip).

Evidence for QUANT-1..QUANT-3 in ``docs/verification/invariants.md``.

The fake quantizer is a uniform symmetric round-trip:
``q = clamp(round(x / scale), -qmax, qmax) * scale``. The tests assert the
lattice property (every output is an integer multiple of the effective scale),
the rounding bound (``|out - x| <= scale/2`` where clamping is inactive), the
clamp bound, the scale-derivation formulas (including the zero-input floor), and
the AWQ group-wise variant's group coverage (no dropped trailing columns) and
per-group rounding bound.

Run with::

    uv run --frozen pytest tests/verification/test_quantization_invariants.py -q
"""

from __future__ import annotations

import pytest
import torch

from llm.quantization.awq import _group_quantize_dequant
from llm.quantization.fake_quant import FakeQuantize, _expanded_scale

pytestmark = pytest.mark.quick


# ---------------------------------------------------------------------------
# QUANT-1: fake-quant output is on the scale lattice, clamped and bounded
# ---------------------------------------------------------------------------


def test_fake_quant_output_is_on_the_lattice_and_respects_the_rounding_bound():
    """QUANT-1: ``out = clamp(round(x/scale), -qmax, qmax) * scale``.

    The test computes the same expression independently with a STATIC scale
    (so the scale is known exactly), then checks:
    every output is an integer multiple of the scale, ``|out| <= qmax*scale``
    (clamp bound), and ``|out - x| <= scale/2`` for inputs that do not clamp
    (nearest-integer rounding bound); clamped outliers map to exactly
    ``+/-qmax*scale``.
    """
    torch.manual_seed(0)
    for bits, qmax in ((4, 7.0), (8, 127.0)):
        for scale_value in (0.25, 0.5, 1.0):
            scale = torch.tensor(scale_value)
            quantizer = FakeQuantize(bits=bits, static_scale=scale)
            x = (torch.rand(4, 6) * 2 - 1) * qmax * scale_value * 0.9
            out = quantizer(x)
            expected = torch.round(x / scale_value).clamp(-qmax, qmax) * scale_value
            assert torch.equal(out, expected), f"lattice formula mismatch for bits={bits} scale={scale_value}"
            assert out.shape == x.shape
            lattice = out / scale_value
            assert torch.allclose(lattice, torch.round(lattice), atol=1e-5)
            assert torch.all(out.abs() <= qmax * scale_value + 1e-5)
            unclamped = x.abs() <= qmax * scale_value
            assert torch.all((out - x).abs()[unclamped] <= scale_value / 2 + 1e-5), "rounding bound violated"

            outliers = torch.tensor([[qmax * scale_value + 10.0, -qmax * scale_value - 10.0]])
            clamped = quantizer(outliers)
            assert clamped[0, 0] == qmax * scale_value
            assert clamped[0, 1] == -qmax * scale_value

    # Per-channel static scales broadcast on their channel axis.
    x = torch.randn(3, 5)
    row_scale = torch.tensor([0.5, 1.0, 2.0])
    row_quantizer = FakeQuantize(bits=8, per_channel=True, channel_dim=0, static_scale=row_scale)
    row_out = row_quantizer(x)
    for channel in range(3):
        expected = torch.round(x[channel] / row_scale[channel]).clamp(-127, 127) * row_scale[channel]
        assert torch.equal(row_out[channel], expected)

    x3 = torch.randn(2, 3, 4)
    col_scale = torch.tensor([0.25, 0.5, 1.0])
    col_quantizer = FakeQuantize(bits=8, per_channel=True, channel_dim=1, static_scale=col_scale)
    col_out = col_quantizer(x3)
    for channel in range(3):
        expected = torch.round(x3[:, channel, :] / col_scale[channel]).clamp(-127, 127) * col_scale[channel]
        assert torch.equal(col_out[:, channel, :], expected)

    # Shape contract of the broadcast helper.
    assert _expanded_scale(torch.tensor(0.5), 0, torch.zeros(2, 3)).shape == torch.Size([])
    assert _expanded_scale(torch.tensor([1.0, 2.0]), 0, torch.zeros(2, 3)).shape == torch.Size([2, 1])
    assert _expanded_scale(torch.tensor([1.0, 2.0, 3.0]), 1, torch.zeros(2, 3, 4)).shape == torch.Size([1, 3, 1])
    # A scale whose length does not match the channel extent is rejected by
    # the reshape (a loud precondition failure, not a silent broadcast).
    with pytest.raises(RuntimeError, match="invalid for input"):
        _expanded_scale(torch.tensor([1.0, 2.0]), 0, torch.zeros(3, 3))


# ---------------------------------------------------------------------------
# QUANT-2: dynamic scale derivation is finite/positive and zero-safe
# ---------------------------------------------------------------------------


def test_fake_quant_dynamic_scale_formula_and_zero_floor_are_safe():
    """QUANT-2: the dynamic scale is ``absmax/qmax`` (floored) and never NaN.

    Per-tensor: ``scale = max|x|.clamp_min(1e-8)/qmax``. Per-channel:
    ``scale = (amax_over_other_dims / qmax).clamp_min(1e-8)``, broadcast on the
    channel axis. An all-zero input (or an all-zero channel) yields zeros, not
    ``0/0`` NaN; a wrong ``bits`` is rejected.
    """
    torch.manual_seed(0)
    x = torch.randn(3, 5) * 3.0
    for bits, qmax in ((4, 7.0), (8, 127.0)):
        quantizer = FakeQuantize(bits=bits)
        out = quantizer(x)
        scale = x.abs().max().clamp_min(1e-8) / qmax
        expected = torch.round(x / scale).clamp(-qmax, qmax) * scale
        assert torch.equal(out, expected)

        channel_quantizer = FakeQuantize(bits=bits, per_channel=True, channel_dim=0)
        channel_out = channel_quantizer(x)
        channel_scale = (x.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
        expected_channel = torch.round(x / channel_scale).clamp(-qmax, qmax) * channel_scale
        assert torch.equal(channel_out, expected_channel)
        assert torch.isfinite(channel_scale).all()
        assert torch.all(channel_scale > 0)

    zero = torch.zeros(3, 5)
    zero_out = FakeQuantize(bits=8)(zero)
    assert torch.equal(zero_out, zero)
    assert torch.isfinite(zero_out).all()

    zero_channel = torch.zeros(3, 5)
    zero_channel[0] = 1.0
    out = FakeQuantize(bits=8, per_channel=True, channel_dim=0)(zero_channel)
    assert torch.equal(out[1:], torch.zeros(2, 5)), "an all-zero channel was not quantized to zero"
    assert torch.isfinite(out).all()

    with pytest.raises(ValueError, match="4 or 8 bits"):
        FakeQuantize(bits=16)


# ---------------------------------------------------------------------------
# QUANT-3: AWQ group quantization covers every column and rounds per group
# ---------------------------------------------------------------------------


def test_group_quantize_dequant_covers_every_column_and_rounds_within_half_a_scale():
    """QUANT-3: the group loop partitions ``[0, in_features)`` exactly once.

    For every small shape, bit width and group size (including sizes that do not
    divide the row and the ``-1``/oversized per-channel collapse), the output
    has the input's shape, every column is represented (no dropped trailing
    columns), every value is on its group's scale lattice, and the rounding
    error is at most half the group scale. The per-element check is performed
    independently per group with the documented ``max|w|/qmax`` scale.
    """
    torch.manual_seed(0)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # tiny tensors: thread startup dominates otherwise
    try:
        for shape in ((2, 8), (3, 7)):
            in_features = shape[1]
            weights = (torch.rand(shape) * 12 + 8) * torch.where(torch.rand(shape) > 0.5, 1.0, -1.0)
            for bits, qmax in ((4, 7.0), (8, 127.0)):
                for group_size in (-1, 1, 3, 5, 7, 100):
                    dequant = _group_quantize_dequant(weights, bits, group_size)
                    assert dequant.shape == weights.shape
                    assert torch.isfinite(dequant).all()
                    effective = in_features if group_size == -1 or group_size > in_features else group_size
                    for start in range(0, in_features, effective):
                        end = min(start + effective, in_features)
                        group = dequant[:, start:end]
                        assert torch.all(group != 0), (
                            f"a column was zeroed by the grouping: shape={shape} group_size={group_size}"
                        )
                        scale = (weights[:, start:end].abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
                        lattice = group / scale
                        assert torch.allclose(lattice, torch.round(lattice), atol=1e-5)
                        assert torch.all((group - weights[:, start:end]).abs() <= scale / 2 + 1e-5), (
                            f"rounding bound violated: shape={shape} bits={bits} group_size={group_size}"
                        )
    finally:
        torch.set_num_threads(previous_threads)

    # ``group_size == -1`` and an oversized positive group both mean per-channel.
    weights = torch.randn(2, 6) + 10.0
    assert torch.equal(_group_quantize_dequant(weights, 8, -1), _group_quantize_dequant(weights, 8, 100))
