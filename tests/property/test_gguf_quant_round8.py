"""Property tests for the Q4_0 block scale and reciprocal.

Bug (commit ``4d692267``): ``_safe_inverse`` zeroed the reciprocal for every
non-positive scale. Q4_0 uses ggml's **negative** block scale
(``d = signed_extreme / -8``), so a zero reciprocal collapsed every nibble of a
block to 8 and the packed bytes were not the format llama.cpp reads. The old
code also derived the scale from ``amax / 7`` instead of the signed extreme over
8, which made exported tensors unreadable by the ecosystem even though this
module's own roundtrip stayed self-consistent.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.export.gguf.quant import GGML_BLOCK_SIZE, _q4_0_block_scales, _safe_inverse

_FLOATS = st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False)
#: Reciprocals must stay representable in fp32, so avoid subnormal magnitudes.
_SCALES = st.one_of(st.just(0.0), st.floats(min_value=1e-3, max_value=3.0), st.floats(min_value=-3.0, max_value=-1e-3))


@settings(max_examples=40, deadline=None)
@given(scales=st.lists(_SCALES, min_size=1, max_size=8))
def test_the_reciprocal_handles_negative_scales(scales: list[float]) -> None:
    values = np.array(scales, dtype=np.float32)
    result = _safe_inverse(values)
    with np.errstate(divide="ignore", over="ignore"):
        expected = np.where(values != 0, np.float32(1.0) / values, np.float32(0.0))
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=0)
    assert np.isfinite(result).all()
    negative = result[values < 0]
    assert np.all(negative < 0), "a negative Q4_0 block scale must invert to a negative reciprocal, not zero"


@settings(max_examples=30, deadline=None)
@given(blocks=st.lists(_FLOATS, min_size=GGML_BLOCK_SIZE, max_size=GGML_BLOCK_SIZE))
def test_q4_0_block_scale_is_the_signed_extreme_over_eight(blocks: list[float]) -> None:
    """ggml: ``d = max / -8`` with the SIGNED extreme (ties keep the earlier value)."""
    block = np.array(blocks, dtype=np.float32)
    scale = float(_q4_0_block_scales(block.reshape(1, GGML_BLOCK_SIZE))[0])

    # The quantizer works in fp32; compare against the same conversion, not the
    # original Python floats (1.9999999999999996 rounds to 2.0 there).
    amax = 0.0
    signed_extreme = 0.0
    for value in block.tolist():
        if amax < abs(value):  # strict: a tie keeps the earlier value, like ggml's loop
            amax = abs(value)
            signed_extreme = value
    expected = signed_extreme / -8.0
    assert scale == pytest.approx(expected, rel=1e-6, abs=1e-9)
    if amax > 0.0:
        assert abs(scale) == pytest.approx(amax / 8.0, rel=1e-6)


def test_a_uniformly_positive_block_yields_a_negative_scale() -> None:
    """The sign follows the extreme: a positive extreme means a negative scale."""
    block = np.full((1, GGML_BLOCK_SIZE), 2.0, dtype=np.float32)
    assert float(_q4_0_block_scales(block)[0]) < 0
    negative = np.full((1, GGML_BLOCK_SIZE), -2.0, dtype=np.float32)
    assert float(_q4_0_block_scales(negative)[0]) > 0
