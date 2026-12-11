"""Invariants for the export helpers and the TorchScript/GGUF contracts.

Evidence for EXP-1..EXP-5 in ``docs/verification/invariants.md``.

The trace-wrapper helpers are pure functions (clamp/dummy/unwrap) and are
checked exhaustively over small shape/capacity grids; TorchScript's numerical
fidelity and GGUF's quantization bounds are tested on CPU fixtures (marked
tested, not proved).

Run with::

    uv run --frozen pytest tests/verification/test_export_invariants.py -q
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from torch import nn

from llm.export._wrapper import ExportCacheWrapper, clamp_input_shape, dummy_token_ids, model_vocab_size
from llm.export.gguf.quant import dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0
from llm.export.torchscript import export_to_torchscript
from llm.models.decoder import DecoderModel

pytestmark = pytest.mark.quick


class _Capped(nn.Module):
    def __init__(self, capacity: int | None) -> None:
        super().__init__()
        if capacity is not None:
            self.max_seq_len = capacity


class _RecordingModel(nn.Module):
    def __init__(self, tuple_output: bool = True) -> None:
        super().__init__()
        self.calls: list[bool] = []
        self.tuple_output = tuple_output

    def forward(self, input_ids: torch.Tensor, use_cache: bool = True):
        self.calls.append(use_cache)
        result = input_ids * 2
        return (result, "cache") if self.tuple_output else result


def test_export_clamp_input_shape_never_exceeds_the_model_capacity():
    """EXP-1: ``clamp_input_shape`` bounds only the sequence axis by ``max_seq_len``.

    Enumerated over capacities, requested shapes and missing/invalid capacities:
    the batch axis is preserved, the sequence axis is ``min(requested, capacity)``
    for a positive capacity, and missing/zero/negative capacity leaves the shape
    untouched; the operation is idempotent.
    """
    for capacity in (1, 2, 4, 8, 16):
        model = _Capped(capacity)
        for batch, seq_len in ((1, 1), (1, 32), (2, 8), (3, 0), (4, capacity + 7)):
            clamped = clamp_input_shape(model, (batch, seq_len))
            assert clamped == (batch, min(seq_len, capacity))
            assert clamp_input_shape(model, clamped) == clamped

    for invalid in (None, 0, -3):
        model = _Capped(invalid)
        for shape in ((1, 32), (2, 8)):
            assert clamp_input_shape(model, shape) == shape

    assert clamp_input_shape(object(), (2, 32)) == (2, 32)  # no capacity attribute


def test_export_dummy_token_ids_stay_inside_the_model_vocabulary():
    """EXP-2: dummy ids are in ``[0, model_vocab_size)`` (or ``[0, 100)`` fallback).

    The embedding row count is the hard bound: every generated id must be a
    valid embedding index, else tracing an export crashes inside the model.
    """
    torch.manual_seed(0)
    model = DecoderModel(vocab_size=32, hidden_size=8, num_layers=1, num_heads=2, max_seq_len=8)
    assert model_vocab_size(model) == 32
    for shape in ((1, 4), (2, 7), (3, 1)):
        ids = dummy_token_ids(model, shape)
        assert ids.shape == shape
        assert ids.dtype == torch.long
        assert int(ids.min()) >= 0
        assert int(ids.max()) < 32

    assert model_vocab_size(object()) is None
    fallback = dummy_token_ids(object(), (2, 5))
    assert fallback.shape == (2, 5)
    assert int(fallback.min()) >= 0
    assert int(fallback.max()) < 100


def test_export_cache_wrapper_unwraps_and_forces_use_cache_false():
    """EXP-3: the wrapper returns a single logits tensor and forces ``use_cache=False``.

    Trace-based exporters require the cache boolean/data-dependent branching to
    be absent from the recorded graph; the wrapper is the single place that
    contract is enforced.
    """
    recorder = _RecordingModel(tuple_output=True)
    wrapper = ExportCacheWrapper(recorder)
    x = torch.arange(6, dtype=torch.long).reshape(2, 3)
    out = wrapper(x)
    assert torch.equal(out, x * 2)
    assert recorder.calls == [False], "the wrapper did not force use_cache=False"

    non_tuple = ExportCacheWrapper(_RecordingModel(tuple_output=False))
    assert torch.equal(non_tuple(x), x * 2)


def test_export_torchscript_reproduces_eager_outputs(tmp_path):
    """EXP-4 (tested): a traced+reloaded TorchScript module matches eager logits.

    ``export_to_torchscript`` wraps the model (no cache), traces, saves, and the
    reloaded module must produce the same logits for a fixed input. This is a
    finite-sample fidelity check, not a proof for arbitrary graphs (and
    ``torch.jit`` is deprecated on Python 3.14). An invalid ``method`` is
    rejected before any artifact is written.
    """
    torch.manual_seed(0)
    model = DecoderModel(vocab_size=32, hidden_size=8, num_layers=1, num_heads=2, max_seq_len=8)
    model.eval()
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        eager = model(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", UserWarning)
        artifact = export_to_torchscript(model, tmp_path / "model.pt", input_shape=(1, 4))
        loaded = torch.jit.load(str(artifact))
        loaded.eval()
        exported = loaded(x)
    assert artifact.exists()
    assert exported.shape == eager.shape
    assert torch.allclose(exported, eager, atol=1e-5)

    with pytest.raises(ValueError, match="method must be 'trace' or 'script'"):
        export_to_torchscript(model, tmp_path / "bad.pt", method="bogus")


def test_export_gguf_q4q8_quantization_is_lattice_bounded_and_structural():
    """EXP-5 (tested): Q4_0/Q8_0 block layout and quantization error bounds.

    For whole 32-element blocks: packed/value/scales shapes match the GGUF
    block contract, dequantization is finite and on the block scale lattice,
    and the error is bounded by one Q4_0 step (truncating quantizer) / ~half a
    Q8_0 step plus the documented float16 scale-cast slack. A non-block length
    is rejected instead of silently padded.
    """
    rng = np.random.default_rng(0)
    for n in (32, 64):
        data = (rng.random(n).astype(np.float32) - 0.5) * 2.0
        packed, scales = quantize_q4_0(data)
        assert packed.dtype == np.uint8
        assert packed.size == n // 2
        assert scales.size == n // 32
        out = dequantize_q4_0(packed, scales, n)
        assert out.shape == (n,)
        assert np.isfinite(out).all()
        step = np.abs(np.asarray(scales, dtype=np.float32))
        for block in range(n // 32):
            block_slice = slice(block * 32, (block + 1) * 32)
            assert np.max(np.abs(out[block_slice] - data[block_slice])) <= float(step[block]) * 1.01 + 1e-6
            lattice = out[block_slice] / float(step[block])
            assert np.allclose(lattice, np.round(lattice), atol=1e-4)

        values, qscales = quantize_q8_0(data)
        assert values.dtype == np.int8
        assert values.size == n
        assert qscales.size == n // 32
        out8 = dequantize_q8_0(values, qscales, n)
        assert out8.shape == (n,)
        assert np.isfinite(out8).all()
        qstep = np.abs(np.asarray(qscales, dtype=np.float32))
        for block in range(n // 32):
            block_slice = slice(block * 32, (block + 1) * 32)
            assert np.max(np.abs(out8[block_slice] - data[block_slice])) <= float(qstep[block]) * 0.6 + 1e-6
            lattice = out8[block_slice] / float(qstep[block])
            assert np.allclose(lattice, np.round(lattice), atol=1e-4)

    with pytest.raises(ValueError, match="multiple of 32"):
        quantize_q4_0(np.zeros(33, dtype=np.float32))
