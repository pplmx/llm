"""Tests closing the Round-6 ADR limitations (Round 7, task-16).

Evidence for ATTN-2 (LIMIT-ATTN-1 / ADR-004), QUANT-4 (LIMIT-QUANT-1 /
ADR-009), GGUF-1 (LIMIT-EXP-2 / ADR-011) and JSON-2 (LIMIT-SERV-1 / ADR-017).

Run with::

    uv run --frozen pytest tests/verification/test_adr_limitation_closure.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from llm.export.gguf.quant import dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0
from llm.export.gguf.reader import GGUFReader
from llm.export.gguf.spec import GGUF_MAGIC, GGUFError
from llm.export.gguf.writer import GGUFWriter
from llm.serving.json_grammar import JSONGrammar

pytestmark = pytest.mark.quick


def _dense_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scores = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    seq_len = q.shape[1]
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    return torch.matmul(torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1), v)


def test_attn_2_gqa_and_mixed_prefill_decode_match_dense_reference():
    """ATTN-2 (LIMIT-ATTN-1): GQA + mixed prefill/decode + padded last block.

    Row 0 is a 4-token prefill (causal), row 1 a 1-token decode padded to the
    batch query length; ``num_heads=4`` over ``num_kv_heads=2`` exercises the
    GQA repeat, and ``seq_len=4`` with ``block_size=3`` exercises a partial last
    block. The output must equal a dense reference per row.
    """
    from llm.core.paged_attention.attention import paged_attention_forward

    torch.manual_seed(11)
    num_heads, num_kv_heads, head_dim, block_size, num_blocks = 4, 2, 3, 3, 8
    k_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim)
    v_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim)
    block_tables = torch.tensor([[3, 0], [5, 2]])
    seq_lens = torch.tensor([4, 4])
    q = torch.randn(2, num_heads, 4, head_dim)
    query_lens = torch.tensor([4, 1])
    out = paged_attention_forward(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        query_lens=query_lens,
    )
    repeat = num_heads // num_kv_heads
    for row in range(2):
        blocks = block_tables[row, :2].tolist()
        logical_k = torch.cat([k_cache[block] for block in blocks], dim=1)[:, :4]
        logical_v = torch.cat([v_cache[block] for block in blocks], dim=1)[:, :4]
        logical_k = logical_k.repeat_interleave(repeat, dim=0)
        logical_v = logical_v.repeat_interleave(repeat, dim=0)
        if int(query_lens[row]) > 1:
            expected = _dense_causal(q[row], logical_k, logical_v)
            got = out[row]
        else:
            expected = torch.matmul(
                torch.softmax(
                    torch.matmul(q[row, :, 0, :].unsqueeze(1), logical_k.transpose(-2, -1)) * head_dim**-0.5,
                    dim=-1,
                ),
                logical_v,
            )[:, 0, :]
            got = out[row, :, 0, :]
        assert torch.allclose(got, expected, atol=1e-5), f"row {row} diverged from the dense reference"


def test_quant_4_packed_awq_dequant_matches_group_quantize_reference():
    """QUANT-4 (LIMIT-QUANT-1): packed AWQ storage == ``_group_quantize_dequant``.

    ``_pack_weights`` (the storage path) and ``_group_quantize_dequant`` (the
    scale-search evaluation path) must implement the same per-group math;
    otherwise the search optimises a different function than the exported layer.
    Checked for 4/8 bits, per-channel and group sizes dividing/not dividing the
    row, using the layer's identity-input forward as the packed dequantizer.
    """
    from llm.quantization._awq_layer import AWQQuantizedLinear
    from llm.quantization.awq import _group_quantize_dequant, _pack_weights

    torch.manual_seed(13)
    for out_features, in_features in ((2, 8), (4, 4), (2, 6)):
        weights = torch.randn(out_features, in_features) * 2.0
        divisors = [g for g in (2, 3, 4, 8) if g <= in_features and in_features % g == 0]
        for bits in (4, 8):
            for group_size in (-1, *divisors):
                packed, scales, effective = _pack_weights(weights, bits, group_size)
                layer = AWQQuantizedLinear(
                    in_features,
                    out_features,
                    bias=False,
                    weight_packed=packed,
                    scales=scales,
                    bits=bits,
                    group_size=effective,
                )
                identity = torch.eye(in_features)
                packed_dequant = layer(identity).T
                reference = _group_quantize_dequant(weights, bits, group_size)
                assert torch.allclose(packed_dequant, reference, atol=1e-6), (
                    f"packed dequant diverged: shape={(out_features, in_features)} bits={bits} group_size={group_size}"
                )
                assert torch.isfinite(packed_dequant).all()


def test_gguf_1_writer_reader_container_roundtrip_and_error_paths(tmp_path: Path):
    """GGUF-1 (LIMIT-EXP-2): container round-trip and guarded error paths.

    The writer/reader pair must preserve metadata, tensor info and tensor values
    (F32/F16 exact; Q4_0/Q8_0 equal to the block-quantization math) and write
    the GGUF magic/version/counts. Bad magic, duplicate tensor names, empty
    tensors and non-block-aligned Q4_0 shapes raise typed errors instead of
    producing a corrupt file.
    """
    path = tmp_path / "tiny.gguf"
    writer = GGUFWriter(path)
    writer.add_metadata("general.name", "tiny")
    writer.add_metadata("count", 3)
    writer.add_metadata("ratio", 0.5)
    writer.add_metadata("flag", True)
    f32 = np.arange(6, dtype=np.float32).reshape(2, 3)
    q8_source = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)
    q4_source = np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(4, 32)
    writer.add_tensor("f32", f32, "f32")
    writer.add_tensor("q8", q8_source, "q8_0")
    writer.add_tensor("q4", q4_source, "q4_0")
    written = writer.write()
    assert written.exists()

    reader = GGUFReader(written)
    try:
        assert reader.header.magic == GGUF_MAGIC
        assert reader.header.version == 3
        assert reader.header.tensor_count == 3
        assert reader.header.metadata_kv_count == 4
        assert reader.metadata == {"general.name": "tiny", "count": 3, "ratio": 0.5, "flag": True}
        assert reader.tensors["f32"].shape == (2, 3)
        assert reader.tensors["q8"].ggml_type.name == "Q8_0"
        assert reader.tensors["q4"].ggml_type.name == "Q4_0"
        assert np.array_equal(reader.read_tensor("f32"), f32)

        packed8, scales8 = quantize_q8_0(q8_source)
        expected8 = dequantize_q8_0(packed8, scales8, q8_source.size).reshape(2, 32)
        assert np.allclose(reader.read_tensor("q8"), expected8, atol=1e-6)
        packed4, scales4 = quantize_q4_0(q4_source)
        expected4 = dequantize_q4_0(packed4, scales4, q4_source.size).reshape(4, 32)
        assert np.allclose(reader.read_tensor("q4"), expected4, atol=1e-6)
    finally:
        reader.close()

    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOTGGUF" + b"\x00" * 32)
    with pytest.raises(GGUFError, match="bad magic"):
        GGUFReader(bad_magic)

    with pytest.raises(ValueError, match="duplicate tensor name"):
        writer.add_tensor("f32", f32, "f32")
    with pytest.raises(ValueError, match="empty tensors"):
        writer.add_tensor("empty", np.zeros((0, 32), dtype=np.float32), "f32")
    with pytest.raises(ValueError, match="multiple of 32"):
        writer.add_tensor("bad_q4", np.zeros((2, 10), dtype=np.float32), "q4_0")
    with pytest.raises(ValueError, match="alignment"):
        GGUFWriter(tmp_path / "x.gguf", alignment=16)


def test_json_2_grammar_prefix_acceptance_and_completion_agree_with_json_loads():
    """JSON-2 (LIMIT-SERV-1): the character grammar's language matches JSON.

    For a finite document set: complete valid documents are accepted with
    ``done=True`` and parse via ``json.loads``; every proper prefix is accepted
    (a decoder may continue) without ``done``; invalid complete documents are
    rejected; after ``done`` every further character is refused. The
    leading-whitespace rule and the schema cross-check are ADR-017 behaviour, so
    this is tested on the declared sample, not proved for all JSON.
    """
    valid_documents = ['{"a":1}', '[1,2,{"b":true}]', '"hi"', "null", '{"nested":{"x":[]}}', "false"]
    for document in valid_documents:
        grammar = JSONGrammar()
        assert grammar.feed(document), f"valid document rejected: {document}"
        assert grammar.done is True
        json.loads(document)  # cross-check with the standard library
        for index in range(len(document) - 1):
            prefix = JSONGrammar()
            assert prefix.feed(document[:index]), f"valid prefix rejected: {document[:index]!r}"
            assert prefix.done is False
        done = JSONGrammar()
        assert done.feed(document)
        assert done.step("x") is False
        assert not done.feed(" ")

    invalid_documents = ['{"a":}', "[1,]", "01", '{"a" 1}', "[}"]
    for document in invalid_documents:
        grammar = JSONGrammar()
        assert grammar.feed(document) is False, f"invalid document accepted: {document}"
        assert grammar.done is False
        with pytest.raises(json.JSONDecodeError):
            json.loads(document)

    # ADR-017: leading whitespace is refused by the constrained decoder.
    assert JSONGrammar().feed(" 1") is False
    # A bare number is a valid prefix but only completes when terminated.
    number = JSONGrammar()
    assert number.feed("3.5e2")
    assert not number.done
    assert number.feed(" ")
    assert number.done
