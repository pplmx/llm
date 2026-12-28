"""Property tests for GGUF payload layout/offsets/prefix, generation metric empties and SFT rows.

Bugs (all ``example-guard`` records converted in round 31):

* ``553177c6`` — the GGUF writer laid out Q4_0/Q8_0 payloads as all block
  scales followed by all packed data, matching only its own reader. ggml's
  on-disk format interleaves each block as ``[fp16 scale][packed values]``;
  the writer now emits the interleaved layout.
* ``d827e7f4`` — GGUF tensor offsets are relative to the data section, but the
  writer emitted absolute offsets (and the reader expected absolute ones), so
  exported files were rejected by gguf-py / llama.cpp. Both now use the
  section-relative convention.
* ``835cbbd5`` — llama.cpp metadata keys are prefixed by the raw
  ``general.architecture`` value (``mistral.*``, ``qwen2.*``), and only the
  Llama family uses ``llama.*``. The loader now derives the prefix from the
  file instead of hardcoding ``llama.*``.
* ``636e3b76`` — ``BleuMetric`` / ``ChrFMetric`` only guarded empty
  predictions; an empty REFERENCES list reached sacrebleu and raised a raw
  ``IndexError``. Both now short-circuit to the 0.0 contract when either side
  is empty.
* ``8cc0bc2e`` — ``SFTDataset`` accepted Alpaca rows whose ``output`` is empty:
  every label became ``ignore_index`` and the batch produced a NaN criterion.
  Such rows are now dropped at load.
"""

from __future__ import annotations

import json

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=12, deadline=None)
@given(n_blocks=st.integers(min_value=1, max_value=4))
def test_gguf_q4_payload_interleaves_scale_before_block_data(n_blocks: int) -> None:
    """Each 32-element block must serialize as [fp16 scale][16 packed bytes]."""
    from llm.export.gguf.quant import quantize_q4_0
    from llm.export.gguf.writer import _interleave_blocks

    rng = np.random.default_rng(0)
    data = rng.standard_normal(n_blocks * 32).astype(np.float32)
    packed, scales = quantize_q4_0(data)
    payload = _interleave_blocks(scales, packed)

    assert len(payload) == n_blocks * 18
    for block in range(n_blocks):
        rec = payload[block * 18 : (block + 1) * 18]
        assert rec[:2] == scales[block].astype("<f2").tobytes()
        assert rec[2:] == packed[block * 16 : (block + 1) * 16].tobytes()


@settings(max_examples=12, deadline=None)
@given(n_blocks=st.integers(min_value=1, max_value=4))
def test_gguf_q8_payload_interleaves_scale_before_block_data(n_blocks: int) -> None:
    """Q8_0 blocks must serialize as [fp16 scale][32 int8 values]."""
    from llm.export.gguf.quant import quantize_q8_0
    from llm.export.gguf.writer import _interleave_blocks

    rng = np.random.default_rng(1)
    data = rng.standard_normal(n_blocks * 32).astype(np.float32)
    values, scales = quantize_q8_0(data)
    payload = _interleave_blocks(scales, values)

    assert len(payload) == n_blocks * 34
    for block in range(n_blocks):
        rec = payload[block * 34 : (block + 1) * 34]
        assert rec[:2] == scales[block].astype("<f2").tobytes()
        assert rec[2:] == values[block * 32 : (block + 1) * 32].astype(np.uint8).tobytes()


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n_tensors=st.integers(min_value=1, max_value=3))
def test_gguf_writer_offsets_are_relative_to_data_section(tmp_path, n_tensors: int) -> None:
    """Every tensor offset must be relative to the data section, not absolute."""
    from llm.export.gguf.reader import GGUFReader
    from llm.export.gguf.writer import GGUFWriter

    writer = GGUFWriter(tmp_path / "rel.gguf")
    for i in range(n_tensors):
        writer.add_tensor(f"w{i}", np.arange(32, dtype=np.float32) + i, ggml_type="f32")
    path = writer.write()

    reader = GGUFReader(path)
    try:
        first = reader.tensors["w0"]
        assert first.offset == 0, "the first tensor must start at data-section offset 0"
        for info in reader.tensors.values():
            assert info.offset < path.stat().st_size
    finally:
        reader.close()


@settings(max_examples=8, deadline=None)
@given(arch=st.sampled_from(["mistral", "qwen2", "qwen3", "gemma"]))
def test_gguf_key_prefix_comes_from_general_architecture(arch: str) -> None:
    """The metadata key prefix must be the raw general.architecture value."""
    from llm.export.gguf.loader import _gguf_key_prefix

    metadata = {
        "general.architecture": arch,
        f"{arch}.embedding_length": 32,
        f"{arch}.block_count": 1,
    }
    assert _gguf_key_prefix(metadata) == arch


def test_gguf_key_prefix_falls_back_to_llama_for_alias() -> None:
    """A llama-family alias file that still writes llama.* keys uses llama."""
    from llm.export.gguf.loader import _gguf_key_prefix

    metadata = {"general.architecture": "llama2", "llama.embedding_length": 32}
    assert _gguf_key_prefix(metadata) == "llama"


@settings(max_examples=8, deadline=None)
@given(metric_cls=st.sampled_from(["BleuMetric", "ChrFMetric"]), n_preds=st.integers(min_value=1, max_value=4))
def test_generation_metrics_empty_references_return_zero(metric_cls: str, n_preds: int) -> None:
    """Empty references must short-circuit to 0.0 without importing sacrebleu."""
    from llm.evaluation.metrics import generation

    metric = getattr(generation, metric_cls)()
    key = metric.name
    preds = [f"prediction {i}" for i in range(n_preds)]
    assert metric.compute(preds, []) == {key: 0.0}
    assert metric.compute([], preds) == {key: 0.0}


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(output=st.sampled_from(["", "   ", "\n"]), n_valid=st.integers(min_value=1, max_value=3))
def test_sft_dataset_drops_empty_response_rows(tmp_path, output: str, n_valid: int) -> None:
    """An empty output leaves zero supervised tokens and must be dropped at load."""
    from llm.data.datasets.sft import SFTDataset
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tokenizer = SimpleCharacterTokenizer(
        ['abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,!?0123456789:#"{}()\n']
    )
    rows = [{"instruction": "Say hi.", "input": "", "output": output}]
    rows += [{"instruction": "Say hi.", "input": "", "output": f"answer {i}"} for i in range(n_valid)]
    path = tmp_path / "sft.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    dataset = SFTDataset(path, tokenizer=tokenizer, max_seq_len=64)
    assert len(dataset) == n_valid
    for i in range(len(dataset)):
        item = dataset[i]
        assert int((item["labels"] != -100).sum()) > 0
