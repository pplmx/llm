"""Tests for :mod:`llm.data.compressed` — transparent corpus decompression.

The reader exists because a compressed corpus used to fail with a
``UnicodeDecodeError`` from inside the tokenizer: a message that names
neither the file nor the cause. Each test below reads a real compressed file
back through the same public entry point the datasets use, so a format that
silently stops being handled shows up as a wrong payload rather than as a
passing detector test.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
from compression import zstd
from pathlib import Path
from typing import Any

import pytest

from llm.data.compressed import compression_label, detect_compression, open_text

CORPUS = "alpha\nbeta\ngamma\n"


def _write(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


class TestDetectCompression:
    def test_plain_text_is_none(self, tmp_path: Path):
        path = _write(tmp_path / "plain.txt", CORPUS.encode())

        assert detect_compression(path) is None
        assert compression_label(path) == "none"

    @pytest.mark.parametrize(
        ("name", "compress", "expected"),
        [
            ("c.gz", lambda b: gzip.compress(b), "gzip"),
            ("c.bz2", lambda b: bz2.compress(b), "bz2"),
            ("c.xz", lambda b: lzma.compress(b), "xz"),
            ("c.zst", lambda b: zstd.compress(b), "zstd"),
        ],
    )
    def test_each_container_is_identified(self, tmp_path: Path, name: str, compress, expected: str):
        path = _write(tmp_path / name, compress(CORPUS.encode()))

        assert detect_compression(path) == expected
        assert compression_label(path) == expected

    def test_detection_uses_magic_bytes_not_the_extension(self, tmp_path: Path):
        """A corpora directory routinely mislabels its shards.

        ``c4`` shards named ``.jsonl`` are commonly gzipped in place. Reading
        by extension would decode compressed bytes as text.
        """
        path = _write(tmp_path / "shard.jsonl", gzip.compress(CORPUS.encode()))

        assert detect_compression(path) == "gzip"

    def test_a_plain_file_named_like_a_compressed_one_stays_plain(self, tmp_path: Path):
        """The inverse mistake must not be assumed-compressed either."""
        path = _write(tmp_path / "corpus.txt.gz", CORPUS.encode())

        assert detect_compression(path) is None
        assert open_text(path).read() == CORPUS


class TestOpenText:
    @pytest.mark.parametrize(
        ("name", "compress"),
        [
            ("c.txt", lambda b: b),
            ("c.gz", gzip.compress),
            ("c.bz2", bz2.compress),
            ("c.xz", lzma.compress),
            ("c.zst", zstd.compress),
        ],
    )
    def test_reads_every_supported_container(self, tmp_path: Path, name: str, compress: Any):
        path = _write(tmp_path / name, compress(CORPUS.encode()))

        with open_text(path) as handle:
            assert handle.read() == CORPUS

    @pytest.mark.parametrize(
        "name",
        ["c.txt", "c.gz", "c.bz2", "c.xz", "c.zst"],
    )
    def test_line_iteration_matches_a_plain_file(self, tmp_path: Path, name: str):
        """The callers all iterate lines; a handle that only supports ``read``
        would pass a naive roundtrip test and still break every dataset."""
        compressors = {
            "c.txt": lambda b: b,
            "c.gz": gzip.compress,
            "c.bz2": bz2.compress,
            "c.xz": lzma.compress,
            "c.zst": zstd.compress,
        }
        path = _write(tmp_path / name, compressors[name](CORPUS.encode()))

        with open_text(path) as handle:
            assert [line.rstrip("\n") for line in handle] == ["alpha", "beta", "gamma"]

    def test_decodes_non_ascii(self, tmp_path: Path):
        """UTF-8 is the whole corpus convention; a latin-1 default would pass
        the ASCII-only tests above and corrupt real text."""
        text = "第一行\n第二行\n"
        path = _write(tmp_path / "cjk.zst", zstd.compress(text.encode("utf-8")))

        with open_text(path) as handle:
            assert handle.read() == text

    def test_missing_file_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            open_text(tmp_path / "does-not-exist.txt.gz").read()


class TestDatasetsReadCompressedCorpora:
    """The datasets, not just the helper, must accept a compressed corpus."""

    def test_text_dataset_reads_a_gzipped_corpus(self, tmp_path: Path):
        from llm.data.datasets.text import TextDataset
        from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

        path = _write(tmp_path / "corpus.txt.gz", gzip.compress(b"hello world\n"))

        tokenizer = SimpleCharacterTokenizer([" ", "\n", *"helowrd"])
        dataset = TextDataset(file_path=str(path), tokenizer=tokenizer, max_seq_len=8)

        assert len(dataset) > 0

    def test_prompt_dataset_reads_a_zstd_corpus(self, tmp_path: Path):

        from llm.data.datasets.prompt import PromptDataset

        rows = b'{"prompt": "from zstd"}\n'
        path = _write(tmp_path / "prompts.jsonl.zst", zstd.compress(rows))

        assert PromptDataset(path).prompts == ["from zstd"]

    def test_local_line_source_reads_a_compressed_corpus(self, tmp_path: Path):
        from llm.data.sources import LocalLineTextSource

        path = _write(tmp_path / "data.txt.gz", gzip.compress(b"one\ntwo\n"))

        assert list(LocalLineTextSource(path).iter_texts()) == ["one", "two"]

    def test_sft_dataset_reads_a_bzipped_corpus(self, tmp_path: Path):
        from llm.data.datasets.sft import SFTDataset
        from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

        # Alpaca schema: ``output`` is the supervised half (``response`` is
        # ignored by the default template, which made the row look empty).
        rows = b'{"instruction": "hi", "output": "there"}\n'
        path = _write(tmp_path / "sft.jsonl.bz2", bz2.compress(rows))

        tokenizer = SimpleCharacterTokenizer([" ", "\n", *"hithere"])
        dataset = SFTDataset(file_path=path, tokenizer=tokenizer, max_seq_len=32)

        assert len(dataset) == 1
