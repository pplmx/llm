"""Invariants for the BPE tokenizer's round-trip and persistence boundaries.

Evidence for TOK-1 and TOK-2 in ``docs/verification/invariants.md``.

Byte-level BPE with a full byte alphabet and ``lowercase=False`` is supposed to
be lossless (`decode(encode(x)) == x`); the documented exception is the
lower-casing normalizer, which is lossy by design and must decode to
``x.lower()``. Save/load must preserve the vocabulary and both directions.

Both properties are tested on finite samples against the external
``tokenizers`` runtime, so they are marked tested (not proved).

Run with::

    uv run --frozen pytest tests/verification/test_tokenizer_bpe_invariants.py -q
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm.tokenization.bpe_tokenizer import BPETokenizer

pytestmark = pytest.mark.quick

CORPUS = (
    "Hello World!\n"
    "Unicode: héllo — 世界 🙂\n"
    "the quick brown fox jumps over the lazy dog\n"
    "hello hello HELLO World world\n"
)

SAMPLES = (
    "",
    "Hello World!",
    "héllo — 世界 🙂",
    "a b\nc\td",
    "the quick brown fox",
    "0123456789 !@#$%^&*()",
)


@pytest.fixture(scope="module")
def corpus_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("bpe-corpus") / "corpus.txt"
    path.write_text(CORPUS, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def lossless_bpe(corpus_file: Path) -> BPETokenizer:
    return BPETokenizer.train([str(corpus_file)], vocab_size=300, min_frequency=1, lowercase=False)


def test_tok_1_byte_level_bpe_round_trips_when_lowercasing_is_off(lossless_bpe: BPETokenizer):
    """TOK-1 (tested): ``decode(encode(x)) == x`` for lowercase=False.

    The trainer seeds the full byte alphabet and the ByteLevel decoder maps
    bytes back, so any UTF-8 text can be represented without an UNK; the finite
    sample covers ASCII, accents, CJK, an emoji, control whitespace and the
    empty string. Marked tested because the loop is checked on samples, not
    proved for every string.
    """
    ids = lossless_bpe.encode("")
    assert ids == []
    assert lossless_bpe.decode(ids) == ""
    for text in SAMPLES:
        encoded = lossless_bpe.encode(text)
        assert all(isinstance(token_id, int) for token_id in encoded)
        assert lossless_bpe.decode(encoded) == text, f"lossless BPE round-trip failed for {text!r}"


def test_tok_2_lowercasing_is_lossy_by_exactly_lower_and_save_load_preserves_the_vocab(
    corpus_file: Path,
):
    """TOK-2 (tested): lowercase=True decodes to ``x.lower()``; save/load is stable.

    The normalizer is documented as lossy: case information is dropped, so
    ``decode(encode("HELLO")) == "hello"`` and the round-trip is exact only for
    already-lowercase text. Saving and reloading must preserve ``vocab_size``
    and both encode/decode results (the tokenizer file is self-contained).
    """
    lower = BPETokenizer.train([str(corpus_file)], vocab_size=300, min_frequency=1, lowercase=True)
    for text in ("Hello World!", "HELLO", "héllo — 世界"):
        assert lower.decode(lower.encode(text)) == text.lower()

    saved = corpus_file.parent / "tokenizer.json"
    lower.save(str(saved))
    loaded = BPETokenizer.load(str(saved))
    assert loaded.vocab_size == lower.vocab_size
    for text in SAMPLES:
        assert loaded.encode(text) == lower.encode(text)
        assert loaded.decode(lower.encode(text)) == lower.decode(lower.encode(text))

    # The lossless variant's file is equally self-contained.
    lossless = BPETokenizer.train([str(corpus_file)], vocab_size=300, min_frequency=1, lowercase=False)
    lossless_path = corpus_file.parent / "lossless.json"
    lossless.save(str(lossless_path))
    reloaded = BPETokenizer.load(str(lossless_path))
    assert reloaded.vocab_size == lossless.vocab_size
    assert reloaded.decode(reloaded.encode("Hello — 世界 🙂")) == "Hello — 世界 🙂"
