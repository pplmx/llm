"""Tests for :class:`llm.tokenization.tokenizer.HFTokenizer`.

The class had no tests at all — 13 of its 40 statements were uncovered, the
whole of it reachable with a locally-built tokenizer directory (no network).
The gap mattered because of the ``pad_token`` fallback in ``__init__``: an HF
tokenizer that ships without a pad token gets ``pad = eos``, and
``serving/batch_engine.py`` has a dedicated branch for that case (masking the
pad id would otherwise suppress the EOS halt signal and every request would run
to ``max_new_tokens``). Nothing pinned the fallback, so the shared-id
configuration the engine special-cases rested on an untested assumption.

The fixtures build a tiny ``WordLevel`` tokenizer and save it to ``tmp_path``,
so these tests exercise the real ``AutoTokenizer.from_pretrained`` path without
touching the network or the HF cache.
"""

# ruff: noqa: S106
# S106 (hardcoded password) fires on the tokenizer keyword arguments below
# (``unk_token`` / ``eos_token`` / ``pad_token`` / ``bos_token``). They are
# vocabulary entries for a throwaway test tokenizer, not credentials.

from __future__ import annotations

import pathlib

import pytest

from llm.tokenization.tokenizer import HFTokenizer

pytest.importorskip("transformers", reason="transformers is an optional dependency")


def _write_tokenizer(
    directory: pathlib.Path,
    *,
    vocab: dict[str, int],
    with_pad: bool,
) -> pathlib.Path:
    """Save a minimal ``WordLevel`` tokenizer to ``directory`` and return it."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<eos>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<pad>" if with_pad else None,
    )
    fast.save_pretrained(str(directory))
    return directory


@pytest.fixture
def tokenizer_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """A tokenizer that DOES declare a pad token."""
    return _write_tokenizer(
        tmp_path / "with_pad",
        vocab={"<pad>": 0, "<eos>": 1, "hello": 2, "world": 3},
        with_pad=True,
    )


@pytest.fixture
def tokenizer_dir_no_pad(tmp_path: pathlib.Path) -> pathlib.Path:
    """A tokenizer with an EOS but no pad — the GPT-2-style configuration."""
    return _write_tokenizer(
        tmp_path / "no_pad",
        vocab={"<eos>": 0, "hello": 1, "world": 2},
        with_pad=False,
    )


@pytest.fixture
def tokenizer_dir_with_template(tmp_path: pathlib.Path) -> pathlib.Path:
    """A tokenizer whose post-processor WRAPS the sequence in special tokens.

    The plain fixtures above encode ``"hello world"`` to the same ids whether or
    not special tokens are requested, which makes an
    ``add_special_tokens=False`` assertion vacuous — removing the flag left the
    test green. A template processor (BOS … EOS) makes the two calls differ, so
    the assertion can actually fail.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    directory = tmp_path / "with_template"
    backend = Tokenizer(
        models.WordLevel(
            vocab={"<pad>": 0, "<eos>": 1, "<bos>": 2, "hello": 3, "world": 4},
            unk_token="<eos>",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", 2), ("<eos>", 1)],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        pad_token="<pad>",
        bos_token="<bos>",
    )
    fast.save_pretrained(str(directory))
    return directory


class TestConstructionAndProperties:
    def test_loads_from_a_local_directory(self, tokenizer_dir):
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        assert tokenizer.vocab_size == 4

    def test_special_token_ids_are_exposed(self, tokenizer_dir):
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        assert tokenizer.pad_token_id == 0
        assert tokenizer.eos_token_id == 1

    def test_bos_token_id_is_none_when_absent(self, tokenizer_dir):
        """A missing BOS must stay ``None`` rather than being invented."""
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        assert tokenizer.bos_token_id is None

    def test_constructor_accepts_a_directory_string(self, tokenizer_dir):
        """The public constructor path (``from_pretrained`` delegates to it)."""
        tokenizer = HFTokenizer(str(tokenizer_dir))
        assert tokenizer.vocab_size == 4


class TestPadTokenFallback:
    def test_missing_pad_falls_back_to_eos(self, tokenizer_dir_no_pad):
        """A tokenizer with no pad gets ``pad = eos``.

        This is the configuration ``batch_engine`` special-cases: when pad and
        eos are the SAME id, masking the pad logit would also mask the halt
        signal, so the engine skips the mask instead. The fallback living here
        is what makes that shared id exist, so it is pinned.
        """
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir_no_pad))
        assert tokenizer.eos_token_id == 0
        assert tokenizer.pad_token_id == tokenizer.eos_token_id, (
            "a tokenizer without a pad token must adopt its eos token as pad"
        )

    def test_explicit_pad_token_is_not_overwritten(self, tokenizer_dir):
        """The fallback must not clobber a tokenizer that already has a pad."""
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        assert tokenizer.pad_token_id == 0
        assert tokenizer.eos_token_id == 1
        assert tokenizer.pad_token_id != tokenizer.eos_token_id


class TestEncodeDecode:
    def test_encode_produces_ids_without_special_tokens(self, tokenizer_dir_with_template):
        """``add_special_tokens=False`` keeps BOS/EOS out of the sequence.

        The training and serving paths compute lengths from this output; an
        implicitly added EOS would shift every position id by one.

        Uses the *template* tokenizer on purpose. With a plain tokenizer the
        flag makes no difference and the assertion would pass either way — this
        was verified by deleting the flag, which left the test green until the
        fixture was switched. Here the template would otherwise inject
        ``<bos> … <eos>``.
        """
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir_with_template))
        assert tokenizer.encode("hello world") == [3, 4], (
            "special tokens leaked into the encoded ids: the tokenizer's template "
            "wraps the sequence, so this should be the bare payload"
        )

    def test_encode_roundtrips_through_decode(self, tokenizer_dir):
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        text = "hello world"
        assert tokenizer.decode(tokenizer.encode(text)) == text

    def test_decode_returns_a_real_string(self, tokenizer_dir):
        """``decode`` asserts its own return type; that assertion must hold."""
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        decoded = tokenizer.decode([2, 3])
        assert isinstance(decoded, str)
        assert decoded


class TestSavePretrained:
    def test_saved_directory_can_be_reloaded(self, tokenizer_dir, tmp_path):
        """A saved copy must round-trip through ``from_pretrained``.

        Checkpoints save the tokenizer beside the weights; if that copy cannot
        be reloaded, the resumed run cannot tokenize its own data.
        """
        tokenizer = HFTokenizer.from_pretrained(str(tokenizer_dir))
        out = tmp_path / "resaved"
        tokenizer.save_pretrained(str(out))

        assert (out / "tokenizer_config.json").exists()
        reloaded = HFTokenizer.from_pretrained(str(out))
        assert reloaded.vocab_size == tokenizer.vocab_size
        assert reloaded.encode("hello world") == tokenizer.encode("hello world")


def test_vocab_size_counts_tokens_added_after_loading(tokenizer_dir: pathlib.Path):
    """``vocab_size`` must cover every id the tokenizer can EMIT.

    It used to return ``self._tokenizer.vocab_size``, which is the BASE
    vocabulary and excludes tokens registered after loading — the special tokens
    real checkpoints routinely carry. Measured on a tiny WordLevel tokenizer:
    after ``add_tokens(["<NEW>"])`` the wrapper reported ``vocab_size == 3``
    while ``len(tokenizer) == 4`` and ``encode("<NEW>")`` returned id 3, so a
    model sized from ``vocab_size`` would be built with an embedding that cannot
    index its own tokenizer's output.
    """
    tokenizer = HFTokenizer(str(tokenizer_dir))
    before = tokenizer.vocab_size

    tokenizer._tokenizer.add_tokens(["<NEW>"])
    new_id = tokenizer.encode("<NEW>")[0]

    assert tokenizer.vocab_size == before + 1, (
        "vocab_size still reports the base vocabulary; added tokens are invisible to it"
    )
    assert tokenizer.vocab_size > new_id, (
        f"vocab_size={tokenizer.vocab_size} does not cover the id the tokenizer emits ({new_id})"
    )


def test_vocab_size_matches_the_base_vocabulary_without_added_tokens(tokenizer_dir: pathlib.Path):
    """With no added tokens the two notions agree, so the fix changes nothing."""
    tokenizer = HFTokenizer(str(tokenizer_dir))
    assert tokenizer.vocab_size == len(tokenizer._tokenizer)


# --- incremental decoding of a byte-level vocabulary ------------------------
#
# A byte-level BPE tokenizer splits a multi-byte character across tokens, and
# each fragment decodes ALONE to U+FFFD. Every streaming path in this repo
# accumulated text with ``decode([token_id])``, so a Chinese reply streamed as
# replacement characters while the same ids decoded whole spelled the text
# correctly. These tests pin the decoder that fixes it.


def _write_byte_level_tokenizer(directory: pathlib.Path) -> pathlib.Path:
    """Save a byte-level BPE tokenizer that splits multi-byte characters.

    The corpus is ASCII-only on purpose: the trained vocabulary then has no
    whole-character token for ``中``, so it MUST be produced as several byte
    fragments — which is exactly the case a per-token decode gets wrong.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ['abc def 123 {"a":1} hello world'] * 50,
        trainers.BpeTrainer(
            vocab_size=280,
            special_tokens=["<pad>", "<eos>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")
    fast.save_pretrained(str(directory))
    return directory


@pytest.fixture
def byte_level_tokenizer(tmp_path: pathlib.Path):
    return HFTokenizer.from_pretrained(str(_write_byte_level_tokenizer(tmp_path / "byte_level")))


def test_the_fixture_really_splits_a_multibyte_character(byte_level_tokenizer):
    """Guard the guard: if the vocabulary stopped splitting, the tests below would
    pass vacuously. Assert the precondition they depend on."""
    ids = byte_level_tokenizer.encode("中")
    assert len(ids) > 1, f"the fixture no longer splits '中' into fragments: {ids}"
    # And the per-token decode is genuinely wrong, which is the defect itself.
    joined = "".join(byte_level_tokenizer.decode([i]) for i in ids)
    assert joined != "中", "the fixture stopped reproducing the defect"
    assert "\ufffd" in joined


@pytest.mark.parametrize(
    "text",
    [
        '中文 {"a":1}',
        '{"名字": "张三"}',
        "aaa中bbb",
        "hello",
        "mix 中 and ascii end",
        "中文中文",
        "😀 emoji",
        "a\ufffd b",
    ],
)
def test_incremental_decode_reproduces_the_whole_text(byte_level_tokenizer, text):
    """Streaming must yield exactly what a single full decode yields.

    Concatenating the pushed chunks and the final tail has to equal the text the
    ids stand for — including a character split across tokens, and including a
    genuine U+FFFD that the text itself contains (which must not be confused
    with the one a split character produces).
    """
    from llm.tokenization.tokenizer import IncrementalDecoder

    ids = byte_level_tokenizer.encode(text)
    decoder = IncrementalDecoder(byte_level_tokenizer)
    streamed = "".join(decoder.push(i) for i in ids) + decoder.finalize()
    assert streamed == text, f"streamed {streamed!r} instead of {text!r}"
    assert decoder.full_text == text


def test_incremental_decode_never_emits_half_a_character(byte_level_tokenizer):
    """No chunk may end with a replacement character.

    That is the whole point: a caller renders each chunk as it arrives, so a
    half-decoded character would be shown as tofu and could never be repaired.
    """
    from llm.tokenization.tokenizer import IncrementalDecoder

    text = "中文测试 😀 end"
    decoder = IncrementalDecoder(byte_level_tokenizer)
    chunks = [decoder.push(i) for i in byte_level_tokenizer.encode(text)]
    chunks.append(decoder.finalize())
    assert "".join(chunks) == text
    for chunk in chunks:
        assert not chunk.endswith("\ufffd"), f"a chunk ended mid-character: {chunk!r}"


def test_incremental_decode_holds_back_until_the_character_completes(byte_level_tokenizer):
    """The fragments of one character must not be emitted separately."""
    from llm.tokenization.tokenizer import IncrementalDecoder

    ids = byte_level_tokenizer.encode("中")
    decoder = IncrementalDecoder(byte_level_tokenizer)
    chunks = [decoder.push(i) for i in ids]
    # Everything except the last fragment yields nothing: the character is not
    # complete until the final byte arrives.
    assert "".join(chunks[:-1]) == "", f"a partial character was emitted: {chunks}"
    assert chunks[-1] == "中", f"the completed character was not emitted whole: {chunks}"


def test_incremental_decode_reports_a_stream_cut_mid_character(byte_level_tokenizer):
    """A stream truncated inside a character must still yield something sane.

    ``finalize`` is the caller's signal that generation ended; it must not drop
    the held text silently, and it must not leave the decoder claiming more was
    emitted than the ids support.
    """
    from llm.tokenization.tokenizer import IncrementalDecoder

    ids = byte_level_tokenizer.encode("中")
    decoder = IncrementalDecoder(byte_level_tokenizer)
    first = decoder.push(ids[0])
    assert first == "", "a single byte fragment cannot be a character"
    tail = decoder.finalize()
    # Either the fragment completed (only possible if the fixture did not split)
    # or nothing more can be said: in both cases the parts agree with full_text.
    assert first + tail == decoder.full_text
