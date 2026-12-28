"""Property tests for incremental streaming decode, end to end.

Bugs (guards ``stream-decodes-whole-characters`` and ``stream-flushes-the-decoder``,
commits ``dded2998`` and ``7785dfd1``): every streaming path accumulated
``tokenizer.decode([token_id])``, one token at a time. A byte-level BPE
tokenizer splits a multi-byte character across tokens, and each fragment
decodes ALONE to U+FFFD: measured, ``中`` is three tokens whose individual
decodes are ``'�', '�', '�'`` while ``decode`` of all three is ``中``, so a
Chinese reply streamed as tofu while the non-streamed reply spelled it
correctly. The eager loop also failed to flush the incremental decoder on exit,
so a stream cut mid-character silently dropped its tail.

The property is stated against the non-streaming contract: concatenating every
chunk the stream yields must equal ``tokenizer.decode`` of the token ids the
model produced (including a truncated final character, which decode reports as
U+FFFD), and no chunk may turn a split character into U+FFFD before that.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable

import torch
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import llm.generation.eager as eager
from llm.generation.eager import stream_generate
from llm.models.decoder import DecoderModel

_ALPHABET = "aé中🙂ß"
_VOCAB_SIZE = 256


class _ByteChunkTokenizer:
    """A byte-level vocabulary: each token id owns one chunk of UTF-8 bytes."""

    pad_token_id: int | None = None
    eos_token_id: int | None = None
    vocab_size = _VOCAB_SIZE

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = {index + 1: chunk for index, chunk in enumerate(chunks)}

    def encode(self, text: str) -> list[int]:
        _ = text
        return [0]

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self._chunks.get(token_id, b"") for token_id in ids)
        return raw.decode("utf-8", errors="replace")


@functools.cache
def _tiny_model() -> DecoderModel:
    """One small real model for the whole module: the logits are replaced anyway."""
    return DecoderModel(
        vocab_size=_VOCAB_SIZE,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=64,
        device="cpu",
    )


def _forcing_processor(ids: list[int]) -> Callable[[torch.Tensor, str], torch.Tensor]:
    pending = list(ids)

    def processor(logits: torch.Tensor, _text: str) -> torch.Tensor:
        if not pending:
            return logits
        target = pending.pop(0)
        masked = torch.full_like(logits, -1e9)
        masked[target] = 0.0
        return masked

    return processor


def _stream(model: DecoderModel, tokenizer: _ByteChunkTokenizer, ids: list[int]) -> str:
    chunks = stream_generate(
        model,
        tokenizer,  # type: ignore[arg-type]
        "p",
        max_new_tokens=len(ids),
        temperature=0.0,
        use_cache=True,
        logits_processor=_forcing_processor(ids),
    )
    return "".join(chunks)


@st.composite
def _split_text(draw: st.DrawFn) -> tuple[str, list[bytes]]:
    text = draw(st.text(alphabet=_ALPHABET, min_size=1, max_size=5))
    payload = text.encode("utf-8")
    cuts = (
        []
        if len(payload) < 2
        else sorted(draw(st.lists(st.integers(min_value=1, max_value=len(payload) - 1), unique=True, max_size=8)))
    )
    boundaries = [0, *cuts, len(payload)]
    chunks = [payload[start:end] for start, end in itertools.pairwise(boundaries)]
    return text, chunks


@settings(max_examples=8, deadline=None, derandomize=True)
@given(_split_text())
def test_streamed_text_equals_the_non_streamed_decode(case: tuple[str, list[bytes]]) -> None:
    text, chunks = case
    tokenizer = _ByteChunkTokenizer(chunks)
    ids = list(range(1, len(chunks) + 1))
    streamed = _stream(_tiny_model(), tokenizer, ids)

    assert streamed == tokenizer.decode(ids)
    assert streamed == text, "a character split across tokens must be assembled, not replaced with U+FFFD"
    assert "\ufffd" not in streamed


@settings(max_examples=8, deadline=None, derandomize=True)
@given(_split_text())
def test_batch_generate_with_a_stop_decodes_whole_characters(case: tuple[str, list[bytes]]) -> None:
    _text, chunks = case
    tokenizer = _ByteChunkTokenizer(chunks)
    ids = list(range(1, len(chunks) + 1))
    expected = tokenizer.decode([0]) + tokenizer.decode(ids)
    forced = iter(ids)
    original = eager.sample_next_token
    eager.sample_next_token = lambda *a, **k: next(forced)
    try:
        result = eager.batch_generate(
            _tiny_model(),
            tokenizer,  # type: ignore[arg-type]
            ["p"],
            max_new_tokens=len(ids),
            temperature=0.0,
            stop="ZZZ",
            use_cache=False,
        )
    finally:
        eager.sample_next_token = original
    assert result == [expected]
    assert "\ufffd" not in result[0] or "\ufffd" in tokenizer.decode(ids)


@settings(max_examples=8, deadline=None, derandomize=True)
@given(_split_text())
def test_a_stream_cut_mid_character_reports_its_held_tail(case: tuple[str, list[bytes]]) -> None:
    """A truncated stream must report what decode of its ids reports, not nothing."""
    _text, chunks = case
    assume(len(chunks) >= 2)
    tokenizer = _ByteChunkTokenizer(chunks)
    ids = list(range(1, len(chunks)))  # drop the final chunk: the tail is incomplete
    expected = tokenizer.decode(ids)
    assume(expected.endswith("\ufffd"))

    streamed = _stream(_tiny_model(), tokenizer, ids)
    assert streamed == expected, (
        f"the eager stream dropped the decoder tail: streamed {streamed!r}, decode(ids) is {expected!r}"
    )
