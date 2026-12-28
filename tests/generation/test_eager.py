"""Tests for the eager generation path (``llm.generation.eager``).

These tests close coverage gaps in:

- ``_mask_pad_logits``: ``pad_token_id is None`` early-return and
  out-of-bounds-skip branches.
- ``stream_generate``: prompt truncation when the prefill exceeds
  ``max_seq_len``, penalty / logit-bias application branches, and the
  stop-sequence buffer logic (suffix match, safe-prefix flush,
  final flush on loop exit).
- ``generate``: the non-streaming convenience wrapper around
  ``stream_generate`` (with and without stop sequences, with and
  without KV cache).
- ``batch_generate``: empty-prompt short-circuit, penalty / logit-bias
  application, the up-front ``max_new_tokens >= max_seq_len`` rejection
  (shared guard with ``stream_generate``), and stop-sequence
  truncation during the decode loop.
"""

# ruff: noqa: S106
# S106 (hardcoded password) fires on the ``eos_token`` / ``pad_token`` keyword
# arguments used to build the byte-level test tokenizer below. They are
# vocabulary entries for a throwaway fixture, not credentials.

from __future__ import annotations

import pathlib
from unittest.mock import MagicMock, patch

import pytest
import torch

from llm.generation.eager import (
    _mask_pad_logits,
    _normalize_stop,
    batch_generate,
    generate,
    stream_generate,
)
from llm.models.decoder import DecoderModel

# ---------------------------------------------------------------------------
# Test tokenizers
# ---------------------------------------------------------------------------


class _CharTokenizer:
    """Character-level tokenizer mapping token id ``i`` to ``chr(ord('a') + i % 26)``.

    ``encode`` returns a fixed list of ``prompt_ids`` regardless of input,
    which is enough to control the prefill length in truncation tests.
    """

    pad_token_id: int = 0

    def __init__(self, prompt_ids: list[int] | None = None) -> None:
        self._prompt_ids = prompt_ids or [1]

    def encode(self, text: str) -> list[int]:
        return list(self._prompt_ids)

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i % 26) for i in ids)


class _NoPadTokenizer:
    """Tokenizer without a ``pad_token_id`` attribute.

    Used to exercise the ``getattr(tokenizer, "pad_token_id", None) -> None``
    path in ``_mask_pad_logits``.
    """

    def encode(self, text: str) -> list[int]:
        return [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i % 26) for i in ids)


class _OutOfBoundsPadTokenizer:
    """Tokenizer whose ``pad_token_id`` exceeds the model vocabulary.

    Forces ``_mask_pad_logits`` to skip masking (the ``0 <= id < vocab``
    guard is False).
    """

    pad_token_id: int = 999

    def encode(self, text: str) -> list[int]:
        return [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i % 26) for i in ids)


def _make_stop_tokenizer(sequence: list[str]):
    """Return a tokenizer whose ``decode`` emits one character from *sequence*
    per call, cycling through the list.

    The ``encode`` always returns ``[1]`` (single prompt token).
    """

    class _StopTok(_CharTokenizer):
        def __init__(self):
            super().__init__([1])
            self._idx = 0

        def decode(self, ids: list[int]) -> str:
            ch = sequence[self._idx % len(sequence)]
            self._idx += 1
            return ch

    return _StopTok


# ---------------------------------------------------------------------------
# _mask_pad_logits
# ---------------------------------------------------------------------------


def test_mask_pad_logits_none_skips():
    """``pad_token_id is None`` → early return, logits unchanged (line 20)."""
    logits = torch.zeros(10)
    original = logits.clone()
    _mask_pad_logits(logits, None)
    assert torch.equal(logits, original)


def test_mask_pad_logits_out_of_bounds_skips():
    """``pad_token_id >= vocab_size`` → no masking, logits unchanged
    (covers the ``22->exit`` branch at line 22)."""
    logits = torch.zeros(10)
    original = logits.clone()
    _mask_pad_logits(logits, pad_token_id=999)
    assert torch.equal(logits, original)


def test_mask_pad_logits_negative_pad_skips():
    """Negative ``pad_token_id`` → no masking (also covers ``22->exit``)."""
    logits = torch.zeros(10)
    original = logits.clone()
    _mask_pad_logits(logits, pad_token_id=-1)
    assert torch.equal(logits, original)


def test_mask_pad_logits_1d_masks_pad():
    """1-D logits: the pad token logit is set to ``-inf``."""
    logits = torch.zeros(10)
    _mask_pad_logits(logits, pad_token_id=3)
    assert logits[3].item() == float("-inf")


def test_mask_pad_logits_2d_masks_pad():
    """2-D logits: the pad token column is set to ``-inf`` across the batch."""
    logits = torch.zeros(4, 10)
    _mask_pad_logits(logits, pad_token_id=5)
    assert torch.all(logits[:, 5] == float("-inf"))


def test_mask_pad_logits_skips_when_pad_equals_eos():
    """``pad_token_id == eos_token_id`` (GPT-2/Qwen2.5 HF tokenizers, and the
    ``HFTokenizer`` pad fallback) must NOT be masked — masking it sets the EOS
    logit to ``-inf`` at every decode step, so EOS can never be sampled and
    generation runs to ``max_new_tokens``."""
    logits = torch.zeros(12)
    _mask_pad_logits(logits, pad_token_id=5, eos_token_id=5)
    assert logits[5].item() != float("-inf")
    # distinct ids still mask the pad
    logits2 = torch.zeros(12)
    _mask_pad_logits(logits2, pad_token_id=5, eos_token_id=9)
    assert logits2[5].item() == float("-inf")


def test_mask_pad_logits_skips_when_pad_in_eos_list():
    """Same skip when the tokenizer exposes ``eos_token_id`` as a LIST that
    happens to contain the pad id (HF can return a sequence)."""
    logits = torch.zeros(12)
    _mask_pad_logits(logits, pad_token_id=5, eos_token_id=[5, 6])
    assert logits[5].item() != float("-inf")
    logits2 = torch.zeros(4, 12)
    _mask_pad_logits(logits2, pad_token_id=7, eos_token_id=[5, 7])
    assert torch.all(logits2[:, 7] != float("-inf"))


# ---------------------------------------------------------------------------
# _normalize_stop
# ---------------------------------------------------------------------------


def test_normalize_stop_none():
    assert _normalize_stop(None) is None


def test_normalize_stop_empty_string():
    assert _normalize_stop("") is None


def test_normalize_stop_single_string():
    assert _normalize_stop("END") == ["END"]


def test_normalize_stop_list_preserves_order():
    assert _normalize_stop(["A", "B"]) == ["A", "B"]


def test_normalize_stop_empty_list():
    assert _normalize_stop([]) is None


def test_normalize_stop_filters_empty_strings():
    assert _normalize_stop(["", "OK"]) == ["OK"]


def test_normalize_stop_all_empty():
    assert _normalize_stop(["", ""]) is None


# ---------------------------------------------------------------------------
# stream_generate — prompt truncation
# ---------------------------------------------------------------------------


def _make_recording_model(device):
    """Tiny DecoderModel that records every ``input_ids`` seen by ``forward``.

    Uses the same dimensions as the ``tiny_model`` fixture (vocab=100,
    hidden=16, layers=1, heads=2, max_seq_len=16) but subclasses
    ``DecoderModel`` so we can spy on the prefill input without mocking.
    """
    from llm.models.decoder import DecoderModel

    class _RecordingModel(DecoderModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.seen_inputs: list[torch.Tensor] = []

        def forward(self, *args, **kwargs):
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args:
                input_ids = args[0]
            self.seen_inputs.append(input_ids.detach().clone())
            return super().forward(*args, **kwargs)

    model = _RecordingModel(
        vocab_size=100,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
        device=device,
    )
    model.eval()
    return model


def test_stream_generate_truncates_long_prompt(device):
    """When ``len(prompt) + max_new_tokens > max_seq_len``, the prompt is
    truncated to the last ``max_seq_len - max_new_tokens`` tokens before
    the prefill forward pass (covers lines 85-88).

    ``max_seq_len=16``; with ``max_new_tokens=4`` and a 20-token prompt,
    the prompt should be truncated to 12 tokens.
    """
    prompt_ids = list(range(1, 21))  # 20 tokens
    tokenizer = _CharTokenizer(prompt_ids)
    recording_model = _make_recording_model(device)

    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        list(
            stream_generate(
                model=recording_model,
                tokenizer=tokenizer,
                prompt="long",
                max_new_tokens=4,
                temperature=0.0,
            )
        )

    # First forward is the prefill — it should have exactly 12 tokens.
    assert len(recording_model.seen_inputs) >= 1
    assert recording_model.seen_inputs[0].shape[-1] == 12


def test_stream_generate_no_truncation_when_prompt_fits(device):
    """When ``len(prompt) + max_new_tokens <= max_seq_len``, no truncation.

    ``max_seq_len=16``, ``max_new_tokens=4``, prompt of 3 tokens → 7 <= 16.
    """
    tokenizer = _CharTokenizer([1, 2, 3])
    recording_model = _make_recording_model(device)

    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        list(
            stream_generate(
                model=recording_model,
                tokenizer=tokenizer,
                prompt="abc",
                max_new_tokens=4,
                temperature=0.0,
            )
        )

    assert len(recording_model.seen_inputs) >= 1
    assert recording_model.seen_inputs[0].shape[-1] == 3


# ---------------------------------------------------------------------------
# stream_generate — stop sequences
# ---------------------------------------------------------------------------


def test_stream_generate_stop_matches_as_suffix(tiny_model):
    """A stop sequence that becomes a suffix halts generation and excludes
    the stop string from the output (covers lines 137-145).

    Tokens emit 'a','b','c','d','E','N','D' — stop "END" matches at the
    buffer "dEND" boundary; the 'd' prefix is yielded and generation
    stops.
    """
    tok = _make_stop_tokenizer(["a", "b", "c", "d", "E", "N", "D", "x", "y"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=12,
            temperature=0.0,
            stop="END",
        )
    )
    # 'a','b','c' yielded as safe prefixes; 'd' yielded when 'END' matches.
    assert "".join(chunks) == "abcd"


def test_stream_generate_stop_first_token_is_stop(tiny_model):
    """Stop sequence equal to the very first token yields nothing and
    returns immediately (covers the ``prefix == ""`` branch skip at
    line 143-144)."""
    tok = _make_stop_tokenizer(["X", "a", "b"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=4,
            temperature=0.0,
            stop="X",
        )
    )
    assert chunks == []


def test_stream_generate_stop_never_matches_flushes_buffer(tiny_model):
    """When no stop sequence ever matches, all generated characters are
    yielded and the buffer is flushed at loop end (covers lines 171-172).

    Tokens emit 'a','b','c','d' — stop "ZZZ" never matches; buffer stays
    small ( <= max_stop_len=3), so nothing is yielded during the loop.
    The final flush at line 171-172 emits "abcd".
    """
    tok = _make_stop_tokenizer(["a", "b", "c", "d"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=4,
            temperature=0.0,
            stop="ZZZ",
        )
    )
    assert "".join(chunks) == "abcd"


def test_stream_generate_stop_buffer_exceeds_max_stop_len(tiny_model):
    """When the buffer grows beyond ``max_stop_len`` without a match,
    the safe prefix is yielded and the tail is retained (covers
    lines 148-151).

    Tokens emit 'a','b','c','d','e','f','g','h' with stop "ZZ"
    (max_stop_len=2).  The buffer exceeds 2 chars repeatedly, yielding
    safe prefixes; at loop end the remaining tail is flushed.
    """
    tok = _make_stop_tokenizer(["a", "b", "c", "d", "e", "f", "g", "h"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=8,
            temperature=0.0,
            stop="ZZ",
        )
    )
    # Every character ends up in the output — some as safe-prefix yields,
    # the rest as the final flush.
    assert "".join(chunks) == "abcdefgh"


def test_stream_generate_stop_list_first_match_wins(tiny_model):
    """Multiple stops — the first to match as a suffix wins.

    Tokens emit 'x','y','S','T','O','P' with stop=["S","STOP"].
    max_stop_len=4 (len of "STOP"), so the buffer grows to "xy"
    before "S" is appended.  "xyS" ends with "S" (the first stop in
    the list) — the prefix "xy" is yielded and generation halts.
    """
    tok = _make_stop_tokenizer(["x", "y", "S", "T", "O", "P", "a"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=10,
            temperature=0.0,
            stop=["S", "STOP"],
        )
    )
    assert "".join(chunks) == "xy"


def test_stream_generate_no_stop_yields_every_token(tiny_model):
    """With ``stop=None``, every token is yielded directly (covers the
    ``else`` branch at line 152-153)."""
    tok = _make_stop_tokenizer(["a", "b", "c"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=3,
            temperature=0.0,
        )
    )
    assert "".join(chunks) == "abc"


# ---------------------------------------------------------------------------
# stream_generate — penalty / logit-bias branches (lines 119-126)
# ---------------------------------------------------------------------------


def test_stream_generate_repetition_penalty_branch(tiny_model):
    """``repetition_penalty != 1.0`` reaches the fused penalty pipeline."""
    tok = _make_stop_tokenizer(["a", "b", "c"])
    with patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy:
        list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok(),
                prompt="p",
                max_new_tokens=3,
                temperature=0.0,
                repetition_penalty=1.5,
            )
        )
    assert any(c.kwargs.get("repetition_penalty") == 1.5 for c in spy.call_args_list)


def test_stream_generate_frequency_penalty_branch(tiny_model):
    """``frequency_penalty != 0.0`` reaches the fused penalty pipeline."""
    tok = _make_stop_tokenizer(["a", "b", "c"])
    with patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy:
        list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok(),
                prompt="p",
                max_new_tokens=3,
                temperature=0.0,
                frequency_penalty=0.5,
            )
        )
    assert any(c.kwargs.get("frequency_penalty") == 0.5 for c in spy.call_args_list)


def test_stream_generate_presence_penalty_branch(tiny_model):
    """``presence_penalty != 0.0`` reaches the fused penalty pipeline."""
    tok = _make_stop_tokenizer(["a", "b", "c"])
    with patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy:
        list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok(),
                prompt="p",
                max_new_tokens=3,
                temperature=0.0,
                presence_penalty=0.5,
            )
        )
    assert any(c.kwargs.get("presence_penalty") == 0.5 for c in spy.call_args_list)


def test_stream_generate_logit_bias_branch(tiny_model):
    """``logit_bias`` truthy reaches the fused penalty pipeline."""
    tok = _make_stop_tokenizer(["a", "b", "c"])
    with patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy:
        list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok(),
                prompt="p",
                max_new_tokens=3,
                temperature=0.0,
                logit_bias={1: -10.0},
            )
        )
    assert any(c.kwargs.get("logit_bias") == {1: -10.0} for c in spy.call_args_list)


# ---------------------------------------------------------------------------
# stream_generate — no-cache path
# ---------------------------------------------------------------------------


def test_stream_generate_use_cache_false(tiny_model):
    """``use_cache=False`` exercises the no-cache forward-pass branch."""
    tok = _make_stop_tokenizer(["a", "b"])
    chunks = list(
        stream_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=2,
            temperature=0.0,
            use_cache=False,
        )
    )
    assert "".join(chunks) == "ab"


# ---------------------------------------------------------------------------
# stream_generate — pad_token_id edge cases
# ---------------------------------------------------------------------------


def test_stream_generate_pad_token_id_none(tiny_model):
    """Tokenizer without ``pad_token_id`` triggers the ``getattr -> None``
    path in ``_mask_pad_logits`` (line 20)."""
    tok = _NoPadTokenizer()
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        chunks = list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok,
                prompt="p",
                max_new_tokens=2,
                temperature=0.0,
            )
        )
    assert len(chunks) == 2


def test_stream_generate_pad_token_id_out_of_bounds(tiny_model):
    """Tokenizer with ``pad_token_id >= vocab_size`` skips masking
    (covers ``22->exit``)."""
    tok = _OutOfBoundsPadTokenizer()
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        chunks = list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok,
                prompt="p",
                max_new_tokens=2,
                temperature=0.0,
            )
        )
    assert len(chunks) == 2


class _SmallVocabDecoder:
    """Tokenizer whose ``decode`` rejects any id >= its ``vocab_size``.

    Simulates a padded model vocab (or a BPE/HF model served with a char
    tokenizer): the model may emit ids up to its own vocab, but only the
    first ``vocab_size`` are decodable.
    """

    vocab_size: int = 5
    pad_token_id: int = 0

    def encode(self, text: str) -> list[int]:
        return [1]

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for i in ids:
            if i >= self.vocab_size:
                raise KeyError(f"Token ID '{i}' not found in tokenizer vocabulary")
            out.append(chr(ord("a") + i))
        return "".join(out)


def test_stream_generate_masks_undecodable_tail_vocab(tiny_model):
    """a model whose vocab exceeds the tokenizer's must not
    sample a token the tokenizer cannot decode.

    ``sample_next_token`` returns any id in ``[0, model_vocab)``; with a
    padded-vocab model (or a small char tokenizer serving a BPE model), an
    id in ``[tokenizer_vocab, model_vocab)`` used to reach
    ``tokenizer.decode([token_id])`` and raise ``KeyError`` mid-stream —
    after part of the text was already yielded. The tail logits must be
    masked (pinned to ``-inf``) so the sampled id is always decodable.
    """
    bs, seq, vocab = 1, 1, 100  # model emits a 100-wide vocab, tokenizer only 5
    logits = torch.full((bs, seq, vocab), -1.0)
    logits[0, 0, 99] = 10.0  # greedy argmax lands on id 99 (> tokenizer.vocab_size=5)
    tok = _SmallVocabDecoder()

    def _fixed_forward(*_args, **_kwargs):
        return logits, None

    with patch.object(tiny_model, "forward", side_effect=_fixed_forward):
        chunks = list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok,
                prompt="p",
                max_new_tokens=2,
                temperature=0.0,
            )
        )

    # Without the mask the first sampled id (vocab-1) would raise
    # ``KeyError`` in ``decode``. With it, all tail ids are -inf so the
    # sampler picks a decodable one.
    assert chunks, "stream_generate must not crash on a padded-vocab model"
    for text in chunks:
        assert isinstance(text, str)


def test_batch_generate_masks_undecodable_tail_vocab(tiny_model):
    """on the batched path: the ``[B, vocab]`` next-token logits
    are masked too, so a padded-vocab decode never raises ``KeyError``."""
    bs, seq, vocab = 2, 1, 100  # two prompts, 100-wide model vocab
    logits = torch.full((bs, seq, vocab), -1.0)
    logits[:, 0, 99] = 10.0  # greedy argmax lands on id 99 for every row
    tok = _SmallVocabDecoder()

    def _fixed_forward(*_args, **_kwargs):
        return logits, None

    with patch.object(tiny_model, "forward", side_effect=_fixed_forward):
        results = batch_generate(
            model=tiny_model,
            tokenizer=tok,
            prompts=["p", "q"],
            max_new_tokens=2,
            temperature=0.0,
        )

    assert len(results) == 2
    for text in results:
        assert isinstance(text, str), "batched decode must never hit a tail id"


# ---------------------------------------------------------------------------
# generate (non-streaming wrapper)
# ---------------------------------------------------------------------------


def test_stream_generate_rejects_max_new_tokens_at_context(tiny_model):
    """``max_new_tokens >= max_seq_len`` raises up front instead of crashing
    with a cache overflow / out-of-context error mid-stream.

    With ``max_seq_len=16`` and ``max_new_tokens=16`` the prefill is clamped
    to a single token and every decode step still over-runs the KV cache
    (endpoint 17 > 16). Matching the serving tier's up-front ValueError.
    """
    tok = _make_stop_tokenizer(["a", "b", "c", "d", "e"])
    max_seq = getattr(tiny_model, "max_seq_len", None)
    assert max_seq == 16
    with pytest.raises(ValueError, match="max_new_tokens"):
        list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok(),
                prompt="p",
                max_new_tokens=16,
                temperature=0.0,
            )
        )


def test_generate_returns_prompt_plus_generated(tiny_model):
    """``generate`` concatenates the prompt with the streamed tokens."""
    tok = _make_stop_tokenizer(["a", "b", "c"])
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        result = generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="START",
            max_new_tokens=3,
            temperature=0.0,
        )
    assert result == "STARTabc"


def test_generate_with_stop_excludes_stop_string(tiny_model):
    """``generate`` respects stop sequences and excludes the stop string."""
    tok = _make_stop_tokenizer(["a", "b", "X", "a", "b"])
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        result = generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=5,
            temperature=0.0,
            stop="X",
        )
    # "ab" before "X", then "X" matches → stop, exclude "X".
    assert result == "pab"


# ---------------------------------------------------------------------------
# stream_generate — EOS halting (tokenizer.eos_token_id)
# ---------------------------------------------------------------------------


def _make_eos_tokenizer(eos_id: int = 5):
    """``_CharTokenizer`` with an ``eos_token_id`` so EOS halting is reachable."""

    class _EosTok(_CharTokenizer):
        eos_token_id = eos_id

    return _EosTok


def test_stream_generate_halts_on_eos_and_excludes_it(tiny_model):
    """When the model samples its EOS token, generation halts and the EOS
    token is NOT included in the output (previously the eager loop kept
    decoding through ``max_new_tokens`` past EOS, emitting junk)."""
    tok = _make_eos_tokenizer(eos_id=5)  # id 5 decodes to 'f'
    call = {"n": 0}

    def fake_sample(logits, **kw):  # noqa: ARG001
        call["n"] += 1
        return 1 if call["n"] <= 2 else 5  # 'b','b' then EOS

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        chunks = list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok([1]),
                prompt="p",
                max_new_tokens=5,
                temperature=0.0,
            )
        )

    assert "".join(chunks) == "bb"


def test_stream_generate_keeps_eos_emittable_when_pad_equals_eos(tiny_model):
    """pad==eos (GPT-2/Qwen2.5-style) must keep the shared logit reachable:
    the per-step pad mask must not ``-inf`` the EOS id, or generation can
    never halt on EOS and every request runs to ``max_new_tokens``.``"""

    # tokenizer with pad == eos == 5 ('f')
    class _PadEqEos(_CharTokenizer):
        pad_token_id = 5
        eos_token_id = 5

    captured = {}

    def fake_sample(logits, **kw):  # noqa: ARG001
        captured.setdefault("masked", []).append(logits.clone())
        return 1  # 'b' — keep decoding so we observe several steps

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        list(
            stream_generate(
                model=tiny_model,
                tokenizer=_PadEqEos([1]),
                prompt="p",
                max_new_tokens=4,
                temperature=0.0,
            )
        )

    assert captured["masked"], "sampler was never called"
    for masked in captured["masked"]:
        assert masked[5].item() != float("-inf"), "EOS id was masked by the pad mask"


def test_stream_generate_halts_on_list_eos_token_id(tiny_model):
    """A tokenizer whose ``eos_token_id`` is a LIST (HF can expose it as a
    sequence) must still halt on any member id.

    Regression: the backends compared ``token_id == eos_id``, and an int is
    never equal to a list — generation ran to ``max_new_tokens`` with the EOS
    token (and any post-EOS junk) in the output. Same shape ``_normalize_eos_ids``
    guards in the RLHF trainer.
    """
    tok = _make_eos_tokenizer(eos_id=[5, 6])  # id 5 ('f') and 6 ('g') both EOS
    call = {"n": 0}

    def fake_sample(logits, **kw):  # noqa: ARG001
        call["n"] += 1
        return 1 if call["n"] <= 2 else 5  # 'b','b' then EOS(5)

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        chunks = list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok([1]),
                prompt="p",
                max_new_tokens=5,
                temperature=0.0,
            )
        )

    assert "".join(chunks) == "bb"


def test_stream_generate_eos_flushes_stop_buffer(tiny_model):
    """EOS arriving while stop-prefix text is still buffered must flush that
    text (mirrors the loop-end flush) then halt."""
    tok = _make_eos_tokenizer(eos_id=5)
    call = {"n": 0}

    def fake_sample(logits, **kw):  # noqa: ARG001
        call["n"] += 1
        return 1 if call["n"] <= 2 else 5  # 'b','b' then EOS

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        chunks = list(
            stream_generate(
                model=tiny_model,
                tokenizer=tok([1]),
                prompt="p",
                max_new_tokens=4,
                temperature=0.0,
                stop="ZZ",  # never matches; buffer holds "bb" at EOS
            )
        )

    assert "".join(chunks) == "bb"


def test_batch_generate_halts_on_eos_and_excludes_it(tiny_model):
    """``batch_generate`` stops each sequence at its EOS and omits the EOS
    token from the decoded output."""
    tok = _make_eos_tokenizer(eos_id=5)
    call = {"n": 0}

    def fake_sample(logits, **kw):  # noqa: ARG001
        call["n"] += 1
        return 1 if call["n"] <= 2 else 5  # 'b','b' then EOS

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        result = batch_generate(
            model=tiny_model,
            tokenizer=tok([1]),
            prompts=["p"],
            max_new_tokens=4,
            temperature=0.0,
        )

    assert result == ["bbb"]  # prompt 'b' + 'bb'; EOS 'f' + later junk excluded


def test_batch_generate_halts_loop_when_all_rows_eos(tiny_model):
    """the decode loop halts the moment every row has emitted
    EOS. Previously each row decoded through all ``max_new_tokens`` steps —
    up to ``max_new_tokens`` x the necessary forward work — and the post-EOS
    junk was only cut AFTER the loop."""
    tok = _make_eos_tokenizer(eos_id=5)
    fwd = {"n": 0}
    real_fwd = tiny_model.forward

    def _counting_forward(*args, **kwargs):
        fwd["n"] += 1
        return real_fwd(*args, **kwargs)

    with (
        patch("llm.generation.eager.sample_next_token", side_effect=lambda logits, **kw: 5),
        patch.object(tiny_model, "forward", side_effect=_counting_forward),
    ):
        results = batch_generate(
            model=tiny_model,
            tokenizer=tok([1]),
            prompts=["p", "q"],
            max_new_tokens=8,
            temperature=0.0,
        )

    # Only the PREFILL forward ran: both rows emitted EOS on the very first
    # sample, so the loop broke before any decode forward (the old code ran
    # 1 + 8 forwards for the same input).
    assert fwd["n"] == 1, f"decode loop should halt immediately, ran {fwd['n']} forwards"
    # Each output is just the prompt text ('b' = id 1): the single EOS token
    # is excluded from output, and nothing was generated after it.
    assert results == ["b", "b"]


def test_generate_with_use_cache_false(tiny_model):
    """``generate`` works with ``use_cache=False``."""
    tok = _make_stop_tokenizer(["a", "b"])
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        result = generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="x",
            max_new_tokens=2,
            temperature=0.0,
            use_cache=False,
        )
    assert result == "xab"


def test_generate_with_repetition_penalty(tiny_model):
    """``generate`` forwards ``repetition_penalty`` to ``stream_generate``."""
    tok = _make_stop_tokenizer(["a", "b"])
    with (
        patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy,
        patch(
            "llm.generation.eager.sample_next_token",
            side_effect=lambda logits, **kw: 1,
        ),
    ):
        result = generate(
            model=tiny_model,
            tokenizer=tok(),
            prompt="p",
            max_new_tokens=2,
            temperature=0.0,
            repetition_penalty=2.0,
        )
    assert result == "pab"
    assert any(c.kwargs.get("repetition_penalty") == 2.0 for c in spy.call_args_list)


# ---------------------------------------------------------------------------
# batch_generate — empty prompts and truncation branch
# ---------------------------------------------------------------------------


def test_batch_generate_empty_prompts_returns_empty():
    """``batch_generate([])`` short-circuits to ``[]`` (line 258)."""

    class _StubTok:
        pad_token_id = 0

        def encode(self, text):
            return [1]

        def decode(self, ids):
            return "x"

    result = batch_generate(
        model=MagicMock(),
        tokenizer=_StubTok(),
        prompts=[],
        max_new_tokens=5,
    )
    assert result == []


def test_batch_generate_rejects_max_new_tokens_at_context(tiny_model):
    """``batch_generate`` mirrors the up-front guard: when
    ``max_new_tokens >= max_seq_len`` there is no room for even a single
    prompt token plus the generated budget.

    Previously this config "worked" only because ``truncate_len <= 0`` skipped
    the truncation block — on a real model the decode loop then over-ran the
    context and crashed with ``Sequence endpoint 17 exceeds maximum sequence
    length 16`` (the old test could only reach that branch via a mock). The
    guard now fails fast with a clear ValueError, matching ``stream_generate``
    and the serving tier.
    """
    tok = _make_stop_tokenizer(["a", "b", "c", "d", "e"])
    with pytest.raises(ValueError, match="max_new_tokens"):
        batch_generate(
            model=tiny_model,
            tokenizer=tok(),
            prompts=["p"],
            max_new_tokens=16,
            temperature=0.0,
        )


# ---------------------------------------------------------------------------
# batch_generate — penalty / logit-bias branches (lines 308-315)
# ---------------------------------------------------------------------------


def test_batch_generate_repetition_penalty_branch(tiny_model):
    """``repetition_penalty != 1.0`` reaches the fused penalty pipeline."""
    tok = _CharTokenizer([1])
    with (
        patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy,
        patch(
            "llm.generation.eager.sample_next_token",
            side_effect=lambda logits, **kw: 1,
        ),
    ):
        batch_generate(
            model=tiny_model,
            tokenizer=tok,
            prompts=["p"],
            max_new_tokens=3,
            temperature=0.0,
            repetition_penalty=2.0,
        )
    assert any(c.kwargs.get("repetition_penalty") == 2.0 for c in spy.call_args_list)


def test_batch_generate_frequency_penalty_branch(tiny_model):
    """``frequency_penalty != 0.0`` reaches the fused penalty pipeline."""
    tok = _CharTokenizer([1])
    with (
        patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy,
        patch(
            "llm.generation.eager.sample_next_token",
            side_effect=lambda logits, **kw: 1,
        ),
    ):
        batch_generate(
            model=tiny_model,
            tokenizer=tok,
            prompts=["p"],
            max_new_tokens=3,
            temperature=0.0,
            frequency_penalty=0.5,
        )
    assert any(c.kwargs.get("frequency_penalty") == 0.5 for c in spy.call_args_list)


def test_batch_generate_presence_penalty_branch(tiny_model):
    """``presence_penalty != 0.0`` reaches the fused penalty pipeline."""
    tok = _CharTokenizer([1])
    with (
        patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy,
        patch(
            "llm.generation.eager.sample_next_token",
            side_effect=lambda logits, **kw: 1,
        ),
    ):
        batch_generate(
            model=tiny_model,
            tokenizer=tok,
            prompts=["p"],
            max_new_tokens=3,
            temperature=0.0,
            presence_penalty=0.5,
        )
    assert any(c.kwargs.get("presence_penalty") == 0.5 for c in spy.call_args_list)


def test_batch_generate_logit_bias_branch(tiny_model):
    """``logit_bias`` truthy reaches the fused penalty pipeline."""
    tok = _CharTokenizer([1])
    with (
        patch("llm.generation.eager.apply_penalties", wraps=lambda logits, _t, **kw: logits) as spy,
        patch(
            "llm.generation.eager.sample_next_token",
            side_effect=lambda logits, **kw: 1,
        ),
    ):
        batch_generate(
            model=tiny_model,
            tokenizer=tok,
            prompts=["p"],
            max_new_tokens=3,
            temperature=0.0,
            logit_bias={1: -10.0},
        )
    assert any(c.kwargs.get("logit_bias") == {1: -10.0} for c in spy.call_args_list)


# ---------------------------------------------------------------------------
# batch_generate — stop sequences
# ---------------------------------------------------------------------------


def test_batch_generate_with_stop_excludes_stop_string(tiny_model):
    """``batch_generate`` truncates output at the stop suffix (OpenAI
    semantics).

    Uses a deterministic model (``temperature=0``) with a tokenizer whose
    ``decode`` maps token ids to chars. We patch ``sample_next_token`` to
    control output.
    """

    class _StopTok:
        pad_token_id: int = 0

        def encode(self, text: str) -> list[int]:
            return [1]

        def decode(self, ids: list[int]) -> str:
            char_map = {1: "Q", 4: "D", 5: "E"}
            return "".join(char_map.get(i, "Z") for i in ids)

    call_count = [0]

    def fake_sample(logits, **kwargs):  # noqa: ARG001
        call_count[0] += 1
        if call_count[0] == 1:
            return 4  # 'D'
        return 5  # 'E'

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        result = batch_generate(
            model=tiny_model,
            tokenizer=_StopTok(),
            prompts=["q"],
            max_new_tokens=5,
            temperature=0.0,
            stop="DE",
        )

    # Stop "DE" matches as suffix of generated_part "DE" → truncated to "".
    assert result == ["Q"]


def test_batch_generate_stop_never_matches_runs_full(tiny_model):
    """When stop is never emitted, ``batch_generate`` runs all
    ``max_new_tokens``."""

    class _SimpleTok:
        pad_token_id: int = 0

        def encode(self, text: str) -> list[int]:
            return [1]

        def decode(self, ids: list[int]) -> str:
            char_map = {1: "A", 4: "B"}
            return "".join(char_map.get(i, "Z") for i in ids)

    def fake_sample(logits, **kwargs):  # noqa: ARG001
        return 4  # Always 'B'

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        result = batch_generate(
            model=tiny_model,
            tokenizer=_SimpleTok(),
            prompts=["a"],
            max_new_tokens=3,
            temperature=0.0,
            stop="ZZZ",
        )

    assert result == ["ABBB"]


def test_batch_generate_stop_list_multiple(tiny_model):
    """``batch_generate`` with a list of stops — the first suffix match
    wins."""

    class _MultiStopTok:
        pad_token_id: int = 0

        def encode(self, text: str) -> list[int]:
            return [1]

        def decode(self, ids: list[int]) -> str:
            char_map = {1: "P", 4: "X", 5: "Y"}
            return "".join(char_map.get(i, "Z") for i in ids)

    call_count = [0]

    def fake_sample(logits, **kwargs):  # noqa: ARG001
        call_count[0] += 1
        if call_count[0] == 1:
            return 4  # 'X'
        return 5  # 'Y'

    with patch("llm.generation.eager.sample_next_token", side_effect=fake_sample):
        result = batch_generate(
            model=tiny_model,
            tokenizer=_MultiStopTok(),
            prompts=["q"],
            max_new_tokens=5,
            temperature=0.0,
            stop=["X", "XY"],
        )

    # First generated token 'X' matches stop "X" → generated_part = "X"
    # → truncated to "".  Result: "P" + "" = "P".
    assert result == ["P"]


def test_batch_generate_no_stop_returns_full(tiny_model):
    """``batch_generate`` without stop sequences returns prompt + generated
    tokens for every prompt."""
    tok = _CharTokenizer([1])
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 1,
    ):
        result = batch_generate(
            model=tiny_model,
            tokenizer=tok,
            prompts=["a", "b"],
            max_new_tokens=3,
            temperature=0.0,
        )

    assert len(result) == 2
    # Each prompt encodes to [1] → 'b' (chr(ord('a')+1)); 3 generated
    # tokens of id 1 → 'bbb'.
    assert result == ["bbbb", "bbbb"]


# ---------------------------------------------------------------------------
# batch_generate — left-pad attention mask
# ---------------------------------------------------------------------------


class _MaskRecordingModel(DecoderModel):
    """DecoderModel wrapper that records the ``attn_mask`` of every forward.

    Lets tests assert the left-pad attention mask geometrically without
    depending on (random) logit values.  The mask follows the codebase
    SDPA convention: ``True`` marks the column as MASKED OUT.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_masks: list[torch.Tensor | None] = []

    def forward(self, *args, **kwargs):
        self.seen_masks.append(kwargs.get("attn_mask"))
        return super().forward(*args, **kwargs)


@pytest.fixture
def mask_recording_model(device):
    """Tiny model that records the attention mask of every forward call."""
    model = _MaskRecordingModel(
        vocab_size=20,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=64,
        device=device,
    )
    model.eval()
    return model


class _PadAwareTokenizer:
    """Tokenizer that returns a per-prompt fixed token list.

    ``encode("short")`` yields 2 tokens, ``encode("a much longer prompt")``
    yields 5 tokens — forcing unequal lengths so ``batch_generate`` must
    left-pad the short row.
    """

    pad_token_id: int = 0

    def encode(self, text: str) -> list[int]:
        return [1] * (2 if text == "short" else 5)

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i % 26) for i in ids)


def test_batch_generate_left_pad_attention_mask(mask_recording_model):
    """BUG: ``batch_generate`` left-pads unequal-length prompts
    but passed NO attention mask, so the left-pad token embeddings (real
    embeddings under a causal mask) leaked into attention during the prefill
    AND stayed in the KV cache for every decode step — silently diverging
    from the single-prompt path.

    The fix must pass an ``attn_mask`` (True = mask out) that:
    1. In the prefill forward, masks the leading pad columns of every
       padded row (columns ``[0, pad_len)``); the longest row (no padding)
       has no masked columns.
    2. In every decode forward, keeps masking the same left-pad columns
       (the pad K/V is still in the cache), while never masking the
       real prompt/generated columns.
    """
    with patch(
        "llm.generation.eager.sample_next_token",
        side_effect=lambda logits, **kw: 2,  # deterministic, != pad id
    ):
        batch_generate(
            model=mask_recording_model,
            tokenizer=_PadAwareTokenizer(),
            prompts=["short", "a much longer prompt"],  # 2 vs 5 tokens
            max_new_tokens=3,
            temperature=0.0,
        )

    # seen_masks[0] is the prefill; the rest are the 3 decode forwards.
    assert len(mask_recording_model.seen_masks) == 4, "prefill + max_new_tokens decode forwards"
    assert mask_recording_model.seen_masks[0] is not None, "prefill must receive an attention mask"

    prefill_mask = mask_recording_model.seen_masks[0]
    # [B, 1, 1, S] broadcastable to [B, N, Sq, Sk].
    assert prefill_mask.shape[0] == 2
    assert prefill_mask.ndim == 4

    # Row 0 = "short" (2 tokens) left-padded with 3 pads in a 5-col row.
    mask_row0 = prefill_mask[0, 0, 0].tolist()
    assert mask_row0 == [True, True, True, False, False], (
        f"row 0 must mask exactly the 3 left-pad columns; got {mask_row0}"
    )
    # Row 1 = longest prompt (5 tokens) — no padding, nothing masked.
    assert prefill_mask[1, 0, 0].tolist() == [False] * 5

    # Every decode forward keeps masking the pad columns (they are live in
    # the KV cache); the real prompt + generated columns stay unmasked.
    for step, mask in enumerate(mask_recording_model.seen_masks[1:]):
        assert mask is not None, "decode forward must keep the left-pad mask"
        k_len = mask.shape[-1]
        assert k_len == 5 + step + 1, "key length grows by one per decode step"
        assert mask[0, 0, 0, :3].tolist() == [True, True, True], "decode must still mask the left-pad columns"
        assert mask[0, 0, 0, 3:].tolist() == [False] * (k_len - 3)
        # Longest row has no padding in any forward.
        assert mask[1, 0, 0].tolist() == [False] * k_len


def test_reject_negative_max_new_tokens_batch_generate(tiny_model):
    """``batch_generate`` must reject a negative ``max_new_tokens`` up front
    instead of dying with an opaque ``zeros()`` RuntimeError
        deep in the decode loop."""
    from llm.generation.eager import _reject_impossible_context

    with pytest.raises(ValueError, match=">= 0"):
        batch_generate(tiny_model, _CharTokenizer(), ["hello"], max_new_tokens=-1)
    with pytest.raises(ValueError, match=">= 0"):
        _reject_impossible_context(max_seq_len=None, max_new_tokens=-5)


def test_reject_negative_max_new_tokens_generate(tiny_model):
    """``generate`` must reject a negative ``max_new_tokens`` —
    it previously returned the bare prompt without generating anything."""
    with pytest.raises(ValueError, match=">= 0"):
        generate(tiny_model, _CharTokenizer(), "hello", max_new_tokens=-1)


def test_batch_generate_use_cache_false(tiny_model):
    """``batch_generate`` must honor ``use_cache=False`` — the
    knob was hardcoded to ``use_cache=True`` on the batched path while
    ``stream_generate`` honored it, so an identical ``GenerationConfig``
    behaved differently by backend. The no-cache path rebuilds the full
    context each decode step."""
    tok = _make_stop_tokenizer(["a", "b"])
    out_cache = batch_generate(tiny_model, tok(), ["p", "q"], max_new_tokens=2, temperature=0.0, use_cache=True)
    out_nocache = batch_generate(tiny_model, tok(), ["p", "q"], max_new_tokens=2, temperature=0.0, use_cache=False)
    assert out_nocache == out_cache, (
        f"use_cache=False must produce the same greedy output; {out_nocache} vs {out_cache}"
    )
    # The stop tokenizer decodes one char per call, so each row is a single
    # (shared) character — but the key parity assertion is cache == no-cache.
    assert all(len(s) == 1 for s in out_nocache)


# --- streaming a multi-byte character (byte-level vocabularies) -------------
#
# ``decode([token_id])`` per token is not what a byte-level BPE tokenizer means:
# a multi-byte character is split across tokens and each fragment decodes ALONE
# to U+FFFD. The eager loop accumulated text that way, so a Chinese reply
# streamed as replacement characters while a non-streamed one was correct.

# ``eos_token`` / ``pad_token`` below are vocabulary entries for a throwaway
# tokenizer, not credentials (S106).


def _write_byte_level_tokenizer(directory: pathlib.Path) -> pathlib.Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    # ASCII-only corpus: the vocabulary then has no whole ``中`` token, so it must
    # be produced as several byte fragments.
    backend.train_from_iterator(
        ["abc def 123"] * 50,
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
def byte_level_tokenizer(tmp_path):
    from llm.tokenization.tokenizer import HFTokenizer

    path = _write_byte_level_tokenizer(tmp_path / "byte_level")
    return HFTokenizer.from_pretrained(str(path))


def _stream_forced_ids(model, tokenizer, ids, **kwargs):
    """Run ``stream_generate`` but force it to emit ``ids``, one per step."""
    import llm.generation.eager as eager_module

    forced = iter(ids)
    original = eager_module.sample_next_token
    eager_module.sample_next_token = lambda *a, **k: next(forced)
    try:
        return list(
            eager_module.stream_generate(
                model=model,
                tokenizer=tokenizer,
                prompt="x",
                max_new_tokens=len(ids),
                temperature=0.0,
                **kwargs,
            )
        )
    finally:
        eager_module.sample_next_token = original


def test_streaming_a_split_multibyte_character_emits_the_real_text(byte_level_tokenizer):
    """The end-to-end behaviour a caller sees: text, not replacement characters.

    Measured before the fix: the same forced ids streamed as ``['\ufffd',
    '\ufffd', '\ufffd']``; now the fragments are held back and ``中`` arrives
    whole.
    """
    ids = byte_level_tokenizer.encode("中文")
    assert len(ids) > 2, f"the fixture stopped splitting the text: {ids}"

    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )
    chunks = _stream_forced_ids(model, byte_level_tokenizer, ids)

    streamed = "".join(chunks)
    assert streamed == "中文", f"streamed {streamed!r} instead of '中文'"
    assert "\ufffd" not in streamed, "a caller would render replacement characters"
    for chunk in chunks:
        assert not chunk.endswith("\ufffd"), f"a chunk ended mid-character: {chunk!r}"


def test_ascii_streaming_is_unchanged(byte_level_tokenizer):
    """A one-token-per-character stream must still arrive one token at a time.

    The fix must not delay ordinary text: ``多``-free ASCII decodes per token, so
    each step emits immediately exactly as before.
    """
    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )
    ids = byte_level_tokenizer.encode("abc")
    chunks = _stream_forced_ids(model, byte_level_tokenizer, ids)
    assert "".join(chunks) == "abc"
    assert all(chunk for chunk in chunks), f"an ASCII token was held back: {chunks}"


@pytest.mark.parametrize("cut", [1, 2, 4, 5])
def test_a_stream_cut_mid_character_still_emits_the_held_bytes(byte_level_tokenizer, cut):
    """A budget cut inside a character must not silently drop the tail.

    ``IncrementalDecoder`` holds a fragment until the rest of the character
    arrives. When the token budget runs out first, nothing ever arrives — so the
    held bytes have to be flushed at the exit or the reply loses its last
    character. Measured before the fix: cutting after the first fragment of
    ``中`` produced ``''``, and the character was simply gone.
    """
    ids = byte_level_tokenizer.encode("中文")
    assert len(ids) >= 6, f"the fixture stopped splitting the text: {ids}"

    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )
    streamed = "".join(_stream_forced_ids(model, byte_level_tokenizer, ids[:cut]))

    # The output must be a prefix of the true text once any incomplete bytes are
    # accounted for: a cut mid-character yields U+FFFD for that character, which
    # is the honest report of a truncated byte sequence. What must NOT happen is
    # the text being dropped entirely.
    complete = "中文"
    assert streamed, f"a cut at {cut} emitted nothing; the held bytes were dropped"
    assert complete.startswith(streamed.replace("\ufffd", "")) or streamed.startswith(complete.replace("文", "")), (
        f"a cut at {cut} produced {streamed!r}, which is not a prefix of {complete!r}"
    )


def test_the_end_of_the_budget_flushes_what_the_decoder_held(byte_level_tokenizer):
    """The exact regression: a budget that ends one fragment short of a character.

    The stream ends with ``中`` complete and ``文`` half-received, so the held
    fragment must come out — the reply would otherwise claim to have produced
    less than the model did.
    """
    ids = byte_level_tokenizer.encode("中文")
    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )
    # Stop right after ``中`` and one byte of ``文``.
    streamed = "".join(_stream_forced_ids(model, byte_level_tokenizer, ids[:4]))
    assert streamed.startswith("中"), f"the complete character was lost: {streamed!r}"
    assert len(streamed) > 1, f"the held fragment of the next character was dropped: {streamed!r}"


def test_eos_in_the_middle_of_a_character_flushes_the_held_bytes(byte_level_tokenizer):
    """EOS is an exit path too, and it can land between a character's bytes.

    The held fragment is text the model produced before it emitted EOS, so it
    belongs in the output. This path had its own ``return`` and the flush was
    only added to the post-loop one, which is exactly the shape of bug that
    makes per-exit-point flushing unreliable: adding the same call to each of
    the two returns, rather than a single helper, is what the fix does now.
    """
    ids = byte_level_tokenizer.encode("中文")
    eos = byte_level_tokenizer.eos_token_id
    assert eos is not None

    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )
    # Two of ``中``'s three fragments, then EOS.
    streamed = "".join(_stream_forced_ids(model, byte_level_tokenizer, [*ids[:2], eos]))
    assert streamed, "EOS dropped the bytes the model had already produced"
    # Everything emitted so far must be the incomplete character, never the EOS
    # token's own text.
    assert streamed == "\ufffd" or streamed.startswith("中"), f"unexpected output: {streamed!r}"


def _batch_forced_ids(model, tokenizer, ids, **kwargs):
    """Run ``batch_generate`` but force it to emit ``ids``, one per step."""
    import llm.generation.eager as eager_module

    forced = iter(ids)
    original = eager_module.sample_next_token
    eager_module.sample_next_token = lambda *a, **k: next(forced)
    try:
        return eager_module.batch_generate(
            model,
            tokenizer,
            ["x"],
            max_new_tokens=len(ids),
            temperature=0.0,
            **kwargs,
        )
    finally:
        eager_module.sample_next_token = original


def test_batch_generate_assembles_split_multibyte_text_with_a_stop(byte_level_tokenizer):
    """A stop configured but not hit must not corrupt split multi-byte text.

    The stop-finalisation loop decoded one token at a time, so ``中`` became
    ``\ufffd\ufffd\ufffd`` whenever any stop string was supplied. Compare the
    stop and no-stop paths directly: both must decode the ids the same way.
    """
    ids = byte_level_tokenizer.encode("中文")
    assert len(ids) > 2, f"the fixture stopped splitting the text: {ids}"
    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )

    with_stop = _batch_forced_ids(model, byte_level_tokenizer, ids, stop="ZZZ", use_cache=False)
    without_stop = _batch_forced_ids(model, byte_level_tokenizer, ids, use_cache=False)

    assert with_stop == without_stop == ["x中文"]


def test_batch_generate_matches_a_multibyte_stop(byte_level_tokenizer):
    """A stop string split across tokens must still match in ``batch_generate``."""
    ids = byte_level_tokenizer.encode("中文")
    assert len(ids) > 2, f"the fixture stopped splitting the text: {ids}"
    model = DecoderModel(
        vocab_size=byte_level_tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        device="cpu",
    )

    result = _batch_forced_ids(model, byte_level_tokenizer, ids, stop="中", use_cache=False)

    assert result == ["x"]
