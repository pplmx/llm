"""Property tests for EOS handling and stop-sequence normalization.

Bugs (commit ``09cbb966``, ISS-379/TASK-338; commit ``040c04be``):

* ``_mask_pad_logits`` masked the PAD logit unconditionally. Many HF tokenizers
  ship ``pad_token == eos_token`` (GPT-2, Qwen2.5), so the shared id was pinned to
  ``-inf`` at every decode step and EOS could never be sampled — generation ran
  to ``max_new_tokens`` with post-EOS junk. ``normalize_eos_ids`` covered the
  companion int-vs-list bug: an ``eos_token_id`` exposed as a list never matched
  an int comparison, so every backend also ran past EOS.
* ``_normalize_stop`` passed empty strings through. ``"".endswith("")`` is always
  True, so a request carrying ``stop: [""]`` halted immediately.
"""

from __future__ import annotations

import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st

from llm.generation.eager import _mask_pad_logits, _normalize_stop
from llm.generation.sampling import normalize_eos_ids


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    vocab=st.integers(min_value=4, max_value=32),
    pad=st.integers(min_value=0, max_value=40),
    eos=st.one_of(
        st.none(),
        st.integers(min_value=0, max_value=40),
        st.lists(st.integers(min_value=0, max_value=40), min_size=1, max_size=3),
    ),
)
@example(vocab=8, pad=3, eos=3)
@example(vocab=8, pad=3, eos=[3, 5])
@example(vocab=8, pad=1, eos=[2, 3])
def test_pad_and_eos_sharing_an_id_keeps_eos_emittable(vocab: int, pad: int, eos: int | list[int] | None) -> None:
    """Masking must never make the token that can stop generation impossible."""
    logits = torch.zeros(vocab)
    _mask_pad_logits(logits, pad, eos)
    eos_ids = normalize_eos_ids(eos)

    if pad >= vocab:
        assert torch.equal(logits, torch.zeros(vocab)), "an out-of-range PAD id must not be masked"
        return
    if pad in eos_ids:
        assert torch.isfinite(logits[pad]), f"EOS id {pad} was masked while pad == eos: generation cannot stop"
        return
    assert logits[pad] == float("-inf")
    others = logits.clone()
    others[pad] = 0.0
    assert torch.equal(others, torch.zeros(vocab)), f"masking PAD {pad} changed another token's logit"


@settings(max_examples=60, deadline=None)
@given(
    value=st.one_of(
        st.none(),
        st.integers(min_value=-5, max_value=200_000),
        st.lists(st.integers(min_value=-5, max_value=200_000), min_size=0, max_size=4),
        st.lists(st.integers(min_value=-5, max_value=200_000), min_size=0, max_size=4).map(tuple),
    )
)
def test_eos_ids_normalize_to_a_tuple_whatever_the_tokenizer_exposes(
    value: int | list[int] | tuple[int, ...] | None,
) -> None:
    """The int-vs-list mismatch must be impossible after normalization."""
    normalized = normalize_eos_ids(value)
    assert isinstance(normalized, tuple)
    if value is None:
        assert normalized == ()
    elif isinstance(value, int):
        assert normalized == (value,)
    else:
        assert normalized == tuple(int(item) for item in value)


@settings(max_examples=80, deadline=None, derandomize=True)
@given(
    stop=st.one_of(
        st.none(),
        st.text(max_size=4),
        st.lists(st.text(max_size=3), min_size=0, max_size=5),
    )
)
def test_stop_sequences_never_keep_an_empty_string(stop: str | list[str] | None) -> None:
    """``""`` as a stop string would halt before any token is emitted."""
    normalized = _normalize_stop(stop)
    if stop is None:
        assert normalized is None
        return
    if isinstance(stop, str):
        assert normalized == ([stop] if stop else None)
        return
    expected = [item for item in stop if item]
    assert normalized == (expected or None)
    if normalized is not None:
        assert all(normalized), "an empty stop string survived normalization"
