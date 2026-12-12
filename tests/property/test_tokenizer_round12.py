"""Property tests for the BPE normalizer option and the explicit pad-id fallback.

Bugs:

* ``4ea80800`` — ``BPETokenizer.train`` (and the constructor default) hard-coded
  ``normalizers.Lowercase()`` with no option: ``decode(encode(x)) != x`` for any
  text where case carries meaning (code, proper nouns, format-sensitive JSON).
* ``7136fb6a`` — ``pad_token_id`` used an ``or`` chain
  (``token_to_id("[PAD]") or token_to_id(unk) or 0``). ``[PAD]`` is legitimately
  vocab id ``0`` in some tokenizers, and ``0 or ...`` fell through to the UNK
  token: padding then used the real content token ``<unk>`` instead of ``[PAD]``
  (silent data corruption).
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from tokenizers import Tokenizer, models

from llm.tokenization.bpe_tokenizer import DEFAULT_UNK_TOKEN, BPETokenizer, _build_normalizer


@settings(max_examples=10, deadline=None)
@given(lowercase=st.booleans(), text=st.text(alphabet="HelloWorld", min_size=1, max_size=8))
def test_the_normalizer_lowercases_only_when_asked(lowercase: bool, text: str) -> None:
    normalizer = _build_normalizer(lowercase)
    assert normalizer.normalize_str(text) == (text.lower() if lowercase else text)


@settings(max_examples=5, deadline=None)
@given(st.just(True))
def test_pad_id_keeps_a_literal_zero_pad_token(flag: bool) -> None:
    """An id-0 [PAD] must win over the UNK fallback (``0 or unk`` would pick UNK)."""
    assert flag
    tokenizer = Tokenizer(models.BPE(unk_token=DEFAULT_UNK_TOKEN))
    tokenizer.add_special_tokens(["[PAD]", DEFAULT_UNK_TOKEN])
    wrapper = BPETokenizer(tokenizer)
    assert tokenizer.token_to_id("[PAD]") == 0
    assert tokenizer.token_to_id(DEFAULT_UNK_TOKEN) == 1
    assert wrapper.pad_token_id == 0, "a literal id-0 [PAD] must not fall through to UNK"
    assert wrapper.unk_token_id == 1


@settings(max_examples=5, deadline=None)
@given(st.just(True))
def test_pad_id_falls_back_to_the_unk_id_and_exposes_the_aliasing(flag: bool) -> None:
    assert flag
    tokenizer = Tokenizer(models.BPE(unk_token=DEFAULT_UNK_TOKEN))
    tokenizer.add_special_tokens([DEFAULT_UNK_TOKEN])
    wrapper = BPETokenizer(tokenizer)
    assert wrapper.unk_token_id == tokenizer.token_to_id(DEFAULT_UNK_TOKEN) == 0
    assert wrapper.pad_token_id == wrapper.unk_token_id, "the pad->unk aliasing must be observable"
    assert wrapper.pad_token_id is not None


def test_a_tokenizer_without_unk_or_pad_reports_the_documented_zero() -> None:
    wrapper = BPETokenizer()
    assert wrapper.unk_token_id is None
    assert wrapper.pad_token_id == 0
