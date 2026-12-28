"""Property tests for tokenizer construction and the GGUF writer's alignment.

Bugs:

* commit ``a6ceddcd`` — ``TokenizerFactory.from_data_config(default_corpus=[])``
  used an ``or`` fallback, so an explicitly-passed EMPTY corpus was silently
  replaced with the printable default. The caller got a vocabulary unrelated to
  the corpus it asked for.
* commit ``189b94cf`` — ``GGUFWriter`` accepted ``alignment < 32``, but the GGUF
  spec (and this repo's reader) fixes tensor-data alignment at 32, so such a
  file had every tensor rejected as preceding the data section.
"""

from __future__ import annotations

import types

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.export.gguf.spec import GGUF_DEFAULT_ALIGNMENT
from llm.export.gguf.writer import GGUFWriter
from llm.runtime.tokenizer_factory import TokenizerFactory

_SIMPLE_CONFIG = types.SimpleNamespace(tokenizer_type="simple", tokenizer_path=None)


@settings(max_examples=60, deadline=None)
@given(corpus=st.lists(st.text(alphabet="abcXYZ 012", max_size=6), max_size=3))
def test_an_explicit_corpus_is_never_replaced_by_the_default(corpus: list[str]) -> None:
    tokenizer = TokenizerFactory.from_data_config(_SIMPLE_CONFIG, default_corpus=corpus)
    # The character vocabulary is the corpus's unique characters plus the PAD
    # token; an ``or`` fallback would instead build the ~100-char printable set.
    # One id per unique character, plus the multi-character PAD token.
    expected = len(set("".join(corpus))) + 1
    assert tokenizer.vocab_size == expected


def test_an_empty_explicit_corpus_stays_empty() -> None:
    """``[]`` must mean "only the PAD token", distinct from ``None`` (the default)."""
    empty = TokenizerFactory.from_data_config(_SIMPLE_CONFIG, default_corpus=[])
    default = TokenizerFactory.from_data_config(_SIMPLE_CONFIG, default_corpus=None)
    assert empty.vocab_size == 1
    assert default.vocab_size > empty.vocab_size, (
        "the printable default corpus must not collapse to the empty-corpus vocabulary"
    )


@settings(max_examples=80, deadline=None)
@given(alignment=st.integers(min_value=-8, max_value=128))
def test_writer_alignment_must_match_the_spec(alignment: int) -> None:
    """Alignment must be >= 32 and a power of two (GGUF ``general.alignment``)."""
    valid = alignment >= GGUF_DEFAULT_ALIGNMENT and (alignment & (alignment - 1)) == 0
    if not valid:
        with pytest.raises(ValueError, match="alignment"):
            GGUFWriter("model.gguf", alignment=alignment)
    else:
        writer = GGUFWriter("model.gguf", alignment=alignment)
        assert writer.alignment == alignment
