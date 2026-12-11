"""Property tests for the chat prompt renderer and the printable-corpus tokenizer.

Bugs:

* commit ``dee5e939`` — ``messages_to_prompt`` used ``generation_prefix or
  DEFAULT``, so an explicitly empty prefix (a legitimate request: render no
  assistant cue at all) was silently replaced with ``"Assistant: "``. Measured:
  ``ServingConfig(chat_generation_prefix="")`` stored ``""`` and the rendered
  prompt still ended with the default cue.
* commit ``d9f3faef`` — the serving fallback tokenizer was built from
  ``string.printable`` alone, so ``eos_token_id`` was ``None`` and every
  generation backend treats a ``None`` EOS as "never stop": the dummy-model
  fallback ran every request to ``max_new_tokens``. ``from_printable_corpus``
  now uses the corpus with the declared PAD/EOS/BOS markers.
"""

from __future__ import annotations

import types

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.runtime.tokenizer_factory import DEFAULT_SIMPLE_CORPUS, TokenizerFactory
from llm.serving.chat_template import (
    DEFAULT_CHAT_GENERATION_PREFIX,
    DEFAULT_CHAT_MESSAGE_TEMPLATE,
    messages_to_prompt,
)

_ROLES = st.sampled_from(["user", "assistant", "system"])


@st.composite
def _messages(draw: st.DrawFn) -> list[types.SimpleNamespace]:
    count = draw(st.integers(min_value=1, max_value=4))
    return [types.SimpleNamespace(role=draw(_ROLES), content=draw(st.text(max_size=8))) for _ in range(count)]


@settings(max_examples=40, deadline=None)
@given(messages=_messages(), custom=st.text(alphabet="ABCxyz: ", min_size=1, max_size=8))
def test_an_explicit_empty_chat_prefix_is_honoured(messages: list[types.SimpleNamespace], custom: str) -> None:
    """``""`` means "render no assistant cue"; only ``None`` selects the default."""
    default_prompt = messages_to_prompt(messages)
    assert default_prompt.endswith(DEFAULT_CHAT_GENERATION_PREFIX)

    rendered = "\n".join(
        DEFAULT_CHAT_MESSAGE_TEMPLATE.format(role=message.role, content=message.content) for message in messages
    )
    empty_prompt = messages_to_prompt(messages, generation_prefix="")
    assert empty_prompt == rendered + "\n", "an explicit empty prefix must not fall back to the default cue"
    assert not empty_prompt.endswith(DEFAULT_CHAT_GENERATION_PREFIX)

    custom_prompt = messages_to_prompt(messages, generation_prefix=custom)
    assert custom_prompt.endswith(custom)


@settings(max_examples=40, deadline=None)
@given(st.text(alphabet="abcXYZ019!? ", min_size=1, max_size=8))
def test_the_printable_corpus_tokenizer_can_stop_generation(text: str) -> None:
    """A tokenizer with no EOS makes every generation backend run to the budget."""
    for _ in range(2):
        tokenizer = TokenizerFactory.from_printable_corpus()
        specials = {
            "pad": tokenizer.pad_token_id,
            "eos": tokenizer.eos_token_id,
            "bos": getattr(tokenizer, "bos_token_id", None),
        }
        assert all(value is not None for value in specials.values()), specials
        assert len(set(specials.values())) == 3, f"specials must be distinct ids, got {specials}"
        assert tokenizer.vocab_size == len(set("".join(DEFAULT_SIMPLE_CORPUS))) + 3
        for character in set(text):
            assert tokenizer.decode(tokenizer.encode(character)) == character
