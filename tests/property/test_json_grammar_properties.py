"""Property tests for the constrained-decoding JSON automaton.

Bugs (guards ``mask-replays-each-token`` and ``clone-copies-every-field``,
commits ``937afd63`` and ``f302c4ad``): the logit mask tested
``all(char in allowed for char in text)``, where ``allowed`` describes only the
ONE legal next character, so on a realistic vocabulary **685 of 7033 admitted
tokens (9.7%) were rejected by the automaton's own ``feed``** — and one false
admission moves the grammar to ``failed``, after which the processor gives up
and stops constraining the run. It also forbade tokens the grammar accepts
(``,"b"`` is a legal continuation whose middle characters are not in the
current set). Separately, ``JSONGrammar.clone`` rebuilt the state from a
hand-written field list and silently dropped ``string_is_key`` and a
non-default ``forbid_leading_whitespace``.

The properties are the interfaces' contracts: the mask must admit exactly the
tokens the automaton accepts, and a clone must be a complete, independent copy.
"""

from __future__ import annotations

import dataclasses

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.serving.json_grammar import (
    ANY_CHARACTER,
    JSON_CHARS,
    STRING_FORBIDDEN,
    JSONGrammar,
    build_logit_mask,
)

# Prefixes the automaton accepts. Multi-character tokens make the old
# character-membership mask wrong in both directions: ``},`` is admitted but
# cannot be fed, while ``,"b"`` can be fed but was forbidden.
_PREFIXES = (
    "",
    "{",
    '{"a"',
    '{"a":',
    '{"a":1',
    '{"a":1,',
    "[",
    "[1",
    "[1,",
    '"ab',
    "tr",
    "12",
    "12.",
    "-",
    '{"a": [',
    '{"a": "b',
    '[{"k": 1',
)

_BASE_TOKENS = (
    "}",
    "} ",
    "},",
    "}, ",
    ',"b"',
    ',"b":',
    ":",
    "1",
    "12",
    "12.",
    "e",
    "e5",
    "true",
    "tru",
    "]",
    "] ",
    "[]",
    " ",
    "\t",
    ",",
    '{"a"',
    "0",
    '"x"',
    "null",
    "nul",
    "false",
    "-",
    "-1",
    "\\n",
)


def _reachable(prefix: str) -> JSONGrammar:
    """A grammar advanced over the longest accepted prefix of ``prefix``."""
    grammar = JSONGrammar()
    for char in prefix:
        allowed = grammar.allowed_characters()
        if allowed is not ANY_CHARACTER and (not allowed or char not in allowed):
            break
        if not grammar.step(char):
            break
    return grammar


@st.composite
def _prefix(draw: st.DrawFn) -> str:
    if draw(st.booleans()):
        return draw(st.sampled_from(_PREFIXES))
    return draw(st.text(alphabet=JSON_CHARS, max_size=10))


@st.composite
def _vocabulary(draw: st.DrawFn) -> dict[int, str]:
    extra = draw(st.lists(st.text(alphabet=JSON_CHARS, min_size=1, max_size=4), min_size=0, max_size=5))
    tokens = (*_BASE_TOKENS, *extra)
    return dict(enumerate(tokens))


def _token_is_accepted(grammar: JSONGrammar, text: str) -> bool:
    probe = grammar.clone()
    return probe.feed(text)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(prefix=_prefix(), vocabulary=_vocabulary())
def test_the_mask_admits_exactly_the_tokens_the_grammar_accepts(prefix: str, vocabulary: dict[int, str]) -> None:
    """Soundness and completeness of the mask, checked against the automaton."""
    grammar = _reachable(prefix)
    mask = build_logit_mask(grammar, vocabulary)
    accepted = {token_id for token_id, text in vocabulary.items() if _token_is_accepted(grammar, text)}
    if not accepted:
        assert mask is None, f"mask should be None when no token is legal, got {mask}"
        return
    assert mask is not None, f"the grammar accepts {len(accepted)} tokens but the mask is None"
    false_accepts = {
        token_id: vocabulary[token_id]
        for token_id in mask - accepted
        if not _token_is_accepted(grammar, vocabulary[token_id])
    }
    assert not false_accepts, f"prefix {prefix!r} admitted tokens the grammar rejects: {false_accepts}"
    false_rejects = accepted - mask
    assert not false_rejects, (
        f"prefix {prefix!r} forbade tokens the grammar accepts: {[vocabulary[i] for i in false_rejects]}"
    )


@settings(max_examples=80, deadline=None, derandomize=True)
@given(st.text(alphabet=JSON_CHARS, max_size=10), st.text(alphabet=JSON_CHARS, max_size=4))
def test_a_clone_is_an_independent_complete_copy(prefix: str, suffix: str) -> None:
    grammar = _reachable(prefix)
    clone = grammar.clone()

    assert clone is not grammar
    for field in dataclasses.fields(JSONGrammar):
        assert getattr(clone, field.name) == getattr(grammar, field.name), (
            f"clone lost or changed field {field.name!r}: {getattr(clone, field.name)!r} != "
            f"{getattr(grammar, field.name)!r}"
        )
    assert clone.allowed_characters() == grammar.allowed_characters()

    before = [getattr(grammar, field.name) for field in dataclasses.fields(JSONGrammar)]
    clone.feed(suffix)
    after = [getattr(grammar, field.name) for field in dataclasses.fields(JSONGrammar)]
    assert before == after, "advancing the clone mutated the original"


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.booleans())
def test_clone_preserves_non_default_leading_whitespace(forbid: bool) -> None:
    """``forbid_leading_whitespace`` used to reset to ``True`` on every clone."""
    grammar = JSONGrammar(forbid_leading_whitespace=forbid)
    clone = grammar.clone()
    assert clone.forbid_leading_whitespace is forbid
    assert clone.allowed_characters() == grammar.allowed_characters()


def test_clone_keeps_the_string_key_flag() -> None:
    """A clone taken inside an object KEY dropped ``string_is_key``.

    The first closing quote then raised
    ``AttributeError: 'JSONGrammar' object has no attribute 'string_is_key'``.
    """
    grammar = JSONGrammar()
    assert grammar.feed('{"ab')
    assert grammar.string_is_key is True
    clone = grammar.clone()
    assert clone.string_is_key is True
    assert clone.feed('"') is True
    assert clone.feed(":") is True


def test_strings_forbid_raw_control_characters() -> None:
    """The string body is the only state whose allowed set is an "anything but"."""
    grammar = JSONGrammar()
    assert grammar.feed('"')
    for char in range(0x20):
        probe = grammar.clone()
        assert probe.step(chr(char)) is False, f"raw control character {char:#x} was accepted in a string"
    assert all(ord(char) < 0x20 for char in STRING_FORBIDDEN)
