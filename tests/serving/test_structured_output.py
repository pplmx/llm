"""Tests for the Responses API's structured output (``text.format``).

Scope is stated honestly in ``llm.serving.json_grammar``: the JSON *grammar* is
implemented and cross-validated against ``json.loads``, and the schema check runs
after generation. The grammar is NOT yet wired as a hard logit mask (that needs a
per-step hook in the generation loop), so a schema violation is REPORTED rather
than prevented. These tests pin both halves of that split so the boundary cannot
silently move.
"""

from __future__ import annotations

import json

import pytest

# --- the JSON grammar, cross-validated against the standard library ---------


def _accepts(text: str) -> bool:
    from llm.serving.json_grammar import JSONGrammar

    grammar = JSONGrammar()
    return grammar.feed(text) and grammar.accept()


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        "[]",
        '{"a": 1}',
        '{"a": "bc"}',
        '{"a": [1, 2]}',
        "[1, 2, 3]",
        '"s"',
        "123",
        "true",
        "null",
        '{"a": {"b": null}}',
        '{"a": 1, "b": 2}',
        "[[1], [2]]",
        '{"a": 1.5e3}',
        '{"a": [], "b": {}}',
        '{"k": "hello world"}',
        "[-1.5e-3, true, null]",
        '{"a": [{"b": [1, {"c": "d"}]}]}',
    ],
)
def test_valid_json_is_accepted(text):
    assert _accepts(text), f"the grammar rejected valid JSON: {text!r}"
    assert json.loads(text) is not None or text == "null"


@pytest.mark.parametrize(
    "text",
    [
        '{"a": }',
        "[1,]",
        "abc",
        '{"a" 1}',
        '"unterminated',
        '{"a":1} extra',
        "{,}",
        "[1 2]",
        "",
        '{"a": 1,,}',
    ],
)
def test_invalid_json_is_refused(text):
    assert not _accepts(text), f"the grammar accepted invalid JSON: {text!r}"


def test_the_grammar_agrees_with_json_loads_over_a_large_random_sample():
    """Cross-validation against the standard library, not just hand-picked cases.

    A hand-written automaton is exactly the kind of code that is right on the
    examples you thought of and wrong on the one you did not. ``json.dumps``
    generates the valid side and targeted mutations generate the invalid side; a
    disagreement in EITHER direction fails here.
    """
    import random

    def random_json(rng, depth=0):
        choices = ["int", "float", "str", "bool", "null"] + (["obj", "arr"] if depth < 3 else [])
        kind = rng.choice(choices)
        if kind == "int":
            return rng.randint(-1000, 1000)
        if kind == "float":
            return rng.uniform(-1e3, 1e3)
        if kind == "str":
            return "".join(rng.choice("abcXYZ 019_-.!") for _ in range(rng.randint(0, 8)))
        if kind == "bool":
            return rng.choice([True, False])
        if kind == "null":
            return None
        if kind == "obj":
            return {f"k{i}": random_json(rng, depth + 1) for i in range(rng.randint(0, 4))}
        return [random_json(rng, depth + 1) for _ in range(rng.randint(0, 4))]

    rng = random.Random(1234)  # noqa: S311 - fixed seed for reproducible fixtures
    checked = 0
    for _ in range(120):
        value = random_json(rng)
        for text in (json.dumps(value), json.dumps(value, separators=(",", ":"))):
            assert _accepts(text), f"grammar rejected json.dumps output: {text[:80]!r}"
            checked += 1

    # The invalid side: truncations and appended junk must be refused.
    for _ in range(60):
        value = random_json(rng)
        text = json.dumps(value)
        if len(text) < 2:
            continue
        for broken in (text[:-1], text + " x", text + ",", "{" + text):
            try:
                json.loads(broken)
                valid = True
            except ValueError, TypeError:
                valid = False
            assert _accepts(broken) == valid, f"grammar disagrees with json.loads on {broken[:60]!r}"
            checked += 1

    assert checked > 200, f"only {checked} cases ran; the sweep is too thin"


# --- schema validation ------------------------------------------------------


_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


def test_a_conforming_value_has_no_problems():
    from llm.serving.json_grammar import validate_against_schema

    assert validate_against_schema({"name": "Ann", "age": 3}, _SCHEMA) == []


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        ({"name": "Ann"}, "age"),
        ({"name": "Ann", "age": "3"}, "integer"),
        ({"name": "Ann", "age": 3, "z": 1}, "z"),
        ({"age": 3}, "name"),
    ],
)
def test_violations_are_reported_with_their_path(value, fragment):
    from llm.serving.json_grammar import validate_against_schema

    problems = validate_against_schema(value, _SCHEMA)
    assert problems, f"no problem reported for {value!r}"
    assert any(fragment in problem for problem in problems), problems


def test_a_boolean_does_not_satisfy_an_integer():
    """``True`` IS an ``int`` in Python; JSON keeps them distinct.

    Checking ``isinstance(value, int)`` alone would let ``{"age": true}`` pass a
    schema that says integer.
    """
    from llm.serving.json_grammar import validate_against_schema

    problems = validate_against_schema({"name": "Ann", "age": True}, _SCHEMA)
    assert problems, "a boolean passed an integer schema"
    assert any("integer" in problem for problem in problems), problems


# --- request plumbing -------------------------------------------------------


def test_text_format_json_schema_is_parsed():
    from llm.serving.schemas import ResponsesRequest

    request = ResponsesRequest(
        input="hi",
        text={"format": {"type": "json_schema", "name": "Person", "schema": _SCHEMA}},
    )
    assert request.text.format.type == "json_schema"
    assert request.text.format.name == "Person"
    assert request.text.format.schema_ == _SCHEMA


def test_text_format_is_not_refused_as_unsupported():
    """It used to be on the unsupported-knob list; structured output is real now."""
    from llm.serving.schemas import ResponsesRequest

    request = ResponsesRequest(input="hi", text={"format": {"type": "json_object"}})
    assert request.text.format.type == "json_object"


def test_structured_output_instruction_reaches_the_prompt():
    """The schema must be rendered into the prompt the model actually reads."""
    from llm.serving.chat_template import messages_to_prompt
    from llm.serving.routers.responses import _to_chat_messages
    from llm.serving.schemas import ResponsesRequest

    request = ResponsesRequest(
        input="hi",
        text={"format": {"type": "json_schema", "name": "Person", "schema": _SCHEMA}},
    )
    from llm.serving.routers.responses import _structured_output_spec

    instruction, schema, name = _structured_output_spec(request)
    assert schema == _SCHEMA
    assert name == "Person"
    assert instruction is not None

    messages = [
        *_to_chat_messages(request),
        __import__("llm.serving.schemas", fromlist=["ChatMessage"]).ChatMessage(role="system", content=instruction),
    ]
    rendered = messages_to_prompt(messages)
    assert "Person" in rendered
    assert "JSON Schema" in rendered


def test_plain_text_mode_adds_no_instruction():
    from llm.serving.routers.responses import _structured_output_spec
    from llm.serving.schemas import ResponsesRequest

    instruction, schema, name = _structured_output_spec(ResponsesRequest(input="hi"))
    assert (instruction, schema, name) == (None, None, None)


def test_json_object_mode_asks_for_json_but_carries_no_schema():
    from llm.serving.routers.responses import _structured_output_spec
    from llm.serving.schemas import ResponsesRequest

    instruction, schema, _name = _structured_output_spec(
        ResponsesRequest(input="hi", text={"format": {"type": "json_object"}})
    )
    assert schema is None
    assert instruction is not None
    assert "JSON" in instruction


# --- the report, not the prevention -----------------------------------------


def test_a_non_conforming_reply_is_reported():
    """The server must be able to say a structured reply did not validate.

    This is the honest half of the feature: the grammar is not (yet) a hard logit
    mask, so the contract is "we check", not "we cannot produce a violation". If
    this ever becomes unnecessary because the mask landed, this test should be
    replaced by one asserting the violation cannot be produced at all — not
    deleted.
    """
    from llm.serving.routers.responses import _check_structured_output

    assert _check_structured_output('{"name": "Ann", "age": 3}', _SCHEMA) == []

    problems = _check_structured_output('{"name": "Ann"}', _SCHEMA)
    assert problems
    assert any("age" in problem for problem in problems), problems

    not_json = _check_structured_output("Sure, the name is Ann.", _SCHEMA)
    assert not_json
    assert "not valid JSON" in not_json[0], not_json


def test_the_mask_builder_admits_only_grammatical_tokens():
    """The logit-mask half exists and is correct, even though it is not wired yet.

    Kept tested so that wiring it into the generation loop later is a plumbing
    change rather than a rewrite: the mapping from grammar state to admissible
    token ids is already verified here.
    """
    from llm.serving.json_grammar import JSONGrammar, build_logit_mask

    # A tiny character-level vocabulary: digits, quotes, braces, comma, colon.
    id_to_token = {
        0: "{",
        1: "}",
        2: '"',
        3: ":",
        4: ",",
        5: "a",
        6: "1",
        7: " ",
        8: "x",  # never legal as the first character of a JSON document
    }
    grammar = JSONGrammar()
    mask = build_logit_mask(grammar, id_to_token)
    assert mask is not None
    assert 0 in mask, "an object may start with '{'"
    assert 8 not in mask, "'x' cannot start a JSON document"
    assert 1 not in mask, "'}' cannot be the first character"


_PREFIXES = [
    "",
    "{",
    '{"a"',
    '{"a":',
    '{"a":1',
    '{"a":1,',
    '{"a":"b',
    '{"a":"b\\',
    "[",
    "[1",
    "[1,",
    "[[1]",
    '{"a":[1,2]',
]


def _multi_char_vocab() -> dict[int, str]:
    """One- to five-character tokens, plus the multi-character shapes that hurt.

    The hand-added entries are the cases a character-membership test gets wrong:
    tokens that START legally and then go nowhere (``"} "``), and tokens whose
    middle characters are not currently legal even though the whole token is
    (``,"b"`` — comma, key, colon in one token).
    """
    import random

    rng = random.Random(5)  # noqa: S311 - fixed seed for a reproducible fixture
    alphabet = 'abcdefghijklmnopqrstuvwxyz0123456789{}[]",: -.'
    vocab = {i: "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5))) for i in range(4000)}
    for offset, token in enumerate(["} ", "}\n", '":1}', ',"b"', ', "', "1, ", "]}", "]} "]):
        vocab[4000 + offset] = token
    return vocab


@pytest.mark.parametrize("prefix", _PREFIXES)
def test_the_mask_admits_no_token_the_grammar_would_reject(prefix):
    """Admitting a token the automaton cannot consume is the worse direction.

    ``build_logit_mask`` used to test ``all(char in allowed ...)``, where
    ``allowed`` is the set of legal NEXT characters. A multi-character token like
    ``"} "`` starts with a legal ``}`` and then has nowhere to go, so it was
    admitted, fed to the automaton, rejected, and the processor's next call saw
    ``failed`` — it then gave up and stopped constraining the rest of the run.
    One bad admission therefore cost the entire guarantee.

    Measured on the fixture vocabulary before the fix: 685 of 7033 admitted
    tokens (about 10%) were rejected by ``feed``.
    """
    from llm.serving.json_grammar import JSONGrammar, build_logit_mask

    vocab = _multi_char_vocab()
    grammar = JSONGrammar()
    if not grammar.feed(prefix):
        pytest.skip(f"the fixture prefix {prefix!r} is not itself valid JSON")

    mask = build_logit_mask(grammar, vocab, vocab_size=len(vocab), eos_id=None)
    assert mask, f"no token was admitted for {prefix!r}"

    rejected = []
    for token_id in mask:
        probe = JSONGrammar()
        assert probe.feed(prefix)
        if not probe.feed(vocab[token_id]):
            rejected.append(vocab[token_id])
    assert not rejected, f"the mask admitted tokens the grammar refuses at {prefix!r}: {rejected[:8]}"


@pytest.mark.parametrize("prefix", _PREFIXES)
def test_the_mask_admits_every_token_the_grammar_accepts(prefix):
    """The other direction: a legal multi-character token must not be forbidden.

    ``,"b"`` is a legal continuation at ``{"a":1`` — comma, then a key, then a
    colon — but its middle characters are not in the current allowed set, so the
    membership test rejected the whole token. A mask that is merely stricter
    than the grammar silently removes text the model is entitled to produce.
    """
    from llm.serving.json_grammar import JSONGrammar, build_logit_mask

    vocab = _multi_char_vocab()
    grammar = JSONGrammar()
    if not grammar.feed(prefix):
        pytest.skip(f"the fixture prefix {prefix!r} is not itself valid JSON")

    mask = build_logit_mask(grammar, vocab, vocab_size=len(vocab), eos_id=None) or set()

    missed = []
    for token_id, text in vocab.items():
        probe = JSONGrammar()
        assert probe.feed(prefix)
        if probe.feed(text) and token_id not in mask:
            missed.append(text)
    assert not missed, f"the mask forbade tokens the grammar accepts at {prefix!r}: {missed[:8]}"


def test_the_mask_and_the_grammar_agree_on_the_repo_tokenizer():
    """The vocabulary the serving path actually masks, checked the same way.

    ``HFTokenizer`` exposes no ``itos`` map, so a real deployment masks with a
    character-level tokenizer's vocabulary. That is the case the fast path in
    ``_token_is_legal`` decides by membership alone, and it has to agree with the
    automaton exactly rather than approximately.
    """
    from llm.runtime.tokenizer_factory import DEFAULT_SIMPLE_CORPUS
    from llm.serving.json_grammar import JSONGrammar, build_logit_mask
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tokenizer = SimpleCharacterTokenizer(DEFAULT_SIMPLE_CORPUS)
    vocab = tokenizer.itos
    checked = 0
    for prefix in _PREFIXES:
        grammar = JSONGrammar()
        if not grammar.feed(prefix):
            continue
        mask = build_logit_mask(grammar, vocab, vocab_size=tokenizer.vocab_size, eos_id=None) or set()
        for token_id, text in vocab.items():
            probe = JSONGrammar()
            assert probe.feed(prefix)
            accepted = probe.feed(text)
            assert accepted == (token_id in mask), (
                f"mask and grammar disagree on {text!r} at {prefix!r}: "
                f"grammar accepts={accepted}, masked_in={token_id in mask}"
            )
            checked += 1
    assert checked > 200, f"only {checked} token checks ran; the sweep is too thin"


# --- constrained decoding (the logits processor) ----------------------------


def _toy_vocab() -> dict[int, str]:
    """A de-duplicated character vocabulary that can express any JSON."""
    chars = list(dict.fromkeys('{}[]",:0123456789- truefalsn'))
    return dict(enumerate(chars))


def _legal_chars(processor, context: str, vocab_size: int) -> set[str]:
    import torch

    out = processor(torch.zeros(vocab_size), context)
    allowed = out.isfinite()
    return {processor._id_to_token[i] for i in allowed.nonzero().flatten().tolist()}


def test_the_processor_masks_illegal_continuations():
    """A logits processor must actually remove the impossible next characters.

    This is the half that turns structured output from "we check the reply" into
    "the reply cannot be malformed", so each state is asserted on the characters
    that must survive AND on one that must not.
    """
    from llm.serving.json_grammar import GrammarConstrainedProcessor

    vocab = _toy_vocab()
    processor = GrammarConstrainedProcessor(vocab, eos_id=None, vocab_size=len(vocab))

    first = _legal_chars(processor, "", len(vocab))
    assert "{" in first
    assert '"' in first
    assert "x" not in first, "a bare 'x' cannot start a JSON document"

    after_object = _legal_chars(processor, "{", len(vocab))
    assert '"' in after_object, "an object starts with a key"
    assert "1" not in after_object, "an object cannot start with a bare number"

    after_key = _legal_chars(processor, '{"a"', len(vocab))
    assert ":" in after_key
    assert "1" not in after_key, "a key must be followed by ':'"


def test_leading_whitespace_is_refused_while_the_document_is_empty():
    """JSON allows leading blanks; a decoder must not.

    Measured before this rule: a constrained run emitted 40 tokens of pure space
    and never reached the document, because space stays legal at position 0 and
    the next step is again unconstrained.
    """
    from llm.serving.json_grammar import GrammarConstrainedProcessor

    vocab = _toy_vocab()
    processor = GrammarConstrainedProcessor(vocab, eos_id=None, vocab_size=len(vocab))
    first = _legal_chars(processor, "", len(vocab))
    assert " " not in first
    assert "\n" not in first


def test_accept_is_pure_and_does_not_finish_the_document():
    """``accept()`` must report without advancing the automaton.

    An earlier version called ``_value_completed()`` here, so asking mid-run
    marked the document finished: measured, a constrained generation emitted "9",
    the next ``accept()`` flipped the state to done, every further token became
    illegal, and the processor gave up and let an unconstrained tail through.
    """
    from llm.serving.json_grammar import JSONGrammar

    grammar = JSONGrammar()
    assert grammar.feed("9")
    before = (grammar.state, grammar.done)

    assert grammar.accept() is True  # "9" IS a complete document
    assert grammar.accept() is True, "asking twice must not change the answer"
    assert (grammar.state, grammar.done) == before, "accept() mutated the automaton"

    # The document can still grow: "9" may become "99".
    assert grammar.step("9")
    assert grammar.state != "done"


@pytest.mark.parametrize(
    ("prefix", "completion"),
    [
        ('{"a', '": 1}'),
        ('{"a": "v', '"}'),
        ('["ab', '"]'),
        ('{"outer": ["x', '"]}'),
    ],
)
def test_a_clone_mid_string_can_still_close_that_string(prefix, completion):
    """``clone()`` must carry the key/value flag for the string in progress.

    ``string_is_key`` is set when a string starts, because the same closing quote
    means "the key ended, expect ':'" or "the value ended" depending on context.
    It used to be assigned ad hoc rather than declared as a field, so ``clone``
    (which copies fields) dropped it and the first closing quote raised
    ``AttributeError: 'JSONGrammar' object has no attribute 'string_is_key'``.
    Every prefix here ends INSIDE a string, which is the state that triggers it.

    The completion depends on the prefix: a key must still be followed by
    ``: value``, a value string closes its container.
    """
    from llm.serving.json_grammar import JSONGrammar

    original = JSONGrammar()
    assert original.feed(prefix)

    clone = original.clone()
    assert clone.string_is_key == original.string_is_key, "the clone lost the string role"
    # The clone must be able to finish the string it was copied inside of.
    assert clone.feed(completion), f"the clone could not finish {prefix!r}"
    assert clone.accept(), f"the cloned document did not complete for {prefix!r}"

    # Independence in the other direction: the original is still mid-string.
    assert original.state != clone.state, "advancing the clone moved the original"


def test_a_clone_keeps_non_default_configuration():
    """A clone must reproduce the instance's settings, not the class defaults.

    ``clone`` rebuilt the state by naming fields explicitly, and
    ``forbid_leading_whitespace`` was not in that list, so a grammar constructed
    with ``forbid_leading_whitespace=False`` silently became the default
    (whitespace-refusing) one on copy. Measured before the fix: the original
    allowed a leading space and the clone did not.
    """
    from llm.serving.json_grammar import JSONGrammar

    permissive = JSONGrammar(forbid_leading_whitespace=False)
    assert " " in permissive.allowed_characters()
    clone = permissive.clone()
    assert clone.forbid_leading_whitespace is False
    assert " " in clone.allowed_characters(), "the clone reset a non-default setting"

    # The strict value round-trips too, so the assertion above is not one-sided.
    strict = JSONGrammar()
    assert " " not in strict.allowed_characters()
    assert strict.clone().forbid_leading_whitespace is True


def test_every_declared_field_survives_a_clone():
    """The copy must cover EVERY field the class declares, whatever they are.

    Both defects in ``clone`` were the same failure: a hand-maintained list of
    fields drifted from the class. Comparing the whole dataclass instead of one
    field per test means a field added later is covered the moment it is
    declared, and this test — not a reviewer — is what notices if ``clone``
    ever goes back to naming fields by hand.
    """
    import dataclasses

    from llm.serving.json_grammar import JSONGrammar

    fields = [f.name for f in dataclasses.fields(JSONGrammar)]
    assert len(fields) >= 8, f"the grammar lost fields: {fields}"

    # Build an instance whose every field differs from its default, so a copy
    # that resets any one of them is visible.
    grammar = JSONGrammar()
    assert grammar.feed('{"key": ["a'), "fixture must be mid-string and mid-nesting"
    grammar.string_is_key = True
    grammar.forbid_leading_whitespace = False
    grammar.literal_target = "true"
    grammar.literal_index = 2
    grammar.unicode_remaining = 3

    clone = grammar.clone()
    for name in fields:
        assert getattr(clone, name) == getattr(grammar, name), f"clone dropped field {name!r}"

    # And the copy is deep: mutating the clone's stack cannot reach the original.
    clone.stack.append(clone.stack[0])
    assert len(grammar.stack) != len(clone.stack), "the clone shared its stack with the original"


def test_a_clone_shares_no_mutable_field_with_the_original():
    """A field added to the class later cannot silently become shared.

    ``clone`` copies scalars by value and rebuilds the frame stack explicitly.
    That is correct today, but it is the kind of code where a future field of a
    MUTABLE type — a list, a dict, a set — would be copied shallowly and then
    mutated through by whichever side advanced first, reintroducing exactly the
    aliasing bug ``clone`` exists to prevent.

    Rather than name the mutable fields (which would just restate the list this
    fix removed), this walks ``dataclasses.fields`` and fails for ANY field whose
    value is mutable and shared with the original. Adding such a field without a
    copy rule turns this red with the field's name.
    """
    import dataclasses

    from llm.serving.json_grammar import JSONGrammar

    grammar = JSONGrammar()
    assert grammar.feed('{"a": [1,')
    clone = grammar.clone()

    mutable_types = (list, dict, set, bytearray)
    shared = []
    for f in dataclasses.fields(JSONGrammar):
        original = getattr(grammar, f.name)
        if isinstance(original, mutable_types) and getattr(clone, f.name) is original:
            shared.append(f.name)
    assert not shared, f"clone shares mutable fields with the original: {shared}"

    # The stack's ELEMENTS must be independent too. Appending to the clone's list
    # (asserted above) would still pass if the frames themselves were shared.
    assert grammar.stack, "fixture must be mid-nesting"
    assert clone.stack, "the clone lost its nesting state"
    for original_frame, cloned_frame in zip(grammar.stack, clone.stack, strict=False):
        assert original_frame is not cloned_frame, "the clone shared a frame object with the original"
        cloned_frame.count = 99
    assert all(frame.count != 99 for frame in grammar.stack), "mutating a cloned frame reached the original"


def test_a_complete_document_admits_only_eos():
    """Once the JSON is finished the only legal move is to stop.

    Without this the decoder keeps sampling after a complete document, producing
    trailing data ("69e" + newline, measured) that ``json.loads`` rejects.
    """
    from llm.serving.json_grammar import JSONGrammar, build_logit_mask

    vocab = _toy_vocab()
    eos = max(vocab) + 1
    grammar = JSONGrammar()
    assert grammar.feed("null")
    assert grammar.accept()

    mask = build_logit_mask(grammar, vocab, vocab_size=eos + 1, eos_id=eos)
    assert mask == {eos}, f"a finished document should allow only EOS, got {mask}"

    # The processor keeps its own id->text map, so an out-of-vocabulary EOS id is
    # unknown to ``_legal_chars``; assert through the mask builder instead, which
    # is the layer that decides.
    assert build_logit_mask(grammar, vocab, vocab_size=eos + 1, eos_id=eos) == {eos}


def test_the_processor_is_optional_and_changes_nothing_when_absent():
    """A plain request must take exactly the unconstrained path.

    The hook lives in the generation loop, so a regression that applied it
    unconditionally would silently constrain every request on the server.
    """
    from llm.generation.backends import GenerationConfig

    assert GenerationConfig().logits_processor is None


# --- response_format on /v1/chat/completions -------------------------------
#
# Chat spells structured output differently from the Responses API: it NESTS the
# spec under ``json_schema``. Both are OpenAI's own shapes, so both are lowered
# to one (instruction, schema, name) triple and share the grammar and processor.


def test_chat_response_format_json_schema_is_parsed():
    from llm.serving.schemas import ChatCompletionRequest

    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        response_format={"type": "json_schema", "json_schema": {"name": "P", "schema": _SCHEMA}},
    )
    assert request.response_format.type == "json_schema"
    assert request.response_format.json_schema.name == "P"
    assert request.response_format.json_schema.schema_ == _SCHEMA


def test_chat_response_format_is_not_refused_as_unsupported():
    """It used to be on the unsupported list; structured output is real now."""
    from llm.serving.schemas import ChatCompletionRequest

    for fmt in ({"type": "json_object"}, {"type": "text"}):
        request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], response_format=fmt)
        assert request.response_format.type == fmt["type"]


@pytest.mark.parametrize(
    ("fmt", "expect_instruction", "expect_schema"),
    [
        (None, False, False),
        ({"type": "text"}, False, False),
        ({"type": "json_object"}, True, False),
        ({"type": "json_schema", "json_schema": {"name": "P", "schema": {"type": "object"}}}, True, True),
    ],
)
def test_chat_lowers_response_format_to_one_spec(fmt, expect_instruction, expect_schema):
    """Every mode must resolve to the same triple the Responses API uses.

    ``text`` is a no-op, ``json_object`` asks for JSON without a schema, and
    ``json_schema`` carries both — if these diverged, the two endpoints would
    constrain differently for the same user intent.
    """
    from llm.serving.routers.chat import _response_format_spec
    from llm.serving.schemas import ChatCompletionRequest

    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        **({} if fmt is None else {"response_format": fmt}),
    )
    instruction, schema, _name = _response_format_spec(request)
    assert (instruction is not None) is expect_instruction
    assert (schema is not None) is expect_schema


def test_chat_and_responses_agree_on_the_instruction():
    """The same schema must produce the SAME instruction text on both endpoints.

    They differ only in where the schema sits in the request; the model sees one
    prompt either way, and two renderings would mean two behaviours.
    """
    from llm.serving.routers.chat import _response_format_spec
    from llm.serving.routers.responses import _structured_output_spec
    from llm.serving.schemas import ChatCompletionRequest, ResponsesRequest

    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}

    chat_instruction, chat_schema, chat_name = _response_format_spec(
        ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_schema", "json_schema": {"name": "P", "schema": schema}},
        )
    )
    responses_instruction, responses_schema, responses_name = _structured_output_spec(
        ResponsesRequest(input="hi", text={"format": {"type": "json_schema", "name": "P", "schema": schema}})
    )

    assert chat_schema == responses_schema == schema
    assert chat_name == responses_name == "P"
    assert chat_instruction == responses_instruction


def test_the_json_object_instruction_is_shared_between_endpoints():
    """``json_object`` must render identically too."""
    from llm.serving.routers.chat import _response_format_spec
    from llm.serving.routers.responses import _structured_output_spec
    from llm.serving.schemas import ChatCompletionRequest, ResponsesRequest

    chat_instruction, _, _ = _response_format_spec(
        ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    )
    responses_instruction, _, _ = _structured_output_spec(
        ResponsesRequest(input="hi", text={"format": {"type": "json_object"}})
    )
    assert chat_instruction == responses_instruction


# --- the number sub-automaton ----------------------------------------------
#
# A single "digit-ish" state accepted "14e", "19-" and "07". Measured on 30
# seeded runs those three shapes were every numeric failure, and fixing them
# moved the constrained success rate from 20/30 to 29/30. Each form is pinned
# here both ways: the valid ones must be accepted, the invalid ones refused, and
# the whole group is cross-checked against ``json.loads``.


@pytest.mark.parametrize(
    "text",
    ["0", "1", "19", "-5", "1.5", "1.5e3", "1.5E-3", "0.5", "123", "-0.25", "1e10", "1E+5", "-0.0", "1E-7"],
)
def test_valid_numbers_are_accepted(text):
    assert _accepts(text), f"the grammar rejected a valid number: {text!r}"


@pytest.mark.parametrize(
    "text",
    [
        "07",  # leading zero
        "00",
        "14e",  # exponent marker with no digits
        "1e",
        "1e+",
        "19-",  # a sign inside the integer part
        "9+1",
        "1.",  # a dot with no fraction
        ".5",
        "1..2",
        "1e1e1",
    ],
)
def test_invalid_numbers_are_refused(text):
    assert not _accepts(text), f"the grammar accepted an invalid number: {text!r}"


def test_numbers_agree_with_json_loads():
    """Cross-check the number grammar against the standard library."""
    import random

    rng = random.Random(7)  # noqa: S311 - deterministic fixtures
    values = []
    for _ in range(200):
        values.append(rng.randint(-(10**6), 10**6))
        values.append(rng.uniform(-1e6, 1e6))
        values.append(float(rng.randint(-(10**3), 10**3)))
    for value in values:
        text = json.dumps(value)
        assert _accepts(text), f"rejected a json.dumps number: {text!r}"


# --- string bodies must exclude raw control characters ----------------------


def test_a_raw_control_character_inside_a_string_is_refused():
    """RFC 8259 forbids unescaped control characters in a string.

    Measured: a constrained run emitted a literal TAB inside a string, and the
    whole document then failed with "Invalid control character at" — the mask had
    been letting every character through in a string body.
    """
    for body in ('"\ta"', '"a\nb"', '"a\x00b"'):
        assert not _accepts(body), f"accepted a raw control character: {body!r}"


def test_an_escaped_control_character_is_fine():
    """The ESCAPED form is legal, so the guard must not over-reject."""
    assert _accepts('"a\\tb"')
    assert _accepts('"a\\nb"')
    assert _accepts('"a\\u00e9b"')


def test_a_string_closes_normally():
    """Excluding the quote alongside the control characters made strings unclosable."""
    assert _accepts('""')
    assert _accepts('"ab"')
    assert _accepts('{"k": "v w"}')


# --- the bail-out paths ----------------------------------------------------
#
# The processor has three ways to stop constraining, and every one of them must
# leave the logits USABLE. A mask that sets every logit to -inf makes the sampler
# return NaN or crash, which would be worse than emitting unconstrained text.


def test_no_vocabulary_mapping_bails_out_cleanly():
    """An empty id->text map means there is nothing to mask against."""
    import torch

    from llm.serving.json_grammar import GrammarConstrainedProcessor

    processor = GrammarConstrainedProcessor({}, eos_id=None, vocab_size=4)
    out = processor(torch.zeros(4), "")

    assert processor.gave_up is True
    assert torch.isfinite(out).any(), "the bail-out masked every logit"
    assert not torch.isnan(out).any()


def test_a_broken_prefix_bails_out_cleanly():
    """Once the text already violates the grammar, masking cannot save it."""
    import torch

    from llm.serving.json_grammar import GrammarConstrainedProcessor

    vocab = _toy_vocab()
    processor = GrammarConstrainedProcessor(vocab, eos_id=None, vocab_size=len(vocab))
    out = processor(torch.zeros(len(vocab)), "not json at all")

    assert processor.gave_up is True
    assert torch.isfinite(out).any()
    assert not torch.isnan(out).any()


def test_an_inexpressible_continuation_bails_out_cleanly():
    """A vocabulary that cannot express the next character must not be forced.

    Forcing a token would break the JSON contract silently; returning the raw
    logits lets the post-generation check report the failure instead.
    """
    import torch

    from llm.serving.json_grammar import GrammarConstrainedProcessor

    # Only digits: after '{' a key (a quote) is required, which this vocabulary
    # cannot produce.
    digits_only = {0: "1", 1: "2", 2: "3"}
    processor = GrammarConstrainedProcessor(digits_only, eos_id=None, vocab_size=3)
    out = processor(torch.zeros(3), "{")

    assert processor.gave_up is True
    assert torch.isfinite(out).any(), "an inexpressible state produced an all -inf mask"
    assert not torch.isnan(out).any()


def test_a_bailed_out_processor_stops_constraining_on_later_calls():
    """After giving up it must keep returning the logits unchanged.

    A processor that resumed masking midway would produce a reply whose prefix is
    unconstrained and whose suffix is constrained — neither valid JSON nor a
    clean fallback.
    """
    import torch

    from llm.serving.json_grammar import GrammarConstrainedProcessor

    vocab = _toy_vocab()
    processor = GrammarConstrainedProcessor(vocab, eos_id=None, vocab_size=len(vocab))
    processor(torch.zeros(len(vocab)), "not json")
    assert processor.gave_up is True

    logits = torch.arange(len(vocab), dtype=torch.float32)
    after = processor(logits.clone(), "still not json {")
    assert torch.equal(after, logits), "a bailed-out processor modified the logits again"


def test_incremental_advance_matches_a_fresh_parse():
    """The processor reuses grammar state across steps; it must track the text.

    It advances the automaton by only the newly produced suffix, so a bug there
    would constrain against a stale prefix. Each prefix is compared with a
    from-scratch parse of the same text, using a FRESH processor each time (a
    shared instance would accumulate state and make the comparison meaningless).
    """
    import torch

    from llm.serving.json_grammar import GrammarConstrainedProcessor, JSONGrammar, build_logit_mask

    vocab = _toy_vocab()
    size = len(vocab)
    prefixes = ["", "{", '{"', '{"a', '{"a"', '{"a":', '{"a":1', '{"a":1}', "[", "[1", "[1,", "[1,2"]

    checked = 0
    for prefix in prefixes:
        processor = GrammarConstrainedProcessor(vocab, eos_id=None, vocab_size=size)
        out = processor(torch.zeros(size), prefix)
        got = {vocab[i] for i in out.isfinite().nonzero().flatten().tolist()}

        grammar = JSONGrammar()
        grammar.feed(prefix)
        mask = build_logit_mask(grammar, vocab, vocab_size=size, eos_id=None)
        if mask is None:
            continue  # the processor bails out; not a mask comparison
        expected = {vocab[i] for i in mask}
        assert got == expected, f"state drifted at {prefix!r}: got {sorted(got)}, want {sorted(expected)}"
        checked += 1

    assert checked >= 8, f"only {checked} prefixes were actually comparable"


# --- both structured-output surfaces must report the SAME failures ----------
#
# The two OpenAI endpoints spell structured output differently, but a caller buys
# one guarantee either way: "the reply I get parses as JSON and matches my
# schema". The chat route parsed the schema into ``_format_schema`` and then
# discarded it, so a non-conforming reply was returned as a normal 200 with no
# log record at all, while the identical reply on /v1/responses produced a
# WARNING. These tests hold the two routes to the same standard.


@pytest.fixture
def structured_client(monkeypatch, device):
    """TestClient whose generation service returns a reply we choose.

    The mock is installed the same way ``test_logit_bias_plumbing`` does it:
    the lifespan's factory calls are replaced so no real model is loaded, then
    the routers' module-level ``generation_service`` is rebound after startup so
    the recording mock intercepts requests.
    """
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    import llm.serving.routers.chat as chat_module
    import llm.serving.routers.generate as generate_module
    import llm.serving.routers.responses as responses_module
    from llm.serving.api import app
    from llm.serving.auth import api_key_header
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.config import ServingConfig
    from llm.serving.generation_service import ServingGenerationService

    service = MagicMock()
    service.stream.return_value = iter([])
    # No ``itos`` map: the processor path is skipped and only the post-check runs,
    # which is the half this test is about.
    service.tokenizer = MagicMock(spec=["encode", "decode", "vocab_size", "eos_token_id"])
    service.tokenizer.vocab_size = 100
    service.tokenizer.eos_token_id = 99

    cfg = ServingConfig(
        api_key="test-key",
        request_timeout=30.0,
        chat_message_template="",
        chat_generation_prefix="",
        device=str(device),
    )

    monkeypatch.setattr(ServingGenerationService, "from_config", classmethod(lambda cls, config, **kw: MagicMock()))
    monkeypatch.setattr(
        ContinuousBatchingEngine, "from_serving_config", classmethod(lambda cls, config, **kw: MagicMock())
    )
    monkeypatch.setattr("llm.serving.api._log_server_config", lambda *a, **kw: None)

    with TestClient(app) as client:
        for module in (chat_module, generate_module, responses_module):
            monkeypatch.setattr(module, "generation_service", service, raising=False)
        for module in (chat_module, generate_module, responses_module):
            monkeypatch.setattr(module, "config", cfg, raising=False)
        client.headers[api_key_header.model.name] = "test-key"
        yield client, service


def _chat_payload(schema, **extra):
    return {
        "model": "llm",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 32,
        "response_format": {"type": "json_schema", "json_schema": {"name": "Person", "schema": schema}},
        **extra,
    }


def _responses_payload(schema, **extra):
    return {
        "model": "llm",
        "input": "hi",
        "max_output_tokens": 32,
        "text": {"format": {"type": "json_schema", "name": "Person", "schema": schema}},
        **extra,
    }


@pytest.mark.slow
def test_chat_completions_reports_a_reply_that_violates_its_schema(structured_client, caplog):
    """The chat route must not silently accept a schema violation.

    Measured before this was wired: the same reply logged a WARNING through
    ``/v1/responses`` and produced ZERO records through ``/v1/chat/completions``,
    because ``_response_format_spec`` returned the schema and the handler bound
    it to an underscore-prefixed name and never used it.
    """
    client, service = structured_client
    # Valid JSON, but missing the required ``age`` -- exactly the case the grammar
    # cannot catch, since it enforces syntax and not structure.
    service.generate.return_value = '{"name": "Ann"}'

    with caplog.at_level("WARNING"):
        response = client.post("/v1/chat/completions", json=_chat_payload(_SCHEMA))

    assert response.status_code == 200
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("did not validate" in m for m in warnings), f"the violation was not reported: {warnings}"
    assert any("Person" in m for m in warnings), f"the report does not name the schema: {warnings}"


@pytest.mark.slow
def test_both_routes_report_the_same_violation(structured_client, caplog):
    """One guarantee, so one report — on whichever surface the caller used.

    A conforming reply must log nothing on either route, and a violating reply
    must be reported on both. Asserting the pair is what keeps the two spellings
    of structured output from drifting apart again.
    """
    client, service = structured_client

    for reply in ('{"name": "Ann", "age": 3}', '{"name": "Ann"}', "Sure, the name is Ann."):
        service.generate.return_value = reply

        caplog.clear()
        with caplog.at_level("WARNING"):
            chat = client.post("/v1/chat/completions", json=_chat_payload(_SCHEMA))
        chat_reports = [r.getMessage() for r in caplog.records if "did not validate" in r.getMessage()]

        caplog.clear()
        with caplog.at_level("WARNING"):
            responses = client.post("/v1/responses", json=_responses_payload(_SCHEMA))
        responses_reports = [r.getMessage() for r in caplog.records if "did not validate" in r.getMessage()]

        assert chat.status_code == 200
        assert responses.status_code == 200
        assert bool(chat_reports) == bool(responses_reports), (
            f"the routes disagree on {reply!r}: chat={chat_reports}, responses={responses_reports}"
        )
        # And they agree on the verdict itself, not merely on "something happened".
        conforming = json.loads(reply) if reply.startswith("{") else None
        expect_report = conforming != {"name": "Ann", "age": 3}
        assert bool(chat_reports) == expect_report, f"wrong verdict for {reply!r}: {chat_reports}"


@pytest.mark.slow
def test_a_conforming_reply_logs_nothing_on_either_route(structured_client, caplog):
    """The check must not warn about a reply that is fine.

    A check that fires on success is worse than no check: it trains operators to
    ignore the message.
    """
    client, service = structured_client
    service.generate.return_value = '{"name": "Ann", "age": 3}'

    caplog.clear()
    with caplog.at_level("WARNING"):
        client.post("/v1/chat/completions", json=_chat_payload(_SCHEMA))
        client.post("/v1/responses", json=_responses_payload(_SCHEMA))

    reports = [r.getMessage() for r in caplog.records if "did not validate" in r.getMessage()]
    assert not reports, f"a conforming reply was reported as invalid: {reports}"


# --- schema keywords that were silently ignored ----------------------------
#
# ``validate_against_schema`` documented five keywords and enforced those, but
# ten more that a caller would reasonably expect were dropped without a word. A
# schema asking for ``{"age": {"minimum": 18}}`` reported a reply of
# ``{"age": 5}`` as valid, so the server certified a response the caller's own
# JSON Schema validation would reject. That is worse than checking nothing: the
# report is what the caller trusted.


_BOUNDARY_SCHEMA = {
    "type": "object",
    "properties": {
        "age": {"type": "integer", "minimum": 18, "maximum": 120},
        "name": {"type": "string", "minLength": 2, "maxLength": 10, "pattern": "^[A-Z][a-z]+$"},
        "score": {"type": "number", "multipleOf": 0.5},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3, "uniqueItems": True},
        "kind": {"const": "person"},
    },
    "required": ["age", "name", "score", "tags", "kind"],
}


def _conforming_person() -> str:
    return json.dumps({"age": 30, "name": "Ann", "score": 1.5, "tags": ["a", "b"], "kind": "person"})


def test_every_boundary_keyword_is_enforced_end_to_end():
    """A schema is only a contract if the boundaries in it are checked.

    Each case below was measured as ``[]`` (reported valid) before the keywords
    were implemented.
    """
    from llm.serving.json_grammar import check_completion_against_schema

    assert check_completion_against_schema(_conforming_person(), _BOUNDARY_SCHEMA) == []

    violations = {
        "age minimum": {"age": 5},
        "age maximum": {"age": 200},
        "name minLength": {"name": "A"},
        "name maxLength": {"name": "Aaaaaaaaaaaa"},
        "name pattern": {"name": "ann"},
        "score multipleOf": {"score": 1.3},
        "tags minItems": {"tags": []},
        "tags maxItems": {"tags": ["a", "b", "c", "d"]},
        "tags uniqueItems": {"tags": ["a", "a"]},
        "kind const": {"kind": "robot"},
    }
    valid = json.loads(_conforming_person())
    for label, override in violations.items():
        broken = {**valid, **override}
        problems = check_completion_against_schema(json.dumps(broken), _BOUNDARY_SCHEMA)
        assert problems, f"{label} was not enforced: {json.dumps(broken)} reported as valid"


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"minimum": 10}, 10),  # inclusive: the boundary itself is allowed
        ({"maximum": 10}, 10),
        ({"exclusiveMinimum": 10}, 11),
        ({"exclusiveMaximum": 10}, 9),
        ({"multipleOf": 0.1}, 0.3),  # float division must not false-positive
        ({"minLength": 2}, "ab"),
        ({"maxLength": 2}, "ab"),
        ({"pattern": "^[a-z]+$"}, "abc"),
        ({"minItems": 2}, [1, 2]),
        ({"maxItems": 1}, [1]),
        ({"uniqueItems": True}, [1, 2]),
        ({"uniqueItems": True}, [{"a": 1}, {"b": 2}]),
        ({"const": 7}, 7),
    ],
)
def test_a_value_inside_the_boundary_is_not_reported(schema, value):
    """The boundaries must be inclusive/off-by-one-correct, not merely present.

    A checker that fires on legal values trains callers to ignore it, which is
    the same failure as not checking at all.
    """
    from llm.serving.json_grammar import validate_against_schema

    assert validate_against_schema(value, schema) == []


@pytest.mark.parametrize(
    ("schema", "value", "fragment"),
    [
        ({"minimum": 10}, 9, "minimum"),
        ({"maximum": 10}, 11, "maximum"),
        ({"exclusiveMinimum": 10}, 10, "greater than"),
        ({"exclusiveMaximum": 10}, 10, "less than"),
        ({"multipleOf": 3}, 7, "multiple"),
        ({"minLength": 3}, "ab", "minLength"),
        ({"maxLength": 1}, "ab", "maxLength"),
        ({"pattern": "^a+$"}, "b", "pattern"),
        ({"minItems": 2}, [1], "minItems"),
        ({"maxItems": 1}, [1, 2], "maxItems"),
        ({"uniqueItems": True}, [1, 1], "duplicate"),
        ({"const": 7}, 8, "constant"),
    ],
)
def test_a_value_outside_the_boundary_is_reported_with_its_keyword(schema, value, fragment):
    """The message must name the constraint, so a caller can act on it."""
    from llm.serving.json_grammar import validate_against_schema

    problems = validate_against_schema(value, schema)
    assert problems, f"{value!r} should violate {schema}"
    assert any(fragment in problem for problem in problems), problems


def test_a_boolean_does_not_satisfy_a_numeric_boundary():
    """``True`` is an ``int`` in Python but not a JSON number.

    Without the guard, ``True >= 1`` made a boolean satisfy ``minimum: 1``.
    """
    from llm.serving.json_grammar import validate_against_schema

    assert validate_against_schema(True, {"type": "integer", "minimum": 1})


def test_an_unparsable_pattern_does_not_blame_the_reply():
    """A broken regex is the schema author's error, not the model's.

    Reporting the reply as invalid would send a caller chasing the model for a
    mistake in its own schema. Skipping the constraint is the honest degradation.
    """
    from llm.serving.json_grammar import validate_against_schema

    assert validate_against_schema("anything", {"pattern": "[unclosed"}) == []


def test_boundaries_are_checked_inside_nested_structures():
    """A boundary on a nested property must be enforced, with its JSON path."""
    from llm.serving.json_grammar import validate_against_schema

    schema = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"type": "integer", "minimum": 0}}},
    }
    problems = validate_against_schema({"items": [1, -2]}, schema)
    assert problems
    assert any("$.items[1]" in problem for problem in problems), problems
