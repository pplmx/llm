"""Constrained decoding for the Responses API's structured-output (``text.format``).

A JSON Schema handed to ``text.format`` is a *contract*: the caller parses the
output as JSON and expects it to validate. Prompting for JSON and hoping is not
that contract — the model can emit trailing prose, a markdown fence, or an
object that misses a required key, and the caller's parser fails at runtime.

This module implements the lexical half of constrained decoding: a character
automaton that tracks how much of a JSON document has been produced and reports
which characters may legally come next. Prefixes are then matched against the
vocabulary to build a per-step logit mask.

Scope, stated plainly:

* it enforces JSON **syntax** exactly (a masked step cannot emit text that makes
  the output non-JSON);
* it does NOT enforce the schema's structural constraints (types, required keys,
  enum values). Doing that needs the schema compiled into the automaton, which
  is a substantially larger piece of work and is called out as the remaining
  gap in the ADR rather than approximated here.

The automaton is character-based on purpose: tokenizers here can be
character-level (``SimpleCharacterTokenizer``) or subword (HF BPE), and a
character-level state machine composes with either — the vocabulary scan decides
which *tokens* are admissible given their text.

Grammar accepted (the JSON the response should contain):

    value := object | array | string | number | true | false | null
    ws    := ' ' | '\t' | '\n' | '\r'

The machine is a small hand-written stack rather than a regex because JSON
nesting is unbounded.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field

# Every character valid JSON can contain. Used to bound the vocabulary scan: a
# token whose text has a character outside this set can never be emitted once
# the constraint is active.
# Sentinel returned when the admissible set is "everything EXCEPT these"
# (a JSON string body). ``allowed_characters`` otherwise returns the concrete set
# a limit imposes.
ANY_CHARACTER = "\x00<any>"

# Characters a JSON string may NOT contain raw. RFC 8259: unescaped control
# characters (U+0000..U+001F) are illegal. A bare backslash starts an escape and
# a bare quote CLOSES the string, so both are handled by their own transitions
# rather than excluded here — measured: excluding the quote made every string
# unclosable.
STRING_FORBIDDEN = frozenset(chr(code) for code in range(0x20))

JSON_CHARS = frozenset('{}[],:"\\ \t\n\r0123456789+-.eEtruefalsn/bfu')

# States of the automaton. ``VALUE`` means "a value may start here";
# ``AFTER_VALUE`` means "a value just ended, expect a separator or a closer".
VALUE = "value"
AFTER_VALUE = "after_value"
STRING = "string"
STRING_ESCAPE = "string_escape"
STRING_UNICODE = "string_unicode"
NUMBER = "number"
# Sub-states of the number automaton (see ``_advance_number``).
NUM_SIGN = "num_sign"
NUM_ZERO = "num_zero"
NUM_INT = "num_int"
NUM_DOT = "num_dot"
NUM_FRAC = "num_frac"
NUM_EXP = "num_exp"
NUM_EXP_SIGN = "num_exp_sign"
NUM_EXP_DIGITS = "num_exp_digits"
LITERAL = "literal"
EXPECT_COLON = "expect_colon"
DONE = "done"
FAILED = "failed"

_TRUE, _FALSE, _NULL = "true", "false", "null"


# --- the number automaton --------------------------------------------------
#
# JSON numbers are ``-?(0|[1-9]\\d*)(\\.\\d+)?([eE][+-]?\\d+)?``. A single
# "any digit-ish character" state accepted ``14e``, ``19-`` and ``07``, and
# measured on 30 seeded runs those three shapes accounted for every numeric
# failure. Tracking the sub-state makes the illegal forms unreachable.

_NUMBER_STATES = frozenset({NUM_SIGN, NUM_ZERO, NUM_INT, NUM_DOT, NUM_FRAC, NUM_EXP, NUM_EXP_SIGN, NUM_EXP_DIGITS})

# Which sub-state may TERMINATE the number: a number must not end on a sign,
# a dot, or an exponent marker.
_NUMBER_TERMINAL = frozenset({NUM_ZERO, NUM_INT, NUM_FRAC, NUM_EXP_DIGITS})


def _number_allowed(state: str) -> frozenset[str]:
    """Characters that CONTINUE the number from ``state``.

    Empty means the number cannot grow further (it can only end or be followed
    by a terminator).
    """
    if state == NUM_SIGN:
        return frozenset("0123456789")
    if state == NUM_ZERO:
        # A leading zero ends the integer part; only a fraction or exponent may
        # follow, so "07" is unreachable.
        return frozenset(".eE")
    if state == NUM_INT:
        return frozenset("0123456789.eE")
    if state == NUM_DOT:
        # A dot must be followed by at least one digit.
        return frozenset("0123456789")
    if state == NUM_FRAC:
        return frozenset("0123456789eE")
    if state == NUM_EXP:
        return frozenset("0123456789+-")
    if state == NUM_EXP_SIGN:
        return frozenset("0123456789")
    return frozenset("0123456789")  # NUM_EXP_DIGITS


@dataclass
class _Frame:
    """One level of nesting: an object or an array plus its progress."""

    kind: str  # "object" | "array"
    # object: expect_key -> expecting a key string; expect_colon -> after a key;
    #         expect_value -> after the colon; expect_comma_or_end -> after a pair
    phase: str = "start"
    count: int = 0
    # Set after a ',' so a trailing comma cannot be closed by '}' / ']'.
    saw_comma: bool = False


@dataclass
class JSONGrammar:
    """Character automaton tracking a JSON document's prefix.

    Feed it the text produced so far (or step it character by character); ask it
    which characters are admissible next. ``done`` becomes True once a complete
    top-level value has been produced — everything after that is rejected, so the
    model cannot append prose.
    """

    state: str = VALUE
    stack: list[_Frame] = field(default_factory=list)
    literal_target: str = ""
    literal_index: int = 0
    unicode_remaining: int = 0
    started: bool = False
    done: bool = False
    # Whether the string currently being scanned is an object KEY or a value.
    # Declared (not assigned ad hoc in ``_start_value``) because ``clone`` copies
    # the dataclass's own fields: an attribute that lives only outside that set
    # is silently dropped by every copy, and ``_finish_string`` then raised
    # ``AttributeError: 'JSONGrammar' object has no attribute 'string_is_key'``
    # on the first closing quote after a clone.
    string_is_key: bool = False

    # -- public API --------------------------------------------------------

    # When True, leading whitespace at the very start is refused even though JSON
    # permits it. A model free to emit leading spaces emits them forever (measured:
    # 40 constrained tokens of pure space, never reaching the document), because
    # space is always legal there and the next step is again unconstrained.
    # Constrained decoding for structured output wants the document, not a prefix
    # of blanks.
    forbid_leading_whitespace: bool = True

    def allowed_characters(self) -> frozenset[str] | str:
        """Characters that may legally follow the current prefix."""
        state = self.state
        if state == DONE:
            return frozenset()
        if state == STRING:
            # A string body admits any character EXCEPT the JSON-forbidden ones
            # (raw control characters, a bare backslash, a bare quote). Listing
            # the allowed set instead wrongly excluded ordinary letters.
            return ANY_CHARACTER
        if state == EXPECT_COLON:
            return frozenset(": \t\n\r")
        if state == STRING_ESCAPE:
            return frozenset('"\\/bfnrtu')
        if state == STRING_UNICODE:
            return frozenset("0123456789abcdefABCDEF")
        if state == LITERAL:
            return frozenset({self.literal_target[self.literal_index]})
        if state in _NUMBER_STATES:
            return _number_allowed(state) | self._number_terminators()
        if state == VALUE:
            values = frozenset('{["tfn-0123456789')
            if not self.stack:
                if not self.started and self.forbid_leading_whitespace:
                    # Nothing produced yet: only a real value may start the
                    # document. JSON allows leading blanks; a decoder must not.
                    return values
                return values | frozenset(" \t\n\r")
            top = self.stack[-1]
            if top.kind == "object" and top.phase == "expect_key":
                # '}' closes an empty object; after a trailing comma it would be
                # illegal, which is why the closer is gated on the pair count.
                return (frozenset('"}') if not top.saw_comma else frozenset('"')) | frozenset(" \t\n\r")
            if top.kind == "array" and top.phase in ("expect_value", "after_comma"):
                # An empty array closes immediately: ']' is legal before any item.
                closer = frozenset("]") if (top.phase == "expect_value" and not top.count) else frozenset()
                return values | closer | frozenset(" \t\n\r")
            return values | frozenset(" \t\n\r")
        if state == AFTER_VALUE:
            if not self.stack:
                return frozenset(" \t\n\r")  # trailing whitespace only
            top = self.stack[-1]
            if top.phase != "expect_comma_or_end":
                return frozenset()
            # After a value inside a container, a comma may start the next pair /
            # item and the closer may end it. Omitting the comma made every
            # container hold at most one element ('[[1], [2]]' failed at its comma).
            closer = "}" if top.kind == "object" else "]"
            return frozenset(", \t\n\r" + closer)
        return frozenset()

    def step(self, char: str) -> bool:
        """Advance by one character. Returns False when the char is illegal."""
        allowed = self.allowed_characters()
        if allowed is ANY_CHARACTER:
            # A string body: everything is admissible except the JSON-forbidden
            # characters (raw control characters, bare backslash, bare quote).
            if char in STRING_FORBIDDEN:
                self.state = FAILED
                return False
        elif char not in allowed:
            self.state = FAILED
            return False
        self._advance(char)
        return True

    def feed(self, text: str) -> bool:
        """Advance over ``text``. Returns False as soon as it becomes illegal."""
        return all(self.step(char) for char in text)

    def accept(self) -> bool:
        """True when the text produced SO FAR is a complete JSON document.

        ``feed`` alone cannot decide this: nothing terminates a top-level number,
        so the end of input is the terminator and the caller must ask.

        PURE: it reports without advancing. An earlier version called
        ``_value_completed()`` here, so asking mid-generation marked the document
        finished — measured: a constrained run emitted "9", the next ``accept()``
        flipped the state to ``done``, every further token became illegal, and the
        processor gave up and let an unconstrained tail through.
        """
        if self.state == DONE:
            return True
        if self.state in _NUMBER_STATES and not self.stack and self.state in _NUMBER_TERMINAL:
            # A top-level number completes at end-of-input, but only when the
            # number itself is complete: "14e" is not, and reporting it as
            # finished let a decoder stop on an invalid document.
            return True
        return bool(self.state == AFTER_VALUE and not self.stack)

    def clone(self) -> JSONGrammar:
        """A copy that can be advanced without disturbing this one.

        Every field is copied by ``copy.copy``, so a field added to the class
        later is carried automatically. The hand-written version of this method
        listed seven of the eight fields, and the two it missed are what broke:
        a copy made inside a string dropped ``string_is_key``, and a non-default
        ``forbid_leading_whitespace`` was silently reset to ``True``.

        ``copy.copy`` is shallow, which is a full copy for the scalar fields
        (``str``/``int``/``bool`` are immutable) but not for the frame stack:
        each ``_Frame`` is mutated in place, so a shared frame would let an
        advance of the clone move the original. The stack is therefore rebuilt
        entry by entry, and ``tests/serving/test_structured_output.py`` asserts
        that no mutable field is shared with the original — that assertion, not
        this comment, is what keeps a future mutable field from being missed.

        Measured on a mid-document state: ``copy.deepcopy(self)`` costs ~12.7 us
        per clone and dominated the mask builder, which clones once per candidate
        token; this form is ~4.6 us.
        """
        clone = copy.copy(self)
        clone.stack = [copy.copy(frame) for frame in self.stack]
        return clone

    # -- transitions -------------------------------------------------------

    def _advance(self, char: str) -> None:
        state = self.state

        if state == EXPECT_COLON:
            if char == ":":
                self.stack[-1].phase = "expect_value"
                self.state = VALUE
            return

        if state == STRING:
            if char == '"':
                self.state = AFTER_VALUE if not self.stack else VALUE
                self._finish_string()
            elif char == "\\":
                self.state = STRING_ESCAPE
            return

        if state == STRING_ESCAPE:
            if char == "u":
                self.unicode_remaining = 4
                self.state = STRING_UNICODE
            else:
                self.state = STRING
            return

        if state == STRING_UNICODE:
            self.unicode_remaining -= 1
            if self.unicode_remaining == 0:
                self.state = STRING
            return

        if state == LITERAL:
            self.literal_index += 1
            if self.literal_index >= len(self.literal_target):
                self._value_completed()
            return

        if state in _NUMBER_STATES:
            self._advance_number(char)
            return

        if state == VALUE:
            self._start_value(char)
            return

        if state == AFTER_VALUE:
            self._after_value(char)
            return

    def _in_object_key_slot(self) -> bool:
        """True when the next token must be an object KEY (not a value)."""
        if not self.stack:
            return False
        top = self.stack[-1]
        return top.kind == "object" and top.phase == "expect_key"

    def _start_value(self, char: str) -> None:
        if not self.stack and not self.started and char in " \t\n\r":
            return  # leading whitespace at the very top level
        if char in " \t\n\r":
            return  # whitespace before a value or a closer
        if char in "}]" and self.stack:
            # Closing an EMPTY container (or one right after a comma, which is
            # illegal and must fail): the closer arrives while a value is still
            # expected, so it is resolved here rather than in AFTER_VALUE.
            top = self.stack[-1]
            if top.saw_comma:
                self.state = FAILED
                return
            if (char == "}" and top.kind == "object") or (char == "]" and top.kind == "array"):
                self.stack.pop()
                self._value_completed()
                return
            self.state = FAILED
            return
        self.started = True

        if char == "{":
            self.stack.append(_Frame("object", "expect_key"))
            self.state = VALUE
            return
        if char == "[":
            self.stack.append(_Frame("array", "expect_value"))
            self.state = VALUE
            return
        if char == '"':
            # Remember whether this string is an object KEY or a VALUE: the
            # closing quote resolves differently, and treating every string as a
            # value made the object's mandatory ':' illegal.
            self.string_is_key = self._in_object_key_slot()
            self.state = STRING
            return
        if char == "t":
            self._begin_literal(_TRUE)
            return
        if char == "f":
            self._begin_literal(_FALSE)
            return
        if char == "n":
            self._begin_literal(_NULL)
            return
        if char in "-0123456789":
            self._begin_number(char)
            return
        if char in " \t\n\r":
            return  # whitespace inside a container, before a value
        self.state = FAILED

    def _number_terminators(self) -> frozenset[str]:
        """Characters that may FOLLOW a finished number.

        Only legal when the number is in a terminal sub-state — a number must not
        end on a sign, a dot or an exponent marker.
        """
        if self.state not in _NUMBER_TERMINAL:
            return frozenset()
        if self.stack:
            top = self.stack[-1]
            closer = frozenset("}") if top.kind == "object" else frozenset("]")
            return closer | frozenset(", \t\n\r")
        # At the TOP level a number ends at end-of-input, which the grammar
        # cannot express as a character. Whitespace stands in for it: forbidding
        # it made the number unclosable and halved the success rate (measured).
        return frozenset(" \t\n\r")

    def _begin_number(self, char: str) -> None:
        if char == "-":
            self.state = NUM_SIGN
        elif char == "0":
            self.state = NUM_ZERO
        else:
            self.state = NUM_INT

    def _advance_number(self, char: str) -> None:
        """Step the number sub-automaton, or end the number and reprocess."""
        state = self.state
        if char in _number_allowed(state):
            if state in (NUM_ZERO, NUM_INT, NUM_FRAC, NUM_EXP_DIGITS) and char in "0123456789":
                # Stay: only a zero start has a special "cannot grow" rule.
                self.state = (
                    NUM_EXP_DIGITS
                    if state == NUM_EXP_DIGITS
                    else (NUM_INT if state in (NUM_ZERO, NUM_INT) else NUM_FRAC)
                )
                return
            if char == ".":
                self.state = NUM_DOT
                return
            if char in "eE":
                self.state = NUM_EXP
                return
            if char in "+-":
                self.state = NUM_EXP_SIGN
                return
            # A digit after '-', '.' or an exponent sign.
            if state == NUM_SIGN:
                self.state = NUM_INT if char != "0" else NUM_ZERO
                return
            if state == NUM_DOT:
                self.state = NUM_FRAC
                return
            self.state = NUM_EXP_DIGITS
            return

        # The number ends here: resolve it and reprocess the character.
        if state not in _NUMBER_TERMINAL:
            self.state = FAILED
            return
        self._value_completed()
        self._advance(char)

    def _begin_literal(self, target: str) -> None:
        self.literal_target = target
        self.literal_index = 1
        if self.literal_index >= len(target):
            self._value_completed()
        else:
            self.state = LITERAL

    def _finish_string(self) -> None:
        """A closing quote landed; resolve whether it was a key or a value."""
        if self.string_is_key and self.stack:
            top = self.stack[-1]
            top.phase = "expect_colon"
            self.state = EXPECT_COLON
            return
        self._value_completed()

    def _value_completed(self) -> None:
        if not self.stack:
            self.done = True
            self.state = DONE
            return
        top = self.stack[-1]
        top.phase = "expect_comma_or_end"
        top.count += 1
        top.saw_comma = False
        self.state = AFTER_VALUE

    def _after_value(self, char: str) -> None:
        if char in " \t\n\r":
            return
        if not self.stack:  # pragma: no cover - guarded by allowed_characters
            self.state = DONE
            return
        top = self.stack[-1]
        if char == ",":
            top.saw_comma = True
            if top.kind == "object":
                top.phase = "expect_key"
            else:
                top.phase = "after_comma"
            self.state = VALUE
            return
        if char == "}" and top.kind == "object":
            self.stack.pop()
            self._value_completed()
            return
        if char == "]" and top.kind == "array":
            self.stack.pop()
            self._value_completed()
            return
        self.state = FAILED


def schema_to_instruction(name: str, schema: dict, description: str | None = None) -> str:
    """Render a JSON Schema as an instruction the model can follow.

    Used as the *soft* half of structured output: the grammar guarantees valid
    JSON syntax, this text steers the model toward the requested SHAPE. Both are
    needed — a syntactically valid object with the wrong keys still fails the
    caller's validation.
    """
    parts = [
        f"Respond with a single JSON value only, matching this JSON Schema named {name!r}.",
        "Do not wrap it in markdown fences and do not add any prose before or after it.",
    ]
    if description:
        parts.append(description)
    parts.append("JSON Schema:")
    parts.append(json.dumps(schema, indent=2, sort_keys=True))
    return "\n".join(parts)


def validate_against_schema(value: object, schema: dict) -> list[str]:
    """Best-effort structural validation of ``value`` against ``schema``.

    Deliberately minimal and dependency-free. It checks the constraints a caller
    most often relies on and that are cheap to enforce without a schema engine:

    * structure — ``type``, ``required``, ``properties`` recursion, ``items``,
      ``additionalProperties: false``
    * values — ``enum``, ``const``
    * boundaries — ``minimum`` / ``maximum``, ``exclusiveMinimum`` /
      ``exclusiveMaximum``, ``multipleOf``
    * text — ``minLength`` / ``maxLength``, ``pattern``
    * lists — ``minItems`` / ``maxItems``, ``uniqueItems``

    A keyword outside that set is ignored rather than guessed at, and that is the
    honest limit of this function. It is NOT a licence to ignore the common ones:
    every boundary keyword above was silently ignored before, so a schema asking
    for ``{"age": {"minimum": 18}}`` reported a reply of ``{"age": 5}`` as valid.
    A caller checking our answer against its own JSON Schema would then fail at
    runtime on a response this server had already certified — which is worse than
    reporting nothing, because the report is what the caller trusted.
    ``jsonschema`` is not a project dependency, and adding it stays a separate
    decision; these keywords are cheap enough to honour directly.

    Returns a list of human-readable problems; empty means it passed.
    """
    problems: list[str] = []
    _validate(value, schema, path="$", problems=problems)
    return problems


def check_completion_against_schema(completion: str, schema: dict) -> list[str]:
    """Problems with ``completion`` as JSON matching ``schema``; empty means valid.

    The shared entry point for both OpenAI surfaces. Structured output is spelled
    differently on each (``text.format`` on ``/v1/responses``, ``response_format``
    on ``/v1/chat/completions``) but the guarantee a caller is buying is one
    guarantee, so the check has to be one implementation. It lived in the
    Responses router, and the chat route never called it — measured: the same
    non-conforming reply produced a ``WARNING`` on ``/v1/responses`` and nothing
    at all on ``/v1/chat/completions``.
    """
    try:
        value = json.loads(completion)
    except (ValueError, TypeError) as exc:
        return [f"not valid JSON: {exc}"]
    return validate_against_schema(value, schema)


def _validate_number(value: int | float, schema: dict, *, path: str, problems: list[str]) -> None:
    """Numeric boundaries: ``minimum``/``maximum`` and their exclusive forms, ``multipleOf``."""
    minimum = schema.get("minimum")
    if isinstance(minimum, (int, float)) and not isinstance(minimum, bool) and value < minimum:
        problems.append(f"{path}: {value} is less than the minimum {minimum}")
    maximum = schema.get("maximum")
    if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) and value > maximum:
        problems.append(f"{path}: {value} is greater than the maximum {maximum}")
    exclusive_minimum = schema.get("exclusiveMinimum")
    if (
        isinstance(exclusive_minimum, (int, float))
        and not isinstance(exclusive_minimum, bool)
        and value <= exclusive_minimum
    ):
        problems.append(f"{path}: {value} must be greater than {exclusive_minimum}")
    exclusive_maximum = schema.get("exclusiveMaximum")
    if (
        isinstance(exclusive_maximum, (int, float))
        and not isinstance(exclusive_maximum, bool)
        and value >= exclusive_maximum
    ):
        problems.append(f"{path}: {value} must be less than {exclusive_maximum}")
    multiple_of = schema.get("multipleOf")
    if isinstance(multiple_of, (int, float)) and not isinstance(multiple_of, bool) and multiple_of != 0:
        # ``round`` guards float division: 0.3 / 0.1 is 2.9999999999999996, which
        # would report a legitimate multiple as invalid.
        quotient = value / multiple_of
        if round(quotient, 9) % 1 != 0:
            problems.append(f"{path}: {value} is not a multiple of {multiple_of}")


def _validate(value: object, schema: dict, *, path: str, problems: list[str]) -> None:
    if not isinstance(schema, dict):
        return

    expected = schema.get("type")
    if isinstance(expected, str) and not _type_matches(value, expected):
        problems.append(f"{path}: expected {expected}, got {type(value).__name__}")
        return

    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        problems.append(f"{path}: {value!r} is not one of {schema['enum']!r}")

    if "const" in schema and value != schema["const"]:
        problems.append(f"{path}: {value!r} is not the required constant {schema['const']!r}")

    # Numeric boundaries. ``bool`` is an ``int`` in Python but not a JSON number,
    # and treating True as 1 would let a boolean satisfy "minimum: 1".
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        _validate_number(value, schema, path=path, problems=problems)

    if isinstance(value, str):
        minimum_length = schema.get("minLength")
        if isinstance(minimum_length, int) and len(value) < minimum_length:
            problems.append(f"{path}: shorter than minLength {minimum_length} (got {len(value)})")
        maximum_length = schema.get("maxLength")
        if isinstance(maximum_length, int) and len(value) > maximum_length:
            problems.append(f"{path}: longer than maxLength {maximum_length} (got {len(value)})")
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                matches = re.search(pattern, value) is not None
            except re.error:
                # An unparsable pattern is the schema author's error, not the
                # model's: reporting the reply as invalid would blame the wrong
                # side, so the constraint is skipped.
                matches = True
            if not matches:
                problems.append(f"{path}: {value!r} does not match pattern {pattern!r}")

    if isinstance(value, dict):
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        for key in schema.get("required") or []:
            if key not in value:
                problems.append(f"{path}: missing required property {key!r}")  # noqa: PERF401
        for key, sub_schema in properties.items():
            if key in value:
                _validate(value[key], sub_schema, path=f"{path}.{key}", problems=problems)
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    problems.append(f"{path}: unexpected property {key!r}")  # noqa: PERF401

    if isinstance(value, list):
        minimum_items = schema.get("minItems")
        if isinstance(minimum_items, int) and len(value) < minimum_items:
            problems.append(f"{path}: fewer than minItems {minimum_items} (got {len(value)})")
        maximum_items = schema.get("maxItems")
        if isinstance(maximum_items, int) and len(value) > maximum_items:
            problems.append(f"{path}: more than maxItems {maximum_items} (got {len(value)})")
        if schema.get("uniqueItems") is True:
            # JSON has no set type, so compare on a canonical serialisation:
            # ``[1, 1]`` and ``[{"a": 1}, {"a": 1}]`` are both duplicates.
            seen: set[str] = set()
            for index, item in enumerate(value):
                marker = json.dumps(item, sort_keys=True)
                if marker in seen:
                    problems.append(f"{path}[{index}]: duplicate item under uniqueItems")
                    break
                seen.add(marker)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate(item, item_schema, path=f"{path}[{index}]", problems=problems)


def _type_matches(value: object, expected: str) -> bool:
    # ``bool`` is a subclass of ``int`` in Python; JSON treats them as distinct,
    # so check booleans first or True would satisfy "integer".
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "null":
        return value is None
    return True  # unknown type names are not guessed at


# --- mask construction -----------------------------------------------------


def _token_is_legal(grammar: JSONGrammar, text: str) -> bool:
    """True when ``text`` can be appended to the document in full.

    The authority is the automaton itself: the token is replayed on a copy and
    accepted only if the whole of it is consumed without failing. Checking
    characters against ``allowed_characters()`` — what this module used to do —
    is wrong in both directions, because that set describes the ONE next
    character while a token may be many:

    * **false accept**: ``"} "`` starts with a legal ``}`` and then has nowhere
      to go; measured, ~10% of admitted tokens on a realistic vocabulary were
      rejected by ``step``. One of them ends the document and the processor's
      next call sees ``failed``, gives up, and stops constraining the rest of
      the run — a single bad admission costs the whole guarantee.
    * **false reject**: ``,"b"`` is a legal continuation (comma, key, colon all
      consumed in order) but its middle characters are not in the current set,
      so the mask forbade a token the grammar would have accepted.

    A cheap pre-check keeps the replay off the common path: a token whose first
    character is illegal cannot be legal, so it is skipped without a copy, and a
    token inside a string body that contains no quote or backslash is absorbed
    verbatim — no transition can fire, so the answer is known without replaying.

    A SINGLE-character token is decided by membership alone, which is exact —
    ``allowed_characters()`` is precisely the set of characters one step may
    take. That matters because it is the whole vocabulary of a character-level
    tokenizer (the only kind this repository's serving path can mask, since
    ``HFTokenizer`` exposes no ``itos`` map), so the common case stays as cheap
    as it was before the replay existed.
    """
    if len(text) == 1:
        if grammar.state == STRING:
            return text not in STRING_FORBIDDEN
        allowed = grammar.allowed_characters()
        return allowed is ANY_CHARACTER or (bool(allowed) and text in allowed)
    allowed = grammar.allowed_characters()
    if allowed is ANY_CHARACTER:
        if any(char in STRING_FORBIDDEN for char in text):
            return False
        if not any(char in '"\\' for char in text):
            return True  # absorbed into the string body; no transition can fire
    elif not allowed or text[0] not in allowed:
        return False
    probe = grammar.clone()
    return probe.feed(text)


def build_logit_mask(
    grammar: JSONGrammar,
    id_to_token: dict[int, str],
    *,
    vocab_size: int | None = None,
    eos_id: int | None = None,
) -> set[int] | None:
    """Token ids the grammar admits next, or ``None`` meaning "no constraint".

    ``None`` is returned when the mask would be empty: at least one token must
    always be allowed or the step can never be taken. An empty mask means the
    vocabulary cannot express a legal continuation (a character-level vocabulary
    with no digit, say), and the honest response is to stop constraining rather
    than to produce a token that breaks the JSON.

    ``eos_id`` is admitted whenever the grammar accepts the current text as
    complete, so generation can end cleanly instead of being forced to pad.

    Every admitted token is verified with :func:`_token_is_legal`, never by
    character membership: a token is a SEQUENCE of characters, and the set of
    legal characters is only the answer for the first one. The distinction is
    not academic — see that function for the measured 10% false-accept rate and
    the multi-character false rejects it also fixes.
    """
    allowed = grammar.allowed_characters()
    if allowed is not ANY_CHARACTER and not allowed:
        # No character at all is admissible. When the document is already
        # complete this is the DESIRED state: the only legal move is to stop, so
        # return EOS alone and generation ends on a valid document. Without EOS
        # in the vocabulary the caller cannot be forced to stop, and it falls
        # back to unconstrained (``build_logit_mask`` returns None) rather than
        # fabricating a token.
        if grammar.accept():
            return {eos_id} if eos_id is not None else None
        return set()

    size = vocab_size if vocab_size is not None else (max(id_to_token) + 1 if id_to_token else 0)
    legal = {
        token_id
        for token_id, text in id_to_token.items()
        if token_id < size and text and _token_is_legal(grammar, text)
    }

    if grammar.accept() and eos_id is not None:
        legal.add(eos_id)
    return legal or None


# --- the constrained-decoding processor ------------------------------------


class GrammarConstrainedProcessor:
    """A ``logits_processor`` that masks every token the JSON grammar refuses.

    This is the hard half of structured output. It is a callable with the shape
    ``stream_generate`` expects — ``(logits, text_so_far) -> logits`` — and it
    keeps ONE piece of state: the grammar advanced over the text produced so far.

    The grammar is a pure function of ``text_so_far``, so any prefix the loop
    hands over could be re-parsed from scratch. ``_advance_to`` does the cheap
    version of that instead: it feeds only the suffix the text has grown by, and
    starts over in the one case where the text is not an extension of what was
    consumed before (the loop only ever appends, so that path is defensive).

    Masking is expressed as ``-inf`` on illegal ids. When the vocabulary cannot
    express ANY legal continuation (no digit in a character-level vocabulary, say)
    the processor stops constraining and records ``gave_up`` instead of forcing a
    token that breaks the contract — the honest degradation, since the alternative
    is silent corruption.
    """

    def __init__(self, id_to_token: dict[int, str], *, eos_id: int | None = None, vocab_size: int | None = None):
        self._id_to_token = id_to_token
        self._eos_id = eos_id
        self._vocab_size = vocab_size
        self._grammar = JSONGrammar()
        self._consumed = ""
        # True once the grammar could not be satisfied and masking was dropped.
        self.gave_up = False

    @property
    def grammar(self) -> JSONGrammar:
        """The grammar advanced over the text produced so far."""
        return self._grammar

    def _advance_to(self, text: str) -> None:
        if text == self._consumed:
            return
        if text.startswith(self._consumed):
            suffix = text[len(self._consumed) :]
            self._grammar.feed(suffix)
        else:  # pragma: no cover - the loop only ever appends
            self._grammar = JSONGrammar()
            self._grammar.feed(text)
        self._consumed = text

    def __call__(self, logits, text_so_far: str):
        """Mask ``logits`` in place and return them."""
        import torch

        if self.gave_up:
            return logits

        self._advance_to(text_so_far)
        if self._grammar.state == FAILED:
            # The prefix already broke the grammar; nothing can be salvaged by
            # masking, so stop constraining and let the caller's validator report.
            self.gave_up = True
            return logits

        allowed = build_logit_mask(
            self._grammar,
            self._id_to_token,
            vocab_size=self._vocab_size,
            eos_id=self._eos_id,
        )
        if allowed is None:
            # The grammar is satisfiable but this vocabulary cannot express the
            # continuation. Dropping the constraint is the honest move.
            self.gave_up = True
            return logits

        mask = torch.full_like(logits, float("-inf"))
        if allowed:
            indices = torch.tensor(sorted(allowed), dtype=torch.long, device=logits.device)
            mask[indices] = 0.0
        else:
            # No admissible token at all (e.g. the document is complete and there
            # is no EOS id to stop on). Leaving every logit at -inf would make
            # sampling NaN, so fall back to unconstrained rather than emit junk.
            self.gave_up = True
            return logits
        return logits + mask

    def is_complete(self, text: str) -> bool:
        """True when ``text`` is already a complete JSON document."""
        self._advance_to(text)
        return self._grammar.accept()


# --- request-shape adapters ------------------------------------------------
#
# The two OpenAI surfaces spell structured output differently:
#   * chat:      {"type": "json_schema", "json_schema": {"name", "schema", ...}}
#   * responses: {"format": {"type": "json_schema", "name", "schema", ...}}
# Both mean the same thing, so they are lowered to ONE spec here and the routes
# share the grammar, the processor and the prompting.


def build_processor_for_mode(
    mode: str,
    *,
    id_to_token: dict[int, str],
    eos_id: int | None,
    vocab_size: int | None,
) -> GrammarConstrainedProcessor | None:
    """A processor for ``mode`` (``"text"`` / ``"json_object"`` / ``"json_schema"``).

    ``None`` means "do not constrain": plain text, or no vocabulary mapping to
    mask against. The schema is NOT a parameter because the grammar enforces JSON
    SYNTAX only — structural constraints are the follow-up described in ADR-017,
    and the schema is checked after generation instead.
    """
    if mode == "text" or not id_to_token:
        return None
    return GrammarConstrainedProcessor(id_to_token, eos_id=eos_id, vocab_size=vocab_size)


def instruction_for_mode(
    mode: str, *, name: str | None, schema: dict | None, description: str | None = None
) -> str | None:
    """The prompt text that steers the model toward ``mode``, or None for text."""
    if mode == "text":
        return None
    if mode == "json_schema" and schema is not None:
        return schema_to_instruction(name or "response", schema, description)
    return (
        "Respond with a single JSON value only. Do not wrap it in markdown fences and do "
        "not add any prose before or after it."
    )
