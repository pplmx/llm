"""Property tests for the JSON Schema boundary keywords.

Bug (guard ``schema-boundary-keywords``, commit ``323e97d4``): the schema
checker enforced the structural keywords but silently ignored every numeric and
string boundary — ``minimum``, ``maximum``, the exclusive forms, ``multipleOf``,
``minLength``, ``pattern``, ``minItems`` and friends. A schema asking for
``{"age": {"type": "integer", "minimum": 18}}`` reported the reply
``{"age": 5}`` as valid, so the server certified a response the caller's own
JSON Schema rejects.

The property is an independent oracle: for arbitrary generated boundary
schemas, validation must succeed exactly when every stated boundary is
respected, with inclusive boundaries inclusive and boolean ``True`` never
standing in for the number 1.
"""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.serving.json_grammar import validate_against_schema

_MULTIPLE_OF = st.sampled_from([1, 2, 3, 5, 0.5, 0.25, 0.1])


@st.composite
def _bounded_schema_and_value(draw: st.DrawFn) -> tuple[dict[str, Any], int]:
    schema: dict[str, Any] = {"type": draw(st.sampled_from(["integer", "number"]))}
    for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if draw(st.booleans()):
            schema[keyword] = draw(st.integers(min_value=-50, max_value=50))
    if draw(st.booleans()):
        schema["multipleOf"] = draw(_MULTIPLE_OF)
    value = draw(st.integers(min_value=-120, max_value=120))
    return schema, value


def _expected_valid(value: int, schema: dict[str, Any]) -> bool:
    """The oracle: every boundary the schema states must hold for the value."""
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    exclusive_minimum = schema.get("exclusiveMinimum")
    exclusive_maximum = schema.get("exclusiveMaximum")
    multiple_of = schema.get("multipleOf")
    return not (
        (minimum is not None and value < minimum)
        or (maximum is not None and value > maximum)
        or (exclusive_minimum is not None and value <= exclusive_minimum)
        or (exclusive_maximum is not None and value >= exclusive_maximum)
        or (multiple_of is not None and round(value / multiple_of, 9) % 1 != 0)
    )


@settings(max_examples=120, deadline=None)
@given(_bounded_schema_and_value())
def test_boundary_keywords_accept_exactly_the_values_the_schema_allows(pair: tuple[dict[str, Any], int]) -> None:
    schema, value = pair
    problems = validate_against_schema(value, schema)
    if _expected_valid(value, schema):
        assert problems == [], f"{value} was rejected against {schema}: {problems}"
    else:
        assert problems, f"{value} was accepted against {schema}"
        assert any("$" in problem for problem in problems), f"problems must name the JSON path: {problems}"


@settings(max_examples=40, deadline=None)
@given(st.booleans(), st.integers(min_value=-20, max_value=20))
def test_a_boolean_never_satisfies_a_numeric_boundary(bool_value: bool, bound: int) -> None:
    """``True`` is an ``int`` in Python but not a JSON number.

    Before the fix the number validator treated booleans as numbers, so a
    boolean reply could pass ``minimum``/``maximum`` checks.
    """
    schema = {"type": "integer", "minimum": bound, "maximum": bound}
    problems = validate_against_schema(bool_value, schema)
    assert problems, f"boolean {bool_value!r} was accepted as an integer against {schema}"


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=-20, max_value=20))
def test_inclusive_boundaries_stay_inclusive(bound: int) -> None:
    """A checker that fires on legal values is the same failure as no checker."""
    assert validate_against_schema(bound, {"type": "integer", "minimum": bound, "maximum": bound}) == []


def test_multiple_of_tolerates_float_representation() -> None:
    """``0.3 / 0.1`` is ``2.9999999999999996``; a legitimate multiple must pass."""
    assert validate_against_schema(0.3, {"type": "number", "multipleOf": 0.1}) == []
    assert validate_against_schema(0.31, {"type": "number", "multipleOf": 0.1}) != []
