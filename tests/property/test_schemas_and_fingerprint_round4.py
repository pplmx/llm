"""Property tests for the OpenAI ``max_completion_tokens`` spelling and fingerprint stability.

Bugs:

* commit ``94ba8786`` — OpenAI deprecated ``max_tokens`` in favour of
  ``max_completion_tokens``. With only the old name declared and
  ``extra="ignore"``, a modern client's field was dropped and the request ran
  with the default 50: a client asking for 8 tokens got 50.
* commit ``15ce11af`` — ``_stable_callable_descriptor`` fell back to ``repr()``
  for non-named normalizer callables, embedding the heap address in the source
  fingerprint. Byte-identical pipelines then got different DVC version keys and
  spurious checkpoint-resume "fingerprint mismatch" failures.
"""

from __future__ import annotations

import functools
import re
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.data.sources import _stable_callable_descriptor
from llm.serving.schemas import ChatCompletionRequest, ChatMessage


def _request(**kwargs: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="llm",
        messages=[ChatMessage(role="user", content="hi")],
        **kwargs,
    )


@settings(max_examples=60, deadline=None)
@given(
    max_tokens=st.one_of(st.none(), st.integers(min_value=1, max_value=4096)),
    max_completion_tokens=st.one_of(st.none(), st.integers(min_value=1, max_value=4096)),
)
def test_the_new_spelling_wins_and_is_never_dropped(max_tokens: int | None, max_completion_tokens: int | None) -> None:
    """Modern clients send only the new name; it must reach the sampler."""
    kwargs: dict[str, Any] = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if max_completion_tokens is not None:
        kwargs["max_completion_tokens"] = max_completion_tokens
    request = _request(**kwargs)
    expected = (
        max_completion_tokens if max_completion_tokens is not None else (max_tokens if max_tokens is not None else 50)
    )
    assert request.max_tokens == expected


@settings(max_examples=20, deadline=None)
@given(value=st.integers(min_value=-5, max_value=0))
def test_both_spellings_share_the_same_bounds(value: int) -> None:
    if value <= 0:
        with pytest.raises(ValueError, match=r"max_tokens|max_completion_tokens|greater than"):
            _request(max_completion_tokens=value)


def _plain(value: int) -> int:
    return value


class _Callable:
    def __call__(self, value: int) -> int:
        return value


@settings(max_examples=40, deadline=None)
@given(st.integers(), st.text(max_size=6))
def test_the_descriptor_is_stable_and_address_free(number: int, text: str) -> None:
    """A descriptor built twice must be identical and must not leak a heap address."""
    callables = [
        _plain,
        functools.partial(_plain, number),
        functools.partial(_plain, number, extra=text),
        _Callable(),
    ]
    for callable_ in callables:
        first = _stable_callable_descriptor(callable_)
        second = _stable_callable_descriptor(callable_)
        assert first == second, f"non-deterministic descriptor for {callable_!r}: {first!r} vs {second!r}"
        assert not re.search(r"0x[0-9a-fA-F]{6,}", first), f"descriptor leaked a heap address: {first!r}"


@settings(max_examples=30, deadline=None)
@given(st.integers(), st.integers())
def test_partials_with_different_arguments_have_different_descriptors(first_arg: int, second_arg: int) -> None:
    if first_arg == second_arg:
        return
    assert _stable_callable_descriptor(functools.partial(_plain, first_arg)) != _stable_callable_descriptor(
        functools.partial(_plain, second_arg)
    )
