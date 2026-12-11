"""Property tests for the refusal of unsupported chat-completion parameters.

Bug (guard ``seed-one-refused``, commit from the audit series): the validator
shared one ``value != 1`` predicate across ``n`` and ``seed``. ``n=1`` is what
the server already does, so accepting it is correct; ``seed`` has no such
neutral value, so ``seed=1`` was silently accepted (200) while ``seed=2`` was
refused (422) — the same field treated differently according to its number.

The property: every integer seed is an unsupported request, so every one of them
must be refused with a message naming the field.
"""

from __future__ import annotations

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from llm.serving.schemas import ChatCompletionRequest, ChatMessage


def _request(**kwargs: object) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="llm",
        messages=[ChatMessage(role="user", content="hello")],
        **kwargs,  # type: ignore[arg-type]
    )


#: ``seed=1`` was the value the old shared ``value != 1`` predicate let through,
#: so a wide uniform range would almost never hit it. Draw the boundary values
#: explicitly and keep the wide range for the rest.
_SEEDS = st.one_of(
    st.sampled_from([0, 1, 2, -1, 2**40, -(2**40)]),
    st.integers(min_value=-(2**40), max_value=2**40),
)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(seed=_SEEDS)
@example(seed=1)
def test_every_integer_seed_is_refused(seed: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        _request(seed=seed)


@settings(max_examples=20, deadline=None)
@given(st.integers(min_value=2, max_value=64))
def test_multiple_completions_n_is_refused_except_the_neutral_one(n: int) -> None:
    with pytest.raises(ValueError, match="n"):
        _request(n=n)


def test_n_equals_one_stays_accepted() -> None:
    """``n=1`` is exactly what the server does; refusing it would break clients."""
    assert _request(n=1).n == 1


def test_tools_are_refused() -> None:
    with pytest.raises(ValueError, match="tools"):
        _request(tools=[{"type": "function", "function": {"name": "f"}}])
