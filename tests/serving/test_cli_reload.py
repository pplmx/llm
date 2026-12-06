"""``LLM_SERVING_RELOAD`` parsing.

The variable decides whether uvicorn runs its file-watcher, which conflicts with
this package's app import path — so it is an explicit dev-only opt-in and must
stay OFF unless a caller spells one of the accepted truthy values. Nothing tested
it: the predicate was inline inside ``main()``, where the only way to reach it was
to start a server.
"""

from __future__ import annotations

import pytest

from llm.serving.cli import _reload_enabled


@pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", "Yes", " 1 ".strip()])
def test_the_accepted_spellings_enable_reload(monkeypatch, value):
    monkeypatch.setenv("LLM_SERVING_RELOAD", value)

    assert _reload_enabled() is True


@pytest.mark.parametrize("value", ["", "0", "no", "false", "off", "enabled", "2"])
def test_anything_else_leaves_reload_off(monkeypatch, value):
    """Only the documented spellings opt in; a near-miss must not.

    ``off``, ``false`` and ``enabled`` are what a caller is most likely to type
    when they mean the opposite, and none of them may silently turn the watcher
    on in a production process.
    """
    monkeypatch.setenv("LLM_SERVING_RELOAD", value)

    assert _reload_enabled() is False


def test_absent_means_off(monkeypatch):
    """The default must be off: the watcher is a development-only path."""
    monkeypatch.delenv("LLM_SERVING_RELOAD", raising=False)

    assert _reload_enabled() is False
