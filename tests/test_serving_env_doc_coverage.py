"""Every `ServingConfig` field must be reachable as a documented env var.

`ServingConfig` uses `env_prefix="LLM_SERVING_"`, so every field is settable by
environment without any per-field wiring — which means a new field silently
gains a public knob that no document mentions. Three did: `compile_mode`,
`use_rope` and `use_alibi` were added together with their behaviour and their
tests, and none of them appeared in the CLI reference until a sweep found the
gap. A knob nobody can discover is not a knob.

The check is mechanical so the next field cannot repeat it.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from llm.serving.config import ServingConfig

pytestmark = pytest.mark.quick

CLI_REFERENCE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "reference" / "cli.md"

#: Fields whose environment form is deliberately not documented.
#:
#: A short list is legitimate — an internal field should not be advertised. It is
#: explicit rather than implicit so adding to it is a decision someone made, not
#: something that happens by forgetting.
UNDOCUMENTED_BY_DESIGN: set[str] = set()


def _documented_env_vars() -> set[str]:
    text = CLI_REFERENCE.read_text(encoding="utf-8")
    return set(re.findall(r"`(LLM_SERVING_[A-Z0-9_]+)`", text))


def test_every_setting_has_a_documented_env_var():
    documented = _documented_env_vars()
    assert documented, "no LLM_SERVING_* names found in the CLI reference; the scan is broken"

    missing = sorted(
        name
        for name in ServingConfig.model_fields
        if name not in UNDOCUMENTED_BY_DESIGN and f"LLM_SERVING_{name.upper()}" not in documented
    )

    assert not missing, (
        f"these ServingConfig fields are settable by environment but absent from docs/reference/cli.md: {missing}"
    )


def test_the_documented_names_are_real_fields():
    """The other direction: the doc must not name a knob that no longer exists."""
    fields = {f"LLM_SERVING_{name.upper()}" for name in ServingConfig.model_fields}
    # `LLM_SERVING_RELOAD` is read by the CLI wrapper, not by ServingConfig.
    extra_allowed = {"LLM_SERVING_RELOAD"}

    unknown = sorted(_documented_env_vars() - fields - extra_allowed)

    assert not unknown, f"docs/reference/cli.md documents env vars with no backing field: {unknown}"


@pytest.mark.parametrize(
    ("env", "attribute", "expected"),
    [
        ({"LLM_SERVING_COMPILE_MODE": "reduce-overhead"}, "compile_mode", "reduce-overhead"),
        ({"LLM_SERVING_USE_ROPE": "true"}, "use_rope", True),
        # rope_theta requires use_rope: a dangling theta is refused at config
        # time, so the documented pair has to be set together.
        ({"LLM_SERVING_USE_ROPE": "true", "LLM_SERVING_ROPE_THETA": "123456"}, "rope_theta", 123456.0),
        ({"LLM_SERVING_USE_ALIBI": "true"}, "use_alibi", True),
    ],
)
def test_the_documented_env_vars_actually_set_their_field(monkeypatch, env, attribute, expected):
    """A documented name that does not work is worse than an undocumented one."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert getattr(ServingConfig(), attribute) == expected


@pytest.mark.parametrize("mode", ["default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"])
def test_every_documented_compile_mode_round_trips_through_the_env(monkeypatch, mode):
    """Every mode the docs list must be settable through ``LLM_SERVING_COMPILE_MODE``.

    The field became a Literal over the five names torch accepts, and the two
    guides now list all five, but this file's round-trip check still exercised
    only ``reduce-overhead`` -- so ``lite`` and ``max-autotune-no-cudagraphs``,
    the two values the docs gained in this change, were never shown to work
    through the environment they are documented for.
    """
    from llm.serving.config import ServingConfig

    monkeypatch.setenv("LLM_SERVING_COMPILE_MODE", mode)

    assert ServingConfig().compile_mode == mode


def test_an_undocumented_compile_mode_is_refused_by_the_env(monkeypatch):
    """A typo'd env value must fail at config load, not at torch.compile."""
    import pydantic

    from llm.serving.config import ServingConfig

    monkeypatch.setenv("LLM_SERVING_COMPILE_MODE", "bogus-mode")

    with pytest.raises(pydantic.ValidationError):
        ServingConfig()
