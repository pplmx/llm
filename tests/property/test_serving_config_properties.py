"""Property tests for serving config validation and env-shadow warnings.

Bugs (guards ``compile-mode-validated`` and ``yaml-null-shadows-env-warns``,
commits ``7ec10ccd`` and the YAML-null fix): ``compile_mode`` was a bare ``str``,
so ``ServingConfig(compile_mode="bogus-mode")`` was accepted and the failure
surfaced later at ``torch.compile`` with PyTorch's own message. Independently, a
YAML ``api_key: null`` is an EXPLICIT value that wins over
``LLM_SERVING_API_KEY`` under pydantic-settings — an operator who exported a key
got an unauthenticated server and no warning.

The properties: the config accepts exactly torch's five modes and refuses
everything else, and a null YAML value warns exactly for the fields whose env
var it would silently override.
"""

from __future__ import annotations

import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.serving.config import _SHADOW_SENSITIVE_FIELDS, ServingConfig, _warn_on_shadowed_env_vars

_TORCH_MODES = ("default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")


@settings(max_examples=80, deadline=None)
@given(st.one_of(st.sampled_from(_TORCH_MODES), st.text(min_size=1, max_size=16)))
def test_compile_mode_accepts_exactly_torchs_modes(value: str) -> None:
    if value in _TORCH_MODES:
        assert ServingConfig(compile_mode=value).compile_mode == value
        return
    with pytest.raises(ValueError, match="Input should be"):
        ServingConfig(compile_mode=value)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    field=st.sampled_from(sorted(_SHADOW_SENSITIVE_FIELDS)),
    env_value=st.text(alphabet="abc123-_", min_size=1, max_size=12),
)
def test_a_null_yaml_value_warns_for_every_sensitive_field(
    field: str, env_value: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()
    monkeypatch.setenv(f"LLM_SERVING_{field.upper()}", env_value)
    with caplog.at_level(logging.WARNING):
        _warn_on_shadowed_env_vars({field: None})
    records = [record for record in caplog.records if getattr(record, "event", None) == "config_env_shadowed"]
    assert len(records) == 1, f"a null {field!r} with its env var set produced {len(records)} warnings"
    assert records[0].field == field
    assert records[0].env_var == f"LLM_SERVING_{field.upper()}"


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(field=st.sampled_from(sorted(_SHADOW_SENSITIVE_FIELDS)))
def test_no_warning_when_the_yaml_value_is_explicit_or_the_env_var_absent(
    field: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.clear()
    monkeypatch.setenv(f"LLM_SERVING_{field.upper()}", "configured")
    with caplog.at_level(logging.WARNING):
        _warn_on_shadowed_env_vars({field: "explicit-value"})
    monkeypatch.delenv(f"LLM_SERVING_{field.upper()}")
    with caplog.at_level(logging.WARNING):
        _warn_on_shadowed_env_vars({field: None})
    assert not [record for record in caplog.records if getattr(record, "event", None) == "config_env_shadowed"]


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(field=st.sampled_from(["host", "port", "log_level"]))
def test_a_non_sensitive_field_never_warns(
    field: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only fields an operator is expected to supply from the environment warn."""
    caplog.clear()
    monkeypatch.setenv(f"LLM_SERVING_{field.upper()}", "value")
    with caplog.at_level(logging.WARNING):
        _warn_on_shadowed_env_vars({field: None})
    assert not [record for record in caplog.records if getattr(record, "event", None) == "config_env_shadowed"]
