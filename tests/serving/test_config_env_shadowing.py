"""A YAML ``null`` must not silently override an environment variable.

``ServingConfig`` reads every field from ``LLM_SERVING_<NAME>``, but a YAML key
set to ``null`` wins over it — and ``null`` is a legitimate value for the shipped
demo configs, which disable optional features that way. So the file that looks
like it configures the server can quietly turn an auth key off that the operator
believes they set. The code logs instead of raising, and this suite pins both
halves: the override happens, and the operator is told.
"""

from __future__ import annotations

import logging

import pytest

from llm.serving.config import _SHADOW_SENSITIVE_FIELDS, ServingConfig


@pytest.mark.parametrize("field", sorted(_SHADOW_SENSITIVE_FIELDS))
def test_a_yaml_null_shadows_the_env_var_and_says_so(tmp_path, monkeypatch, caplog, field):
    """The override is real, and a warning names the field and the variable."""
    env_name = f"LLM_SERVING_{field.upper()}"
    monkeypatch.setenv(env_name, "value-from-env")
    path = tmp_path / "serve.yaml"
    path.write_text(f"{field}: null\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="llm.serving.config"):
        config = ServingConfig.from_yaml(path)

    # The YAML really does win -- that is the behaviour being protected.
    assert getattr(config, field) is None, f"{field} kept the env value, so the warning is wrong"
    messages = [record.getMessage() for record in caplog.records]
    assert any("OVERRIDES" in m and env_name in m for m in messages), messages


def test_a_non_sensitive_null_does_not_warn(tmp_path, monkeypatch, caplog):
    """Only the fields where a silent override changes behaviour are reported."""
    monkeypatch.setenv("LLM_SERVING_NUM_KV_HEADS", "0.9")
    path = tmp_path / "serve.yaml"
    path.write_text("num_kv_heads: null\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="llm.serving.config"):
        ServingConfig.from_yaml(path)

    assert not [r for r in caplog.records if "OVERRIDES" in r.getMessage()]


def test_a_yaml_value_wins_without_a_shadowing_warning(tmp_path, monkeypatch, caplog):
    """A concrete YAML value is a deliberate setting, not an accidental shadow."""
    monkeypatch.setenv("LLM_SERVING_API_KEY", "from-env")
    path = tmp_path / "serve.yaml"
    path.write_text("api_key: from-yaml\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="llm.serving.config"):
        config = ServingConfig.from_yaml(path)

    assert config.api_key == "from-yaml"
    assert not [r for r in caplog.records if "OVERRIDES" in r.getMessage()]


def test_the_sensitive_set_stays_the_ones_that_change_behaviour():
    """A silent override on any of these changes what the server does, not how it looks."""
    assert {"api_key", "model_path", "peft_adapter_path", "tokenizer_path"} == _SHADOW_SENSITIVE_FIELDS
