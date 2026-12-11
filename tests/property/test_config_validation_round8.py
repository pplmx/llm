"""Property tests for config/schema validation added in round 8's fix commits.

Bugs:

* ``3ee67968`` — ``ServingConfig`` numeric knobs had no bounds: 0 concurrency
  builds ``asyncio.Semaphore(0)`` (every request blocks then 504s), a
  non-positive timeout times out instantly, and ``max_blocks`` / ``block_size``
  feed block arithmetic that divides by ``block_size``.
* ``6a8fdd54`` — ``MultiLatentAttention`` stored any ``num_kv_heads`` but its
  placeholder path has no ``repeat_kv``; a grouped value booted fine and then
  failed on the first cached token with an ``IndexError`` from ``KVCache``.
* ``dacf458f`` — only ``attn_impl`` was validated at config load; a typo in
  ``norm_impl`` / ``mlp_impl`` survived startup and failed deep in
  ``DecoderModel`` construction.
* ``3725d593`` — the documented four-stop-sequence cap was not enforced.
* ``07e41590`` — unknown YAML keys were silently ignored (``extra="ignore"`` is
  needed for unrelated ``LLM_*`` env vars, not for a config file): a typo like
  ``training.epoch`` left the default in place and the run looked configured.
"""

from __future__ import annotations

import pathlib

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from llm.core.attn.mla import MultiLatentAttention
from llm.core.registry import MLP_REGISTRY, NORM_REGISTRY
from llm.models.config import ModelConfig
from llm.serving.config import ServingConfig
from llm.serving.schemas import MAX_STOP_LEN, MAX_STOP_STRINGS, _validate_stop
from llm.training.core.config import Config, _reject_unknown_config_keys

_SERVING_BOUNDS = st.sampled_from(
    [
        ("max_concurrent_requests", 0, 1),
        ("max_concurrent_requests", -2, 3),
        ("request_timeout", 0.0, 0.5),
        ("request_timeout", -1.0, 2.0),
        ("max_blocks", 0, 4),
        ("block_size", 0, 8),
        ("max_prefixes", 0, 2),
    ]
)


@settings(max_examples=30, deadline=None)
@given(case=_SERVING_BOUNDS)
def test_serving_numeric_knobs_are_bounded(case: tuple[str, object, object]) -> None:
    field, invalid, valid = case
    with pytest.raises(ValidationError):
        ServingConfig(**{field: invalid})
    assert getattr(ServingConfig(**{field: valid}), field) == valid


@settings(max_examples=30, deadline=None)
@given(num_heads=st.sampled_from([1, 2, 4]), num_kv_heads=st.integers(min_value=1, max_value=6))
def test_mla_refuses_kv_heads_it_cannot_implement(num_heads: int, num_kv_heads: int) -> None:
    if num_kv_heads == num_heads:
        attention = MultiLatentAttention(8, num_heads=num_heads, num_kv_heads=num_kv_heads, include_norm_residual=False)
        assert attention is not None
    else:
        with pytest.raises(ValueError, match=r"num_kv_heads|grouped|GQA"):
            MultiLatentAttention(8, num_heads=num_heads, num_kv_heads=num_kv_heads, include_norm_residual=False)
    MultiLatentAttention(8, num_heads=num_heads, num_kv_heads=None, include_norm_residual=False)


@settings(max_examples=20, deadline=None)
@given(field=st.sampled_from(["norm_impl", "mlp_impl"]))
def test_registry_backed_model_config_keys_are_validated(field: str) -> None:
    with pytest.raises(ValueError, match="Unknown"):
        ModelConfig(**{field: "definitely_not_a_registry_name"})

    ModelConfig(norm_impl="layer_norm", mlp_impl="mlp")
    assert "rms_norm" in NORM_REGISTRY.names()
    assert "mlp" in MLP_REGISTRY.names()


@settings(max_examples=20, deadline=None)
@given(
    section=st.sampled_from(["", "training.", "model."]),
    key=st.sampled_from(["bogus_key", "hidden_dim", "epoch"]),
)
def test_unknown_yaml_keys_are_rejected_with_context(section: str, key: str) -> None:
    if section == "":
        mapping: dict[str, object] = {key: 1}
    else:
        mapping = {section.rstrip("."): {key: 1}}
    with pytest.raises(ValueError, match="unknown key"):
        _reject_unknown_config_keys(mapping, pathlib.Path("configs/example.yaml"))

    _reject_unknown_config_keys({"model": {"hidden_size": 8}, "training": {"lr": 0.1}}, pathlib.Path("ok.yaml"))


def test_unrelated_environment_variables_do_not_break_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The YAML strictness must not leak into the BaseSettings env path."""
    monkeypatch.setenv("LLM_TOTALLY_UNRELATED_VARIABLE", "1")
    assert Config() is not None


@settings(max_examples=30, deadline=None)
@given(stops=st.lists(st.text(alphabet="abcXYZ: ", min_size=1, max_size=8), min_size=0, max_size=MAX_STOP_STRINGS))
def test_up_to_four_stop_sequences_are_allowed(stops: list[str]) -> None:
    assert _validate_stop(stops) == stops
    single = "Human:"
    assert _validate_stop(single) == single


@settings(max_examples=10, deadline=None)
@given(extra=st.integers(min_value=1, max_value=3))
def test_more_than_four_stop_sequences_are_refused(extra: int) -> None:
    stops = [f"stop{i}" for i in range(MAX_STOP_STRINGS + extra)]
    with pytest.raises(ValueError, match="at most 4"):
        _validate_stop(stops)


def test_a_stop_string_longer_than_the_cap_is_refused() -> None:
    with pytest.raises(ValueError, match="at most"):
        _validate_stop("x" * (MAX_STOP_LEN + 1))
