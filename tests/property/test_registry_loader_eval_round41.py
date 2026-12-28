"""Property tests for plugin registry loading, LMTask batch guards and hf_loader leftover checks.

Bugs (all ``example-guard`` records converted in round 41):

* ``352217a0`` — ``load_entry_point_registry`` registered any entry-point value
  without checking ``callable``, so a string/module entry point registered and
  only blew up at first use. Non-callable factories are now rejected with a log.
* ``a8355841`` — ``load_entry_point_registry(overwrite=True)`` skipped the
  existence guard and then called ``Registry.register``, which raised on the
  duplicate, so overwrite could never actually replace anything. It now uses
  ``Registry.replace``.
* ``d7dabcb3`` — a plugin colliding with a built-in name was silently skipped
  by the default ``overwrite=False`` path. A warning is now logged naming the
  skipped entry point.
* ``a4094a66`` — ``LMTask(batch_size=0/negative)`` died with a cryptic
  ``range()`` error or behaved like 1. Construction now rejects non-positive
  batch sizes.
* ``bc9301bd`` — ``from_pretrained`` dropped unexpected checkpoint tensors with
  a warning only. Any unexpected (non-nonpersistent-buffer) key now raises.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n=st.integers(min_value=1, max_value=4))
def test_registry_loader_rejects_non_callable_entry_points(n: int, caplog) -> None:
    """A non-callable entry-point value must not register and must log an error."""
    from llm.runtime.plugins import load_entry_point_registry
    from llm.runtime.registry import Registry

    registry: Registry[str] = Registry("test")
    eps = []
    for i in range(n):
        ep = MagicMock()
        ep.name = f"bad{i}"
        ep.load.return_value = "not-a-callable"
        eps.append(ep)

    with caplog.at_level(logging.ERROR, logger="llm.runtime.plugins"):
        loaded = load_entry_point_registry("llm.test_group", registry) if False else None
    # Use explicit patch (caplog fixture scoping handled by Hypothesis suppress).
    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=eps):
        loaded = load_entry_point_registry("llm.test_group", registry)

    assert loaded == []
    assert registry.names() == []
    assert any("not callable" in r.getMessage() for r in caplog.records)


@settings(max_examples=6, deadline=None)
@given(n=st.integers(min_value=1, max_value=3))
def test_registry_loader_overwrite_replaces_existing(n: int) -> None:
    """overwrite=True must replace a built-in instead of raising on duplicate."""
    from llm.runtime.plugins import load_entry_point_registry
    from llm.runtime.registry import Registry

    registry: Registry[str] = Registry("test")
    registry.register("builtin", lambda: "builtin-v1")

    eps = []
    for i in range(n):
        ep = MagicMock()
        ep.name = f"plugin{i}"
        ep.load.return_value = lambda i=i: f"plugin-{i}"
        eps.append(ep)
    # Also overwrite the builtin name itself.
    ep_builtin = MagicMock()
    ep_builtin.name = "builtin"
    ep_builtin.load.return_value = lambda: "builtin-v2"
    eps.append(ep_builtin)

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=eps):
        loaded = load_entry_point_registry("llm.test_group", registry, overwrite=True)

    assert registry.get("builtin")() == "builtin-v2"
    assert set(loaded) == {f"plugin{i}" for i in range(n)} | {"builtin"}


@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(name=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=8))
def test_registry_loader_warns_on_builtin_collision(name: str, caplog) -> None:
    """A colliding plugin is skipped and a warning names it."""
    from llm.runtime.plugins import load_entry_point_registry
    from llm.runtime.registry import Registry

    registry: Registry[str] = Registry("test")
    registry.register(name, lambda: "builtin")

    ep = MagicMock()
    ep.name = name
    ep.load.return_value = lambda: "plugin"

    with (
        caplog.at_level(logging.WARNING, logger="llm.runtime.plugins"),
        patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]),
    ):
        loaded = load_entry_point_registry("llm.test_group", registry)

    assert loaded == []
    assert registry.get(name)() == "builtin"
    assert any(name in r.getMessage() for r in caplog.records)


@settings(max_examples=8, deadline=None)
@given(batch_size=st.integers(min_value=-4, max_value=0))
def test_lm_task_rejects_nonpositive_batch_size(batch_size: int) -> None:
    """LMTask must fail fast on a non-positive batch_size at construction."""
    from llm.evaluation.eval_tasks.lm_task import LMTask

    with pytest.raises(ValueError, match="batch_size"):
        LMTask(dataset_path="/unused", batch_size=batch_size)


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(extra=st.sampled_from(["model.bogus.extra.weight", "transformer_blocks.99.weight"]))
def test_from_pretrained_rejects_unexpected_extra_keys(tmp_path, extra: str) -> None:
    """Unexpected checkpoint keys must raise instead of being dropped silently."""
    from safetensors.torch import load_file, save_file

    from llm.compat.hf_loader import from_pretrained
    from llm.compat.hf_publisher import save_pretrained
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    torch.manual_seed(0)
    model = DecoderModel(
        **decoder_model_kwargs(
            vocab_size=32,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            intermediate_size=32,
            max_seq_len=32,
            attn_impl="mha",
            mlp_impl="mlp",
        )
    )
    save_pretrained(model, tmp_path)
    weights_path = tmp_path / "model.safetensors"
    if not weights_path.exists():
        pytest.skip("safetensors not available")
    state_dict = dict(load_file(str(weights_path)))
    state_dict[extra] = torch.zeros(4, 4)
    save_file(state_dict, str(weights_path))

    with pytest.raises(ValueError, match="does not cover"):
        from_pretrained(str(tmp_path), device="cpu", dtype=torch.float32)
