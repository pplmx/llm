"""Property tests for plugin isolation, builtins bootstrap race, DVC degradation and checkpoint config checks.

Bugs (all ``example-guard`` records converted in round 43):

* ``d1edc63f`` — plugin entry-point loading was all-or-nothing: one plugin
  whose import failed aborted the whole loop. Registry and hook loaders now
  isolate per-plugin failures and still load healthy plugins.
* ``df46eabd`` — ``ensure_builtins_registered`` used a bare check-then-act flag,
  so two cold-start threads both loaded entry points and the second
  ``Registry.register("decoder", ...)`` raised. A double-checked lock now
  serializes the cold start.
* ``c52ef51e`` — ``init_dvc`` shelled out even when the DVC CLI was missing,
  raising FileNotFoundError. It now degrades to a logged no-op returning False.
* ``469fcf5d`` — resume ignored the stored ``model_config``; a changed
  architecture field between runs silently resumed with mismatched weights.
  ``load_checkpoint`` now compares architecture-defining fields and raises.
* ``9d894624`` — a state-dict size/key mismatch during resume was swallowed as
  "Starting from scratch", discarding all prior state. Structural mismatches
  now raise a clear error.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=6, deadline=None)
@given(n_broken=st.integers(min_value=1, max_value=2))
def test_plugin_loader_isolates_broken_plugins(n_broken: int) -> None:
    """One failing plugin import must not abort the healthy ones."""
    from llm.runtime.plugins import load_entry_point_registry
    from llm.runtime.registry import Registry

    registry: Registry[str] = Registry("test")
    eps = []
    for i in range(n_broken):
        broken = MagicMock()
        broken.name = f"zzz_broken{i}"
        broken.load.side_effect = ImportError("broken module")
        eps.append(broken)
    healthy = MagicMock()
    healthy.name = "healthy"
    healthy.load.return_value = lambda: "healthy-factory"
    eps.append(healthy)

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=eps):
        loaded = load_entry_point_registry("llm.test_group", registry)

    assert loaded == ["healthy"]
    assert registry.get("healthy")() == "healthy-factory"
    assert "zzz_broken0" not in registry


@settings(max_examples=4, deadline=None)
@given(n_threads=st.integers(min_value=2, max_value=3))
def test_builtins_bootstrap_cold_start_race_is_safe(n_threads: int) -> None:
    """Concurrent cold-start calls to ensure_builtins_registered must succeed."""
    import threading
    import time
    from unittest.mock import patch

    import llm.runtime.bootstrap as boot
    from llm.runtime.model_factory import MODEL_REGISTRY

    assert isinstance(boot._registration_lock, threading.Lock)
    MODEL_REGISTRY.reset_for_testing()
    boot._builtins_registered = False
    barrier = threading.Barrier(n_threads + 1)
    results: list[BaseException | bool] = []

    def slow_load(*_a, **_k):
        time.sleep(0.15)
        return []

    # Make the register step slow too, so without the lock every cold-start
    # thread passes the names() check before the first one registers.
    real_register = MODEL_REGISTRY.register

    def slow_register(name, entry):
        time.sleep(0.15)
        return real_register(name, entry)

    def worker() -> None:
        barrier.wait()
        try:
            boot.ensure_builtins_registered()
            results.append(True)
        except Exception as exc:  # noqa: BLE001
            results.append(exc)

    with (
        patch.object(boot, "load_entry_point_registry", slow_load),
        patch.object(MODEL_REGISTRY, "register", slow_register),
    ):
        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in threads:
            t.start()
        barrier.wait()
        for t in threads:
            t.join()

    assert len(results) == n_threads
    assert all(r is True for r in results), f"concurrent cold-start failed: {results}"
    assert boot._builtins_registered is True


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(remote_url=st.sampled_from([None, "s3://bucket/data"]))
def test_init_dvc_degrades_when_dvc_unavailable(tmp_path, remote_url: str | None) -> None:
    """init_dvc must return False and warn (no exception) when DVC is absent."""
    import llm.data.dvc as dvc_mod

    with patch.object(dvc_mod, "DVC_AVAILABLE", False):
        result = dvc_mod.init_dvc(tmp_path, remote_url=remote_url)
    assert result is False


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(hidden_size=st.sampled_from([8, 16, 32]))
def test_resume_rejects_mismatched_model_config(tmp_path, hidden_size: int) -> None:
    """load_checkpoint must refuse a stored model_config that differs from the run."""
    from llm.training.core.config import CheckpointConfig
    from llm.training.core.utils import CheckpointManager, Logger, LoggingConfig

    config = CheckpointConfig(
        checkpoint_dir=str(tmp_path / "ckpts"),
        save_interval=1,
        keep_last_n=2,
        save_best=False,
    )
    logger = Logger(rank=0, config=LoggingConfig(log_level="DEBUG"))
    manager = CheckpointManager(config, rank=0, logger=logger)
    model = nn.Linear(4, 4)
    manager.save_checkpoint(
        0, model, None, None, None, loss=0.5, model_config={"hidden_size": hidden_size, "num_layers": 1}
    )
    latest = tmp_path / "ckpts" / "latest.meta.json"
    assert latest.exists()
    manager.config.resume_from_checkpoint = str(tmp_path / "ckpts" / "latest.safetensors")

    expected = {"hidden_size": hidden_size + 1, "num_layers": 1}
    with pytest.raises(ValueError, match="different model/schedule"):
        manager.load_checkpoint(model, None, None, None, device="cpu", expected_model_config=expected)


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(out_features=st.integers(min_value=5, max_value=8))
def test_resume_structural_mismatch_raises_not_scratch(tmp_path, out_features: int) -> None:
    """A state-dict shape mismatch must raise instead of starting from scratch."""
    from llm.training.core.config import CheckpointConfig
    from llm.training.core.utils import CheckpointManager, Logger, LoggingConfig

    config = CheckpointConfig(
        checkpoint_dir=str(tmp_path / "ckpts"),
        save_interval=1,
        keep_last_n=2,
        save_best=False,
    )
    logger = Logger(rank=0, config=LoggingConfig(log_level="DEBUG"))
    manager = CheckpointManager(config, rank=0, logger=logger)
    saved = nn.Linear(4, 4)
    manager.save_checkpoint(0, saved, None, None, None, loss=0.5)
    manager.config.resume_from_checkpoint = str(tmp_path / "ckpts" / "latest.safetensors")

    different_arch = nn.Linear(4, out_features)
    with pytest.raises(RuntimeError, match=r"does not match the current model architecture"):
        manager.load_checkpoint(different_arch, None, None, None, device="cpu")
