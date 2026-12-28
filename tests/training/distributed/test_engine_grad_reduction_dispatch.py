"""Regression tests for the engine's step-boundary gradient-reduction dispatch.

Two real defects pinned here:

1. ZeRO Stage-2 (``parallel_strategy='zero', zero_stage=2``) with the
   documented "no clipping" setting ``training.gradient_clip_val=0`` crashed on
   the first optimizer step: the engine resolves ``<= 0`` to ``inf`` for the
   torch ``clip_grad_norm_`` branches, then handed that ``inf`` to
   ``ZeroStage2Optimizer.clip_gradients_globally``, which refuses a non-finite
   ``max_norm``. The documented sentinel (0) must reach the stage-2 clip call.

2. A 3D (PP+TP) stage is tagged ``_pp3d`` AND ``_tp``. The engine checked
   ``is_tp`` first, so a 3d model never took the ``is_pp3d`` branch:
   ``allreduce_3d_dp_grads`` (the cross-DP-column average) never ran and the
   global norm was clipped over the local TP group instead of the pipeline
   column. With ``dp_size > 1`` the DP columns trained on different data
   diverged after a single step (measured max |d| ~ 8.8); the ``_pp3d`` branch
   must win.
"""

from __future__ import annotations

import os
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.heavy

PG_TIMEOUT_S = timedelta(seconds=180)
JOIN_TIMEOUT_S = 360


def _env_store(world_size: int):
    return dist.TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]),
        world_size,
        is_master=False,
        timeout=PG_TIMEOUT_S,
    )


def _setup_env(world_size: int):
    store = dist.TCPStore("127.0.0.1", 0, world_size, is_master=True, wait_for_workers=False, timeout=PG_TIMEOUT_S)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(store.port)
    return store


def _run_spawn(worker, world_size: int, ctx: dict) -> dict:
    store = _setup_env(world_size)
    manager = mp.Manager()
    results = manager.dict()
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        if ctx:
            context = mp.spawn(
                worker, args=(world_size, ctx, results), nprocs=world_size, join=False, start_method="spawn"
            )
        else:
            context = mp.spawn(worker, args=(world_size, results), nprocs=world_size, join=False, start_method="spawn")
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    end_at = time.monotonic() + JOIN_TIMEOUT_S
    while True:
        remaining = end_at - time.monotonic()
        if remaining <= 0:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
            raise TimeoutError(f"spawn exceeded {JOIN_TIMEOUT_S}s")
        if context.join(timeout=remaining):
            break
    del store
    out = dict(results)
    manager.shutdown()
    assert len(out) == world_size, f"expected {world_size} rank results, got {sorted(out)}"
    for rank, payload in out.items():
        assert payload.get("error") is None, f"rank {rank}: {payload.get('error')}"
    return out


# --- 1. ZeRO Stage-2 + gradient_clip_val=0 ---------------------------------


def _zero_stage2_no_clip_worker(rank: int, world_size: int, results: dict) -> None:
    try:
        dist.init_process_group(
            "gloo", store=_env_store(world_size), rank=rank, world_size=world_size, timeout=PG_TIMEOUT_S
        )
        torch.manual_seed(0)
        from llm.training.core.config import Config, DistributedConfig, ModelConfig, OptimizationConfig, TrainingConfig
        from llm.training.core.engine import TrainingEngine
        from llm.training.tasks.lm_task import LanguageModelingTask
        from tests.support.data import DummyLMDataModule

        config = Config(
            model=ModelConfig(vocab_size=64, hidden_size=16, num_layers=2, num_heads=2, max_seq_len=32),
            training=TrainingConfig(batch_size=4, epochs=1, num_samples=8, gradient_clip_val=0),
            optimization=OptimizationConfig(use_compile=False, use_amp=False),
            distributed=DistributedConfig(backend="gloo", parallel_strategy="zero", zero_stage=2),
        )
        data_module = DummyLMDataModule(config)
        engine = TrainingEngine(
            config,
            LanguageModelingTask(config, data_module),
            rank=rank,
            world_size=world_size,
            data_module=data_module,
        )
        loss = engine._run_epoch(0)
        results[rank] = {
            "loss": float(loss),
            "params": [p.detach().clone() for p in engine.model.parameters()],
            "error": None,
        }
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001 - failure reporting path
        import traceback

        results[rank] = {"error": traceback.format_exc()}


def test_zero_stage2_accepts_gradient_clip_val_zero() -> None:
    """``gradient_clip_val=0`` ("no clipping") must not crash Stage-2 training.

    The resolved ``effective_clip_val`` is ``inf`` for the torch clip helper,
    but ``ZeroStage2Optimizer.clip_gradients_globally`` refuses a non-finite
    ``max_norm`` and documents ``<= 0`` as the no-clip sentinel — the raw
    setting has to be forwarded.
    """
    out = _run_spawn(_zero_stage2_no_clip_worker, 2, {})
    for rank, payload in out.items():
        assert payload["loss"] < float("inf"), f"rank {rank}: loss NaN/inf"
    ref = out[0]["params"]
    for i, (got, want) in enumerate(zip(out[1]["params"], ref, strict=True)):
        assert torch.equal(got, want), (
            f"rank 1 param {i} diverged from rank 0 (max |d|={(got - want).abs().max().item():.3e})"
        )


# --- 2. 3D (PP+TP) step-boundary dispatch: _pp3d must win over _tp --------


def _pp3d_dispatch_worker(rank: int, world_size: int, results: dict) -> None:
    try:
        dist.init_process_group(
            "gloo", store=_env_store(world_size), rank=rank, world_size=world_size, timeout=PG_TIMEOUT_S
        )
        torch.manual_seed(0)
        from unittest import mock

        from llm.training.core.config import Config, DistributedConfig, ModelConfig, OptimizationConfig, TrainingConfig
        from llm.training.core.engine import TrainingEngine
        from llm.training.tasks.lm_task import LanguageModelingTask
        from tests.support.data import DummyLMDataModule

        config = Config(
            model=ModelConfig(vocab_size=64, hidden_size=16, num_layers=4, num_heads=2, max_seq_len=32),
            training=TrainingConfig(batch_size=2, epochs=1, num_samples=64, lr=0.5, warmup_epochs=0),
            optimization=OptimizationConfig(use_compile=False, use_amp=False),
            distributed=DistributedConfig(backend="gloo", parallel_strategy="3d", dp_size=2, pp_size=2, tp_size=2),
        )
        data_module = DummyLMDataModule(config)
        engine = TrainingEngine(
            config,
            LanguageModelingTask(config, data_module),
            rank=rank,
            world_size=world_size,
            data_module=data_module,
        )
        # Count calls to the two DP-averaging helpers the dispatch chooses between.
        import llm.training.core.engine as engine_module

        calls = {"tp": 0, "pp3d": 0}
        real_tp = engine_module.allreduce_dp_grads
        real_3d = engine_module.allreduce_3d_dp_grads

        def spy_tp(model):
            calls["tp"] += 1
            return real_tp(model)

        def spy_3d(model):
            calls["pp3d"] += 1
            return real_3d(model)

        with (
            mock.patch.object(engine_module, "allreduce_dp_grads", side_effect=spy_tp),
            mock.patch.object(engine_module, "allreduce_3d_dp_grads", side_effect=spy_3d),
        ):
            engine._run_epoch(0)
        results[rank] = {
            "calls": calls,
            "params": [p.detach().clone() for p in engine.model.parameters()],
            "error": None,
        }
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001 - failure reporting path
        import traceback

        results[rank] = {"error": traceback.format_exc()}


def test_pp3d_engine_averages_dp_columns_before_clipping() -> None:
    """A 3D stage must take the ``_pp3d`` branch, not the ``_tp`` one.

    The model is ``is_pp3d`` AND ``is_tp``; checking ``is_tp`` first skipped
    ``allreduce_3d_dp_grads`` entirely, so the two DP columns (different data
    shards) diverged after one step and each clipped by its own local norm.
    """
    out = _run_spawn(_pp3d_dispatch_worker, 8, {})
    for rank, payload in out.items():
        calls = payload["calls"]
        assert calls["pp3d"] > 0, f"rank {rank}: allreduce_3d_dp_grads was never called ({calls})"
        assert calls["tp"] == 0, f"rank {rank}: the pure-TP branch ran on a 3d stage ({calls})"
    # Cross-DP-column copies of the same stage shard must be bit-identical:
    # block = pp_size * tp_size = 4, so ranks r and r+4 are the same stage shard
    # in the two DP columns.
    for shard in range(4):
        dp0 = out[shard]["params"]
        dp1 = out[shard + 4]["params"]
        for i, (a, b) in enumerate(zip(dp0, dp1, strict=True)):
            assert torch.equal(a, b), (
                f"shard {shard} param {i}: DP columns diverged after training "
                f"(max |d|={(a - b).abs().max().item():.3e}) — DP-column gradient averaging was skipped"
            )
