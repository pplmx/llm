"""Property tests for eval cadence, batch telemetry x-index, grad-norm reporting and flash-attn probing.

Bugs (all ``example-guard`` records converted in round 44):

* ``0c2f8362`` — ``EvaluationCallback`` gated periodic evaluation on a
  micro-batch ``train_step`` counter, so with gradient accumulation it fired
  at the wrong cadence (or not at all). Cadence is now keyed on
  ``engine.global_step`` (optimizer steps) and the same step never evaluates
  twice.
* ``c30975f2`` — per-batch TensorBoard scalars (``Batch/Loss`` etc.) were keyed
  on ``engine.global_step``, so all micro-batches in one accumulation window
  shared an x value and overwrote each other. They now use ``batches_seen``.
* ``80e7d830`` — interior micro-steps of a gradient-accumulation window have no
  gradient norm, but a ``torch.tensor(0.0)`` placeholder was recorded/logged,
  reading as a vanished gradient. Interior micro-steps now report nothing and
  the batch log prints ``n/a``.
* ``0cf5d456`` — ``FLASH_ATTN_AVAILABLE`` probed with ``find_spec`` only, so an
  unimportable flash-attn (missing compiled extension) still reported
  availability. The probe now actually imports the package.
* ``97b976ac`` — ``LMTask.train_step`` silently turned a NaN loss into a
  "perfect" 0.0 loss / ppl 1.0 step with no warning. Non-finite losses now
  emit a loud warning naming the divergence.
"""

from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


class _ConfigFactory:
    @staticmethod
    def make(accum: int = 2, epochs: int = 1):
        from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig

        return Config(
            training=TrainingConfig(
                task="regression",
                epochs=epochs,
                batch_size=2,
                num_samples=10,
                lr=1e-3,
                output_dir="round44_out",
            ),
            model=ModelConfig(hidden_size=16, num_layers=1),
            optimization=OptimizationConfig(amp_dtype="auto", use_compile=False, gradient_accumulation_steps=accum),
        )


@settings(max_examples=4, deadline=None)
@given(accum=st.integers(min_value=1, max_value=4))
def test_batch_telemetry_x_index_is_batches_seen(accum: int) -> None:
    """Batch/* telemetry scalars must use batches_seen (micro-batches), not global_step."""
    from llm.training.core.callbacks import TensorBoardLogger

    class _Writer:
        def __init__(self) -> None:
            self.steps: dict[str, list[int]] = {}

        def add_scalar(self, tag, value, step):
            self.steps.setdefault(tag, []).append(step)

        def close(self):
            pass

    class _Engine:
        def __init__(self, step: int, batches: int) -> None:
            self.rank = 0
            self.global_step = step
            self.batches_seen = batches

    cb = TensorBoardLogger(log_dir="unused")
    cb.writer = _Writer()
    engine = _Engine(step=1, batches=7 + accum)
    cb.set_engine(engine)  # type: ignore[arg-type]

    cb.on_train_step_end(0, 0, torch.tensor(0.5), {"loss": 0.4})
    cb.on_train_step_end(0, 1, torch.tensor(0.6), {"loss": 0.5})

    assert cb.writer.steps["Batch/Loss"] == [7 + accum, 7 + accum]
    assert cb.writer.steps["Batch/loss"] == [7 + accum, 7 + accum]
    # With different batches_seen values the x axis must differ.
    engine.batches_seen = 8 + accum
    cb.on_train_step_end(1, 0, torch.tensor(0.7), {})
    assert cb.writer.steps["Batch/Loss"] == [7 + accum, 7 + accum, 8 + accum]


@settings(max_examples=4, deadline=None)
@given(accum=st.integers(min_value=2, max_value=4))
def test_interior_micro_steps_have_no_gradient_norm(accum: int, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Only step-boundary batch counts produce a gradient-norm sample."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.regression_task import RegressionTask

    tmp_path = tmp_path_factory.mktemp("round44n")
    config = Config(
        training=TrainingConfig(
            task="regression", epochs=1, batch_size=2, num_samples=10, lr=1e-3, output_dir=str(tmp_path / "out")
        ),
        model=ModelConfig(hidden_size=16, num_layers=1),
        optimization=OptimizationConfig(amp_dtype="auto", use_compile=False, gradient_accumulation_steps=accum),
    )
    dm = SyntheticDataModule(config)
    dm.setup()
    engine = TrainingEngine(config, RegressionTask(config, dm), rank=0, world_size=1, data_module=dm)
    engine._run_epoch(0)

    norms = engine.performance_monitor.gradient_norms
    expected = (5 + accum - 1) // accum
    assert len(norms) == expected, f"expected {expected} step-boundary norms, got {len(norms)}: {norms}"
    assert all(v > 0.0 for v in norms), f"placeholder zero recorded: {norms}"


@settings(max_examples=4, deadline=None)
@given(eval_interval=st.integers(min_value=1, max_value=3))
def test_evaluation_callback_gates_on_global_step(eval_interval: int) -> None:
    """Periodic evaluation cadence is keyed on optimizer global_step."""
    from llm.training.core.callbacks import EvaluationCallback

    class _Runner:
        def __init__(self) -> None:
            self.runs = 0

        def run(self, model):
            self.runs += 1
            return {"perplexity": 1.0}

    class _Engine:
        def __init__(self) -> None:
            self.global_step = 0
            self.rank = 0
            self.model = nn.Linear(2, 2)

        def log_metrics(self, metrics, step=None):
            pass

    runner = _Runner()
    cb = EvaluationCallback(eval_runner=runner, eval_interval=eval_interval)
    engine = _Engine()
    cb.set_engine(engine)  # type: ignore[arg-type]

    # Not at a boundary: no evaluation (only when interval > 1).
    if eval_interval > 1:
        engine.global_step = 1
        cb.on_train_step_end(0, 0, torch.tensor(0.0), {})
        assert runner.runs == 0

    # At the first boundary: evaluates once.
    engine.global_step = eval_interval
    cb.on_train_step_end(1, 0, torch.tensor(0.0), {})
    assert runner.runs == 1

    # Same step again: must not evaluate twice.
    cb.on_train_step_end(1, 1, torch.tensor(0.0), {})
    assert runner.runs == 1


@settings(max_examples=3, deadline=None)
@given(hidden=st.sampled_from([16, 32]))
def test_flash_attention_unavailable_raises_import_error(hidden: int) -> None:
    """When flash-attn is unavailable, constructing FlashAttention raises ImportError."""
    from unittest.mock import patch

    from llm.core.attn.flash_attn import FlashAttention

    with (
        patch("llm.core.attn.flash_attn.FLASH_ATTN_AVAILABLE", False),
        pytest.raises(ImportError, match=r"flash[-_]attn"),
    ):
        FlashAttention(hidden_size=hidden, num_heads=2)


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(min_value=0, max_value=2))
def test_lm_task_warns_on_nan_loss(seed: int, caplog) -> None:
    """A NaN LM loss must emit a warning, not silently report 0.0/ppl 1.0."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, TrainingConfig
    from llm.training.tasks.lm_task import LanguageModelingTask

    torch.manual_seed(seed)
    cfg = Config(
        model=ModelConfig(vocab_size=8, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=2),
    )
    task = LanguageModelingTask(cfg, SyntheticDataModule(cfg))

    class _Model(nn.Module):
        def forward(self, input_ids):
            return torch.full((*input_ids.shape, 8), float("nan"))

    class _Criterion(nn.Module):
        def forward(self, logits, targets):
            return torch.tensor(float("nan"), requires_grad=True)

    batch = (torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long))
    with caplog.at_level(logging.WARNING):
        loss, metrics = task.train_step(batch, _Model(), _Criterion())
    assert metrics == {"loss": 0.0, "ppl": 1.0}
    assert torch.isfinite(loss)
    assert any("Non-finite" in m or "NaN" in m for m in caplog.messages), "NaN loss must be warned loudly"
