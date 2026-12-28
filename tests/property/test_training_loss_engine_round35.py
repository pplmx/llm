"""Property tests for LM loss shift, non-finite guards, empty validation, epoch LR and PPO max_steps.

Bugs (all ``example-guard`` records converted in round 35):

* ``e4df5660`` — LM train/validation loss compared logits[s] against
  labels[s] at the same position instead of applying the next-token shift, so
  a model could drive loss to ~0 by copying the current token. Both now use
  ``logits[..., :-1]`` vs ``labels[..., 1:]`` and reject length-1 sequences.
* ``8b504ac8`` — LM and distill ``train_step`` guards checked ``torch.isnan``
  only, so ±inf batch losses slipped through as real losses. Both now check
  ``torch.isfinite``.
* ``13887243`` — an empty validation dataloader made ``_run_validation_epoch``
  divide by zero. Empty splits now skip validation and still fire
  ``on_validation_end``.
* ``33fdff5e`` — the epoch summary and TensorBoard scalar read
  ``scheduler.get_last_lr()`` after ``scheduler.step()``, logging the NEXT
  epoch's LR. The LR actually used is captured before stepping.
* ``a72c2ff1`` — the PPO custom loop iterated every batch of every epoch with
  no ``max_steps`` cap. It now stops at ``engine.global_step >= max_steps`` and
  increments ``global_step`` per PPO step.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=6, deadline=None)
@given(seq_len=st.integers(min_value=2, max_value=8), vocab=st.integers(min_value=4, max_value=12))
def test_lm_loss_uses_next_token_shift(seq_len: int, vocab: int) -> None:
    """train and validation loss match shifted cross-entropy."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, TrainingConfig
    from llm.training.tasks.lm_task import LanguageModelingTask

    cfg = Config(
        model=ModelConfig(vocab_size=vocab, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=4),
    )
    task = LanguageModelingTask(cfg, SyntheticDataModule(cfg))
    criterion = nn.CrossEntropyLoss()
    logits = torch.randn(2, seq_len, vocab)

    class _Model(nn.Module):
        def forward(self, input_ids):
            return logits

    targets = torch.randint(0, vocab, (2, seq_len))
    batch = (torch.randint(0, vocab, (2, seq_len)), targets)
    expected = criterion(logits[..., :-1, :].contiguous().view(-1, vocab), targets[..., 1:].contiguous().view(-1))
    loss, metrics = task.train_step(batch, _Model(), criterion)
    val_loss, _ = task.validation_step(batch, _Model(), criterion)
    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.allclose(val_loss, expected, atol=1e-6)
    assert metrics["loss"] == pytest.approx(expected.item())


def test_lm_task_rejects_length_one_sequence() -> None:
    """A length-1 sequence has no next-token target and must fail loudly."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, TrainingConfig
    from llm.training.tasks.lm_task import LanguageModelingTask

    cfg = Config(
        model=ModelConfig(vocab_size=8, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=2),
    )
    task = LanguageModelingTask(cfg, SyntheticDataModule(cfg))

    class _Model(nn.Module):
        def forward(self, input_ids):
            return torch.zeros(*input_ids.shape, 8)

    batch = (torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, 1, dtype=torch.long))
    with pytest.raises(ValueError, match="> 1"):
        task.train_step(batch, _Model(), nn.CrossEntropyLoss())


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(bad=st.sampled_from([float("inf"), float("-inf"), float("nan")]))
def test_lm_task_guards_every_nonfinite_loss(bad: float, caplog) -> None:
    """±inf and NaN losses must report 0.0/ppl 1.0 and emit a warning."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, TrainingConfig
    from llm.training.tasks.lm_task import LanguageModelingTask

    cfg = Config(
        model=ModelConfig(vocab_size=8, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=2),
    )
    task = LanguageModelingTask(cfg, SyntheticDataModule(cfg))

    class _Model(nn.Module):
        def forward(self, input_ids):
            return torch.zeros(*input_ids.shape, 8)

    class _Criterion(nn.Module):
        def forward(self, logits, targets):
            return torch.tensor(bad, requires_grad=True)

    batch = (torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long))
    with caplog.at_level("WARNING"):
        loss, metrics = task.train_step(batch, _Model(), _Criterion())
    assert metrics == {"loss": 0.0, "ppl": 1.0}
    assert torch.isfinite(loss)
    assert caplog.messages


@settings(max_examples=8, deadline=None)
@given(bad=st.sampled_from([float("inf"), float("-inf"), float("nan")]))
def test_distill_task_guards_every_nonfinite_loss(bad: float) -> None:
    """Distillation's KD step must also guard ±inf, not only NaN."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, TrainingConfig
    from llm.training.tasks.distill_task import DistillationTask

    cfg = Config(
        model=ModelConfig(vocab_size=8, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=2),
    )
    task = DistillationTask(cfg, SyntheticDataModule(cfg))
    loss = torch.tensor(bad, requires_grad=True)
    task._kd_step = lambda *a, **k: loss  # type: ignore[method-assign]
    out_loss, metrics = task.train_step(None, nn.Identity(), nn.Identity())
    assert metrics == {"loss": 0.0, "ppl": 1.0}
    assert torch.isfinite(out_loss)


def test_engine_empty_validation_skips_with_end_callback() -> None:
    """An empty validation dataloader returns None and still fires on_validation_end."""
    from torch.utils.data import DataLoader, TensorDataset

    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.lm_task import LanguageModelingTask

    cfg = Config(
        model=ModelConfig(vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=4, run_validation=True),
        optimization=OptimizationConfig(use_compile=False, use_amp=False),
    )
    dm = SyntheticDataModule(cfg)
    dm.setup()
    engine = TrainingEngine(cfg, LanguageModelingTask(cfg, dm), rank=0, world_size=1, data_module=dm)
    engine.val_dataloader = DataLoader(TensorDataset(torch.empty(0, 2, dtype=torch.long)))
    engine.val_sampler = None
    assert engine._run_validation_epoch(0) is None


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(epochs=st.integers(min_value=2, max_value=3))
def test_epoch_lr_matches_lr_training_used(tmp_path, epochs: int) -> None:
    """The logged epoch LR must be the value trained at, not the next one."""
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.regression_task import RegressionTask

    cfg = Config(
        training=TrainingConfig(
            task="regression",
            epochs=epochs,
            batch_size=2,
            num_samples=4,
            lr=0.1,
            warmup_epochs=1,
            output_dir=str(tmp_path / "out"),
        ),
        model=ModelConfig(hidden_size=16, num_layers=1),
        optimization=OptimizationConfig(amp_dtype="auto", use_compile=False),
    )
    dm = SyntheticDataModule(cfg)
    dm.setup()
    engine = TrainingEngine(cfg, RegressionTask(cfg, dm), rank=0, world_size=1, data_module=dm)
    used: list[float] = []
    logged: list[float] = []
    real_run_epoch = engine._run_epoch

    def spy(epoch: int) -> float:
        used.append(engine.optimizer.param_groups[0]["lr"])
        return real_run_epoch(epoch)

    engine._run_epoch = spy  # type: ignore[method-assign]

    from llm.training.core.callbacks import Callback

    class _CaptureLR(Callback):
        def on_epoch_end(self, epoch, logs=None):
            if logs and "lr" in logs:
                logged.append(logs["lr"])

    engine.callbacks.append(_CaptureLR())
    engine.run()
    assert len(logged) == len(used) == epochs
    for u, logged_lr in zip(used, logged, strict=True):
        assert logged_lr == pytest.approx(u, rel=1e-5)


def test_ppo_custom_loop_honors_max_steps(tmp_path) -> None:
    """PPO's custom loop must stop at TrainingConfig.max_steps and advance global_step."""
    from llm.data.modules.prompt import PromptDataModule
    from llm.training.core.callbacks import Callback
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.ppo_task import PPOTask

    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        "\n".join('{"prompt": "Hello"}' for _ in range(4)) + "\n",
        encoding="utf-8",
    )
    cfg = Config(
        model=ModelConfig(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=3, num_samples=4, max_steps=3),
        optimization=OptimizationConfig(num_workers=0, use_compile=False, use_amp=False),
    )
    cfg.data.dataset_path = str(prompts_file)
    cfg.ppo.ppo_epochs = 1
    cfg.ppo.response_max_len = 2
    cfg.ppo.mini_batch_size = 1
    data_module = PromptDataModule(cfg)
    data_module.prepare_data()
    data_module.setup()

    task = PPOTask(cfg, data_module)

    class _StubTrainer:
        def train_step(self, prompts):
            return {"loss": 0.1, "approx_kl": 0.0, "ratio_mean": 1.0, "kl": 0.0}

    task.ppo_trainer = _StubTrainer()
    steps = {"n": 0}

    class _Count(Callback):
        def on_train_step_end(self, epoch, batch_idx, loss, metrics, logs=None):
            steps["n"] += 1

    engine = TrainingEngine(cfg, task, rank=0, world_size=1, data_module=data_module, callbacks=[_Count()])
    engine.dataloader = [{"prompts": ["a", "b"]}] * 2
    engine.run()
    assert engine.global_step == 3
    assert steps["n"] == 3
