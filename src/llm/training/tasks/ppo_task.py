"""PPO training task integrated with the TrainingEngine."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, override

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import LRScheduler

from llm.models.decoder import DecoderModel
from llm.runtime.checkpoint import collect_extra_state
from llm.runtime.tokenizer_factory import TokenizerFactory
from llm.tokenization.tokenizer import BaseTokenizer
from llm.training.distributed import is_fsdp
from llm.training.rlhf.ppo_trainer import PPOTrainer
from llm.training.tasks.base_task import TrainingTask
from llm.training.tasks.lm_task import LanguageModelingTask
from llm.training.tasks.reward_task import RewardModel

if TYPE_CHECKING:
    from llm.training.core.engine import TrainingEngine


class PPOTask(TrainingTask):
    """RLHF task that delegates rollout + PPO updates to PPOTrainer."""

    uses_standard_loop = False

    def __init__(self, config: Any, data_module: Any):
        super().__init__(config, data_module)
        self.ppo_trainer: PPOTrainer | None = None
        self.tokenizer: BaseTokenizer | None = None
        self._lm_helper = LanguageModelingTask(config, data_module)

    @override
    def build_model(self) -> nn.Module:
        return self._lm_helper.build_model()

    @override
    def build_optimizer(self, model: nn.Module) -> optim.Optimizer:
        return self._lm_helper.build_optimizer(model)

    @override
    def build_scheduler(self, optimizer: optim.Optimizer) -> LRScheduler | None:
        return self._lm_helper.build_scheduler(optimizer)

    @override
    def build_criterion(self) -> nn.Module:
        return nn.Identity()

    @override
    def train_step(self, batch, model: nn.Module, criterion: nn.Module) -> tuple[torch.Tensor, dict]:
        raise RuntimeError("PPOTask uses run_training() instead of train_step().")

    @override
    def validation_step(self, batch, model: nn.Module, criterion: nn.Module) -> tuple[torch.Tensor, dict]:
        raise RuntimeError("PPOTask uses run_training() instead of validation_step().")

    def _load_tokenizer(self) -> BaseTokenizer:
        return TokenizerFactory.from_data_config(self.config.data)

    @override
    def get_resume_optimizer(self) -> optim.Optimizer | None:
        if self.ppo_trainer is None:
            return None
        return self.ppo_trainer.optimizer

    @override
    def get_checkpoint_state(self) -> dict[str, Any] | None:
        if self.ppo_trainer is None:
            return None
        ppo_state = self.ppo_trainer.get_checkpoint_state()
        return {"ppo": ppo_state} if ppo_state else None

    @override
    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        if self.ppo_trainer is None or not state:
            return
        self.ppo_trainer.load_checkpoint_state(state.get("ppo"))

    @override
    def on_checkpoint_loaded(self, model: nn.Module) -> None:
        """Forward the engine's post-load hook to the PPO trainer.

        The trainer's reference model is deep-copied from the policy inside
        ``prepare_training`` — BEFORE the engine loads any checkpoint into
        the policy — so a resumed PPO run would otherwise compute its KL
        penalty against a stale model (deep-dive Finding 1).
        """
        if self.ppo_trainer is not None:
            self.ppo_trainer.on_checkpoint_loaded(model)

    def _unwrap_model(self, model: nn.Module) -> nn.Module:
        """Return the bare module behind any parallelism wrapper.

        Only used for read-only copies (reward base). The *training*
        policy keeps its ``DistributedDataParallel`` wrapper so multi-GPU
        gradients actually all-reduce (deep-dive) — pass
        ``engine.model`` directly to the trainer, never the stripped
        ``.module``.
        """
        return model.module if isinstance(model, DistributedDataParallel) else model

    def _build_reward_model(self) -> RewardModel:
        policy = self.build_model()
        if not isinstance(policy, DecoderModel):
            raise TypeError(f"PPO reward model requires a DecoderModel, got {type(policy).__name__}")
        reward_model = RewardModel(policy)

        reward_path = self.config.rlhf.reward_model_path
        if reward_path:
            state = torch.load(reward_path, map_location="cpu", weights_only=True)
            reward_model.load_state_dict(state)

        return reward_model

    @override
    def prepare_training(self, engine: TrainingEngine) -> None:
        self.tokenizer = self._load_tokenizer()
        # Keep the DDP wrapper on the policy: the trainer's forwards
        # (rollout, PPO surrogate) go through ``self.policy`` and their
        # backward must hit DDP's gradient all-reduce. Passing the
        # unwrapped ``.module`` smuggles gradients past DDP, so every rank
        # silently trains a divergent model and only rank 0's policy is
        # ever checkpointed (deep-dive).
        policy = engine.model
        reward_model = self._build_reward_model().to(engine.device)

        self.ppo_trainer = PPOTrainer(
            policy_model=policy,
            reward_model=reward_model,
            tokenizer=self.tokenizer,
            config=self.config.ppo,
            device=engine.device,
        )

    @override
    def run_training(self, engine: TrainingEngine) -> None:
        if self.ppo_trainer is None:
            raise RuntimeError("prepare_training() must be called before run_training().")

        training_start = time.time()

        def _epoch(epoch: int) -> dict[str, float]:
            if self.ppo_trainer is None:
                raise RuntimeError("prepare_training() must be called before run_training().")
            if engine.sampler is not None:
                engine.sampler.set_epoch(epoch)

            dataloader = engine.dataloader
            epoch_metrics: list[dict[str, float]] = []
            num_batches = len(dataloader)

            max_steps = engine.config.training.max_steps
            for batch_idx, batch in enumerate(dataloader):
                # Hard cap on total optimizer steps, mirroring the standard
                # loop (engine._run_epoch). Without this check a smoke config
                # meant to stop at ``max_steps`` runs through every epoch.
                if max_steps > 0 and engine.global_step >= max_steps:
                    if engine.rank == 0:
                        engine.logger.info(f"Reached max_steps={max_steps}; stopping PPO training.")
                    break

                prompts = batch["prompts"]
                metrics = self.ppo_trainer.train_step(prompts)
                epoch_metrics.append(metrics)
                engine.global_step += 1

                # Synthetic scalar loss so step-level observers
                # (TensorBoardLogger, LRSchedulerCallback, ...) receive
                # the same hook as standard-loop tasks. PPO loss is a
                # plain float, not a graph-attached tensor.
                step_loss = torch.tensor(metrics.get("loss", 0.0), dtype=torch.float32)
                self._emit_step_callbacks(engine, epoch, batch_idx, step_loss, metrics)

                if (batch_idx + 1) % engine.config.logging.log_interval == 0 and engine.rank == 0:
                    metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
                    engine.logger.info(f"Epoch {epoch + 1:2d} | Batch {batch_idx + 1:4d}/{num_batches} | {metrics_str}")

            avg_loss = 0.0
            if epoch_metrics:
                avg_loss = sum(m.get("loss", 0.0) for m in epoch_metrics) / len(epoch_metrics)

            # Collect extra state on ALL ranks BEFORE the rank-0 save gate
            # (mirrors the engine's standard loop): streaming
            # DataModules gather per-rank shard cursors collectively
            # (all_gather_object), so calling this only on rank 0 would
            # DEADLOCK (rank 1 never enters the collective) and would drop all
            # other shards' resume cursors.
            extra_state = collect_extra_state(engine, self, engine.data_module)

            # FSDP FULL_STATE_DICT is a cross-rank all-gather:
            # every rank must enter save_checkpoint; non-rank-0 ranks gather-
            # and-discard inside, only rank 0 writes + fires the callback.
            if engine.rank == 0 or is_fsdp(engine.model):
                engine.logger.info("-" * 80)
                engine.logger.info(
                    f"Epoch {epoch + 1:2d}/{engine.config.training.epochs} SUMMARY | PPO Loss: {avg_loss:.4f}"
                )
                engine.logger.info("-" * 80)
                engine.checkpoint_manager.save_checkpoint(
                    epoch,
                    engine.model,
                    self.ppo_trainer.optimizer,
                    None,
                    None,
                    avg_loss,
                    extra_state=extra_state,
                    model_config=engine.config.model.model_dump(),
                )
            if engine.rank == 0:
                engine._run_callbacks("on_save_checkpoint", epoch=epoch)

            # Forward the epoch summary to on_epoch_end so epoch-level
            # observers (EarlyStopping, MetricsLogger, TensorBoard) see the
            # custom loop's metrics instead of an empty dict.
            return {"avg_loss": avg_loss}

        self.run_with_callbacks(engine, _epoch)

        if engine.rank == 0:
            total_time = time.time() - training_start
            engine.logger.info(f"PPO training completed in {total_time / 3600:.2f} hours.")
