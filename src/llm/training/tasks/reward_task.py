"""
Reward Model Task for RLHfunctional.

Trains a reward model that scores responses given prompts.
Uses Bradley-Terry loss for preference comparison.
"""

from typing import Any, override

import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler

from llm.models.decoder import DecoderModel
from llm.runtime import ModelFactory
from llm.training.tasks.base_task import TrainingTask


class RewardModel(nn.Module):
    """
    Reward Model = Base LM + Value Head.

    Maps the last token's hidden state to a scalar reward.
    """

    def __init__(self, base_model: DecoderModel):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = base_model.hidden_size
        self.value_head = nn.Linear(self.hidden_size, 1, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute reward for each sequence in the batch.

        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len], 1 for valid, 0 for padding

        Returns:
            rewards: [batch_size] scalar reward per sequence
        """
        # Get hidden states from base model
        # We need to access the hidden states, not logits
        hidden_states = self._get_hidden_states(input_ids, attention_mask)

        # Get the last non-padding token's hidden state
        if attention_mask is not None:
            # Find the index of the last valid token for each sequence
            seq_lengths = attention_mask.sum(dim=1).long() - 1  # [batch_size]
            if int((seq_lengths < 0).sum()):
                # A fully-masked row (mask.sum == 0) has no valid reward token:
                # ``seq_lengths`` would be -1 and the harvest below would
                # silently index hidden_states[..., -1] — the LAST (padding)
                # hidden state — feeding a garbage reward into the
                # Bradley-Terry loss with no error. An
                # all-padded sequence is a data-pipeline corruption signal;
                # fail loud instead of rewarding the padding token.
                raise ValueError(
                    f"RewardModel: {int((seq_lengths < 0).sum())} fully-masked row(s) (attention_mask.sum(dim=1) == 0) — "
                    "every token was padded, so there is no reward token. Fix the data pipeline "
                    "that produced an all-pad sequence instead of silently rewarding padding."
                )
            batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
            last_hidden = hidden_states[batch_indices, seq_lengths]  # [batch_size, hidden_size]
        else:
            # No mask, use the last position
            last_hidden = hidden_states[:, -1, :]  # [batch_size, hidden_size]

        # Pass through value head
        rewards = self.value_head(last_hidden).squeeze(-1)  # [batch_size]
        return rewards

    def _get_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extract hidden states from base model."""
        # Access the transformer blocks and get pre-lm_head hidden states
        x = self.base_model.embedding_layer(input_ids)

        for block in self.base_model.transformer_blocks:
            x = block(x, attn_mask=attention_mask)

        if self.base_model.final_norm is not None:
            x = self.base_model.final_norm(x)
        return x


class RewardTask(TrainingTask):
    """
    Task for training a Reward Model.

    Uses Bradley-Terry loss: L = -log(sigmoid(r_chosen - r_rejected))
    """

    def __init__(self, config: Any, data_module: Any):
        super().__init__(config, data_module)

    @override
    def build_model(self) -> nn.Module:
        """Build the RewardModel."""
        base_model = ModelFactory.from_config(
            self.config.model,
            max_seq_len=self.config.data.max_seq_len,
        )
        if not isinstance(base_model, DecoderModel):
            raise TypeError(f"reward base model must be a DecoderModel, got {type(base_model).__name__}")
        return RewardModel(base_model)

    @override
    def build_optimizer(self, model: nn.Module) -> optim.Optimizer:
        param_groups = [
            {
                "params": [p for p in model.parameters() if p.requires_grad],
                "weight_decay": self.config.training.weight_decay,
            }
        ]
        return optim.AdamW(
            param_groups,
            lr=self.config.training.lr,
            eps=1e-8,
            betas=(0.9, 0.95),
            fused=torch.cuda.is_available(),
        )

    @override
    def build_scheduler(self, optimizer: optim.Optimizer) -> LRScheduler | None:
        scheduler_type = self.config.training.scheduler_type

        # ReduceLROnPlateau is NOT an LRScheduler (cannot compose with the
        # LinearLR warmup); the engine special-cases its metric-based step.
        # Before the config advertised step/plateau but no
        # scheduler was built, silently training at constant LR.
        if scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=max(1, self.config.training.epochs // 5),
            )

        if scheduler_type == "step":
            main_scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=max(1, self.config.training.epochs // 2),
                gamma=0.5,
            )
        elif scheduler_type == "cosine":
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, self.config.training.epochs - self.config.training.warmup_epochs),
                eta_min=self.config.training.lr * 0.1,
            )
        else:
            return None

        if self.config.training.warmup_epochs > 0:
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-6, end_factor=1.0, total_iters=self.config.training.warmup_epochs
            )
            return optim.lr_scheduler.SequentialLR(
                optimizer,
                [warmup_scheduler, main_scheduler],
                milestones=[self.config.training.warmup_epochs],
            )
        return main_scheduler

    @override
    def build_criterion(self) -> nn.Module:
        """Criterion is embedded in train_step, return dummy."""
        return nn.Identity()

    @override
    def train_step(
        self,
        batch: dict[str, Any],
        model: nn.Module,
        criterion: nn.Module,
    ) -> tuple[torch.Tensor, dict]:
        """
        Training step for Reward Model.

        Args:
            batch: Contains chosen_input_ids, chosen_attention_mask,
                   rejected_input_ids, rejected_attention_mask
            model: RewardModel
            criterion: Unused (loss computed inline)

        Returns:
            loss: Scalar loss
            metrics: Dictionary of metrics
        """
        chosen_input_ids = batch["chosen_input_ids"]
        chosen_attention_mask = batch["chosen_attention_mask"]
        rejected_input_ids = batch["rejected_input_ids"]
        rejected_attention_mask = batch["rejected_attention_mask"]

        # Compute rewards
        chosen_rewards = model(chosen_input_ids, chosen_attention_mask)
        rejected_rewards = model(rejected_input_ids, rejected_attention_mask)

        # Bradley-Terry loss
        loss = -functional.logsigmoid(chosen_rewards - rejected_rewards).mean()

        # Metrics
        reward_diff = chosen_rewards - rejected_rewards
        accuracy = (reward_diff > 0).float().mean()

        metrics = {
            "loss": loss.item(),
            "reward_chosen": chosen_rewards.mean().item(),
            "reward_rejected": rejected_rewards.mean().item(),
            "reward_margin": reward_diff.mean().item(),
            "accuracy": accuracy.item(),
        }

        return loss, metrics

    @override
    def validation_step(
        self,
        batch: dict[str, Any],
        model: nn.Module,
        criterion: nn.Module,
    ) -> tuple[torch.Tensor, dict]:
        """Validation step."""
        loss, metrics = self.train_step(batch, model, criterion)
        val_metrics = {f"val_{k}": v for k, v in metrics.items()}
        return loss, val_metrics
