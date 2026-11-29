"""AI-feedback (judge-labeled) preference DataModule feeding DPO."""

from __future__ import annotations

from typing import Any, override

import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from llm.data.modules.map_base import SamplerMapDataModule
from llm.data.preference_labeling import PreferenceJudge, TargetTokenJudge, prefer_batch


class AIFeedbackDataModule(SamplerMapDataModule):
    """Synthetic response pairs labeled by a :class:`PreferenceJudge`.

    Each pair has exactly one "good" response (ends in the judge's target token),
    so the judge deterministically labels chosen/rejected. The module yields
    DPO-compatible batches:
    ``{chosen_input_ids, chosen_labels, chosen_attention_mask, rejected_* }``.
    """

    def __init__(self, config: Any, judge: PreferenceJudge | None = None) -> None:
        super().__init__(config)
        judge = judge or TargetTokenJudge(target_token=0)
        if not isinstance(judge, TargetTokenJudge):
            # The module's contract is "each pair's good response ends in the
            # judge's target token" (see docstring). A generic PreferenceJudge
            # can tie every row — prefer_batch resolves ties toward 'a', so the
            # "chosen"/"rejected" split silently degenerates.
            raise TypeError(
                "AIFeedbackDataModule requires a TargetTokenJudge (got "
                f"{type(judge).__name__}): the synthetic pairs are built on a "
                "deterministic end-token signal that only TargetTokenJudge can "
                "guarantee is separable."
            )
        self.judge = judge

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        batch = int(self.config.training.num_samples)
        if batch < 1:
            # Same boundary guard SyntheticDataModule carries: a non-positive
            # ``num_samples`` reaches ``torch.randint`` and surfaces as
            # "Trying to create tensor with negative dimension -1: [-1, N]",
            # a message naming neither the config key nor the module. A zero
            # instead built an empty dataset and left the failure for the
            # engine's zero-batch epoch check, several layers away.
            raise ValueError(f"AIFeedbackDataModule requires training.num_samples >= 1, got {batch}.")
        seq_len = int(self.config.model.max_seq_len)
        vocab = int(self.config.model.vocab_size)
        target = self.judge.target_token
        if vocab < 2:
            raise ValueError("AIFeedbackDataModule requires vocab_size >= 2")
        if not 0 <= target < vocab:
            # An out-of-range target is written straight into the last
            # position; the embedding would raise IndexError deep in the
            # forward pass. Validate here, loudly.
            raise ValueError(
                f"TargetTokenJudge.target_token={target} is out of range for "
                f"vocab_size={vocab}; the last position would embed an invalid "
                f"token id and crash the forward pass."
            )

        gen = torch.Generator()
        gen.manual_seed(0)
        a = torch.randint(1, vocab, (batch, seq_len), generator=gen)
        b = torch.randint(1, vocab, (batch, seq_len), generator=gen)
        # First half of rows: a is the good response; second half: b is good.
        half = batch // 2
        a[:half, -1] = target
        b[half:, -1] = target

        chosen, rejected = prefer_batch(a, b, self.judge)
        self.chosen = chosen
        self.rejected = rejected
        ones = torch.ones_like(chosen)
        self.train_dataset = TensorDataset(chosen, rejected, ones)
        self.val_dataset = self.train_dataset

    def _collate(self, batch) -> dict[str, torch.Tensor]:
        chosen, rejected, ones = zip(*batch, strict=True)
        chosen = torch.stack(chosen)
        rejected = torch.stack(rejected)
        mask = torch.stack(ones)
        return {
            "chosen_input_ids": chosen,
            "chosen_labels": chosen,
            "chosen_attention_mask": mask,
            "rejected_input_ids": rejected,
            "rejected_labels": rejected,
            "rejected_attention_mask": mask,
        }

    @override
    def train_dataloader(self, rank: int, world_size: int) -> tuple[DataLoader, DistributedSampler | None]:
        if self.train_dataset is None:
            raise ValueError("AIFeedback train dataset not initialized.")
        sampler = DistributedSampler(
            self.train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
        )
        self._guard_nonempty_train_sampler(sampler, world_size)
        return self.build_dataloader(self.train_dataset, sampler, collate_fn=self._collate), sampler

    @override
    def val_dataloader(self, rank: int, world_size: int) -> tuple[DataLoader | None, DistributedSampler | None]:
        if self.train_dataset is None:
            return None, None
        sampler = DistributedSampler(
            self.train_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
        )
        return self.build_dataloader(self.train_dataset, sampler, collate_fn=self._collate), sampler
