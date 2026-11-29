"""Prompt DataModule for PPO rollouts."""

from __future__ import annotations

from typing import override

from torch.utils.data import DistributedSampler

from llm.data.datasets.prompt import PromptDataset
from llm.data.modules.map_base import SamplerMapDataModule, TokenizedMapDataModule


def collate_prompts(batch: list[dict[str, str]]) -> dict[str, list[str]]:
    return {"prompts": [item["prompt"] for item in batch]}


class PromptDataModule(SamplerMapDataModule):
    """DataModule that yields prompt batches for PPO rollouts."""

    def prepare_data(self):
        pass

    def setup(self, stage: str | None = None):
        data_config = self.config.data
        if not data_config.dataset_path:
            raise ValueError("data.dataset_path is required for PPO prompt data.")

        full_dataset = PromptDataset(data_config.dataset_path)
        if data_config.val_dataset_path:
            self.train_dataset = full_dataset
            self.val_dataset = PromptDataset(data_config.val_dataset_path)
        else:
            self.train_dataset, self.val_dataset = TokenizedMapDataModule.split_train_val(full_dataset)

    @override
    def train_dataloader(self, rank: int, world_size: int):
        if self.train_dataset is None:
            raise ValueError("Train dataset not initialized.")

        sampler = DistributedSampler(
            self.train_dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
        )
        self._guard_nonempty_train_sampler(sampler, world_size)
        loader = self.build_dataloader(self.train_dataset, sampler, collate_fn=collate_prompts)
        return loader, sampler

    @override
    def val_dataloader(self, rank: int, world_size: int):
        if self.val_dataset is None:
            return None, None

        sampler = DistributedSampler(
            self.val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
        )
        loader = self.build_dataloader(self.val_dataset, sampler, collate_fn=collate_prompts)
        return loader, sampler
