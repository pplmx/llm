"""The three length guards in ``LanguageModelingTask``.

Every next-token path in this task refuses a length-1 sequence with the same
message, but only the GRPO, multimodal and distill copies had tests. These are
the ORIGINAL three (``_get_batch_logps``, ``train_step``, ``validation_step``) and
the ones other tasks inherit, so a regression here would silently reintroduce the
degenerate-input no-op the message exists to prevent.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from llm.training.tasks.lm_task import LanguageModelingTask


class _FixedLogits(nn.Module):
    def __init__(self, vocab: int = 8):
        super().__init__()
        self.vocab = vocab

    def forward(self, input_ids):
        return torch.randn(input_ids.shape[0], input_ids.shape[1], self.vocab)


def _single_token_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.zeros(batch_size, 1, dtype=torch.long),
        "labels": torch.zeros(batch_size, 1, dtype=torch.long),
    }


def test_train_step_refuses_a_single_token_sequence():
    """A length-1 batch has no next-token target, so a loss would be fabricated."""
    task = LanguageModelingTask.__new__(LanguageModelingTask)

    with pytest.raises(ValueError, match="sequence length must be > 1"):
        task.train_step(_single_token_batch(), _FixedLogits(), nn.CrossEntropyLoss())


def test_validation_step_refuses_a_single_token_sequence():
    """The validation path must refuse it too, or a run reports a meaningless ppl."""
    task = LanguageModelingTask.__new__(LanguageModelingTask)

    with pytest.raises(ValueError, match="sequence length must be > 1"):
        task.validation_step(_single_token_batch(), _FixedLogits(), nn.CrossEntropyLoss())


def test_get_batch_logps_refuses_a_single_token_sequence():
    """DPO and SimPO call this helper; a 0.0 per row would flatten their margin."""
    task = LanguageModelingTask.__new__(LanguageModelingTask)

    with pytest.raises(ValueError, match="sequence length must be > 1"):
        task._get_batch_logps(torch.randn(2, 1, 8), torch.zeros(2, 1, dtype=torch.long))


@pytest.mark.parametrize("length", [2, 3, 8])
def test_a_long_enough_sequence_is_processed(length):
    """The guard must not fire on legitimate input — one position is enough."""
    task = LanguageModelingTask.__new__(LanguageModelingTask)
    batch = {
        "input_ids": torch.zeros(2, length, dtype=torch.long),
        "labels": torch.zeros(2, length, dtype=torch.long),
    }

    loss, metrics = task.train_step(batch, _FixedLogits(), nn.CrossEntropyLoss())

    assert torch.isfinite(loss)
    assert "loss" in metrics
