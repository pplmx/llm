"""Unit tests for ``RewardTask.train_step``'s Bradley-Terry loss.

The reward model is trained with the Bradley-Terry pairwise objective:
``-logsigmoid(chosen - rejected)``. ``tests/training/`` referenced the task only
from the config, registry and checkpoint suites, so the arithmetic itself had no
test — a sign flip or a swapped chosen/rejected would train a model that prefers
the WORSE answer while every integration test still ran.
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as functional

from llm.training.tasks.reward_task import RewardTask


class _FixedRewardModel(torch.nn.Module):
    """Returns a preset reward per row, ignoring the input ids."""

    def __init__(self, chosen: float, rejected: float):
        super().__init__()
        self._chosen = chosen
        self._rejected = rejected

    def forward(self, input_ids, attention_mask=None):
        value = self._chosen if input_ids[0, 0].item() == 1 else self._rejected
        return torch.full((input_ids.shape[0],), value, dtype=torch.float32, requires_grad=True)


def _batch(batch_size: int = 2):
    return {
        "chosen_input_ids": torch.ones(batch_size, 4, dtype=torch.long),
        "chosen_attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
        "rejected_input_ids": torch.zeros(batch_size, 4, dtype=torch.long),
        "rejected_attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
    }


def test_train_step_is_minus_logsigmoid_of_the_reward_margin():
    """The loss must be ``-logsigmoid(chosen - rejected).mean()``, exactly."""
    task = RewardTask.__new__(RewardTask)
    model = _FixedRewardModel(chosen=2.0, rejected=0.5)

    loss, metrics = task.train_step(_batch(), model, criterion=None)

    margin = torch.tensor(1.5)
    expected = -functional.logsigmoid(margin)
    assert torch.isclose(loss, expected, atol=1e-6), f"loss {loss.item()} != {expected.item()}"
    assert metrics["reward_chosen"] == 2.0
    assert metrics["reward_rejected"] == 0.5


def test_train_step_accuracy_follows_the_sign_of_the_margin():
    """A model that prefers `chosen` scores 1.0; one that prefers `rejected` scores 0.0."""
    task = RewardTask.__new__(RewardTask)

    good_loss, good = task.train_step(_batch(), _FixedRewardModel(2.0, 0.5), criterion=None)
    bad_loss, bad = task.train_step(_batch(), _FixedRewardModel(0.5, 2.0), criterion=None)

    assert good["accuracy"] == 1.0, f"a correct preference must score 1.0, got {good['accuracy']}"
    assert bad["accuracy"] == 0.0, f"an inverted preference must score 0.0, got {bad['accuracy']}"
    # And the inverted model is penalised harder, which is the point of the loss.
    assert bad_loss > good_loss


def test_train_step_loss_is_symmetric_under_swapping_the_pair():
    """Swapping chosen and rejected must swap the roles, not produce the same loss.

    ``-logsigmoid(m)`` and ``-logsigmoid(-m)`` differ for any m != 0; a sign error
    in the margin would make the two orders indistinguishable.
    """
    task = RewardTask.__new__(RewardTask)
    forward_loss, _ = task.train_step(_batch(), _FixedRewardModel(2.0, 0.5), criterion=None)
    swapped_loss, _ = task.train_step(_batch(), _FixedRewardModel(0.5, 2.0), criterion=None)

    assert not torch.isclose(forward_loss, swapped_loss), (
        "the loss is unchanged when the pair is inverted, so the margin has no sign"
    )


# --- the scheduler built for the reward model ------------------------------


def _task_with_scheduler(scheduler_type: str, *, epochs: int = 6, warmup: int = 2):
    from llm.training.core.config import Config

    config = Config()
    config.training.scheduler_type = scheduler_type
    config.training.epochs = epochs
    config.training.warmup_epochs = warmup
    config.training.lr = 1e-3
    task = RewardTask.__new__(RewardTask)
    task.config = config
    return task


@pytest.mark.parametrize("scheduler_type", ["step", "cosine", "plateau"])
def test_build_scheduler_honours_each_advertised_type(scheduler_type):
    """Every advertised ``scheduler_type`` must return a real scheduler.

    A config that names a scheduler but builds none trains at a constant LR with
    nothing in the logs to say so — the failure this file's plateau branch was
    written for.
    """
    task = _task_with_scheduler(scheduler_type)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)

    scheduler = task.build_scheduler(optimizer)

    assert scheduler is not None, f"scheduler_type={scheduler_type!r} built nothing"
    # With ``warmup_epochs > 0`` the main scheduler must be WRAPPED, not returned
    # bare: a bare scheduler trains the first epochs at the full LR, so the
    # warmup silently does nothing. Plateau is the exception -- it is not an
    # LRScheduler and cannot compose with LinearLR.
    if scheduler_type == "plateau":
        expected = torch.optim.lr_scheduler.ReduceLROnPlateau
        assert isinstance(scheduler, expected), f"got {type(scheduler).__name__}"
    else:
        assert isinstance(scheduler, torch.optim.lr_scheduler.SequentialLR), (
            f"scheduler_type={scheduler_type!r} returned {type(scheduler).__name__}, "
            "so the configured warmup was dropped"
        )


def test_build_scheduler_returns_none_for_an_unknown_type():
    """An unrecognised name falls back to a constant LR, deliberately."""
    task = _task_with_scheduler("not-a-real-scheduler")
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)

    assert task.build_scheduler(optimizer) is None


def test_build_scheduler_without_warmup_returns_the_main_scheduler():
    """With ``warmup_epochs == 0`` the warmup wrapper must be skipped entirely."""
    task = _task_with_scheduler("cosine", warmup=0)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)

    scheduler = task.build_scheduler(optimizer)

    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR), (
        f"expected the bare cosine scheduler, got {type(scheduler).__name__}"
    )


def test_build_criterion_is_the_identity():
    """The loss is computed inside ``train_step``, so the criterion is a passthrough."""
    task = RewardTask.__new__(RewardTask)

    assert isinstance(task.build_criterion(), torch.nn.Identity)
