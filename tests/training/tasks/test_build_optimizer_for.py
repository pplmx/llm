"""``TrainingTask.build_optimizer_for`` — the ZeRO Stage-1 parameter-subset entry.

ZeRO partitions optimizer state across ranks, so the engine needs an optimizer
built over ONLY the current rank's owned parameters while keeping the task's own
hyperparameters. The default routes them through ``build_optimizer`` by wrapping
them in ``_ParameterCollection``. Neither the helper nor the routing had a test,
even though ``engine.py`` calls it for every ZeRO Stage-1 run.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.data.modules.text import TextDataModule
from llm.training.core.config import Config
from llm.training.tasks.lm_task import LanguageModelingTask


def _task() -> LanguageModelingTask:
    config = Config()
    config.training.lr = 1e-3
    return LanguageModelingTask(config, TextDataModule(config))


def test_the_optimizer_covers_exactly_the_parameters_passed_in():
    """A subset optimizer must not quietly adopt the whole model."""
    task = _task()
    model = nn.Linear(4, 2)
    owned = list(model.parameters())[:1]  # ZeRO rank owns a SHARD, not everything

    optimizer = task.build_optimizer_for(owned)

    covered = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(covered) == 1, f"expected the 1 owned parameter, got {len(covered)}"
    assert covered[0] is owned[0], "the optimizer must hold the SAME parameter objects, not copies"


def test_the_optimizer_keeps_the_task_hyperparameters():
    """Routing through ``build_optimizer`` must preserve lr/weight_decay."""
    task = _task()
    task.config.training.lr = 5e-4
    task.config.training.weight_decay = 0.1
    params = list(nn.Linear(4, 2).parameters())

    optimizer = task.build_optimizer_for(params)

    group = optimizer.param_groups[0]
    assert group["lr"] == 5e-4, f"lr was not preserved: {group['lr']}"
    assert group["weight_decay"] == 0.1, f"weight_decay was not preserved: {group['weight_decay']}"


def test_gradients_reach_the_owned_parameters_through_the_wrapper():
    """The subset must be genuinely trainable, not just registered.

    ``_ParameterCollection`` exists so ``model.parameters()`` inside
    ``build_optimizer`` sees them; a wrapper that registered copies would leave
    the real tensors without gradients and training would silently do nothing.
    """
    task = _task()
    model = nn.Linear(4, 2)
    owned = list(model.parameters())

    optimizer = task.build_optimizer_for(owned)
    model(torch.randn(3, 4)).sum().backward()
    optimizer.step()

    assert all(p.grad is not None for p in owned), "no gradient reached an owned parameter"


def test_an_empty_parameter_set_yields_an_optimizer_with_no_parameters():
    """ZeRO can hand a rank nothing; the result is an empty but VALID optimizer.

    Measured rather than assumed: ``build_optimizer_for([])`` returns one
    param_group holding zero parameters instead of raising, because
    ``_ParameterCollection([])`` is a well-formed empty module. Pinning it means
    a change to that behaviour is a deliberate decision rather than a surprise
    during the first step of a ZeRO run -- and the engine's own guard decides
    whether a rank with no state should proceed.
    """
    task = _task()

    optimizer = task.build_optimizer_for([])

    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["params"] == [], "an empty subset must stay empty"
    # And stepping it is a no-op rather than an error.
    optimizer.step()
