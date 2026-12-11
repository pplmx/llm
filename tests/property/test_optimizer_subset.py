"""Property tests for the ZeRO parameter-subset optimizer entry point.

Bug (guard ``zero-subset-optimizer``, commit from the audit series):
``build_optimizer_for`` is how ZeRO Stage-1 builds an optimizer over only the
parameters this rank owns. It routed the caller's subset through
``build_optimizer`` by wrapping it in ``_ParameterCollection``; the mutation
replaces that wrap with a freshly constructed ``nn.Linear(8, 8)`` — an
optimizer over the WRONG parameters, which would silently train a throwaway
module while the real shard never updated.

The property: for every subset of a model's parameters, the optimizer holds
exactly those parameter objects, and a step changes them and nothing else.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.data.modules.text import TextDataModule
from llm.training.core.config import Config
from llm.training.tasks.lm_task import LanguageModelingTask


def _task() -> LanguageModelingTask:
    config = Config()
    config.training.lr = 1e-2
    return LanguageModelingTask(config, TextDataModule(config))


@settings(max_examples=30, deadline=None)
@given(indices=st.lists(st.integers(min_value=0, max_value=1), min_size=1, max_size=2, unique=True))
def test_the_subset_optimizer_covers_exactly_the_given_parameters(indices: list[int]) -> None:
    task = _task()
    model = torch.nn.Linear(4, 4)
    params = list(model.parameters())
    owned = [params[index] for index in indices]

    optimizer = task.build_optimizer_for(owned)
    covered = [param for group in optimizer.param_groups for param in group["params"]]

    assert len(covered) == len(owned), f"expected {len(owned)} owned parameters, optimizer covers {len(covered)}"
    for actual, expected in zip(covered, owned, strict=True):
        assert actual is expected, "the optimizer must hold the SAME parameter objects, not copies"
    assert optimizer.param_groups[0]["lr"] == 1e-2

    before = {id(param): param.detach().clone() for param in params}
    loss = sum(param.sum() for param in owned)
    loss.backward()
    optimizer.step()
    for param in params:
        changed = not torch.equal(param.detach(), before[id(param)])
        assert changed == any(param is owned_param for owned_param in owned), (
            "a parameter outside the owned subset was updated, or an owned one was not"
        )
