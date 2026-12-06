"""GRPO's frozen KL reference must survive a checkpoint round trip.

``build_model`` snapshots the reference BEFORE the engine loads a checkpoint into
the policy, so without persisting it a resumed run computes the KL penalty
against a random model — measured as the reason DPO's equivalent fix exists. The
save/load pair here had no test and ``GRPO_REF_MODEL_STATE_KEY`` was never
referenced from tests/ at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.training.tasks.grpo_task import GRPO_REF_MODEL_STATE_KEY, GRPOTask


def _task_with_reference(values: list[float]) -> GRPOTask:
    task = GRPOTask.__new__(GRPOTask)
    reference = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        reference.weight.copy_(torch.tensor(values).reshape(1, 2))
    for param in reference.parameters():
        param.requires_grad_(False)
    task._reference = reference
    task._ref_from_checkpoint = False
    return task


def test_get_checkpoint_state_snapshots_the_reference_to_cpu():
    """The sidecar is device-neutral, so a GPU run's state must load on CPU."""
    task = _task_with_reference([1.0, 2.0])

    state = task.get_checkpoint_state()

    assert state is not None
    payload = state[GRPO_REF_MODEL_STATE_KEY]
    assert payload, "the reference state dict must not be empty"
    for name, tensor in payload.items():
        assert tensor.device.type == "cpu", f"{name} is on {tensor.device}, not cpu"
        assert not tensor.requires_grad, f"{name} carries a gradient into the sidecar"
        # The snapshot must be a COPY: a view into the live reference would keep
        # tracking it after the policy is resumed into different weights.
        assert tensor.data_ptr() != next(iter(task._reference.parameters())).data_ptr() or name != "weight"


def test_get_checkpoint_state_is_none_without_a_reference():
    """No reference built (a bench path) means nothing to persist."""
    task = GRPOTask.__new__(GRPOTask)
    task._reference = None

    assert task.get_checkpoint_state() is None


def test_a_round_trip_restores_the_exact_reference_weights():
    """Saving then loading must reproduce the frozen policy bit for bit."""
    saved = _task_with_reference([1.0, 2.0])
    state = saved.get_checkpoint_state()

    fresh = _task_with_reference([0.0, 0.0])  # a fresh run's own snapshot
    assert not torch.equal(fresh._reference.weight, saved._reference.weight)

    fresh.load_checkpoint_state(state)

    assert torch.equal(fresh._reference.weight, saved._reference.weight), (
        "the restored reference does not match the saved one, so a resumed run would "
        "compute KL against a different policy"
    )
    assert fresh._ref_from_checkpoint is True, "the restored flag must record that this came from disk"
    assert not any(p.requires_grad for p in fresh._reference.parameters()), "the reference must stay frozen"


def test_loading_without_a_reference_is_a_no_op():
    """A checkpoint that carries no reference must not crash the resume."""
    task = GRPOTask.__new__(GRPOTask)
    task._reference = None

    task.load_checkpoint_state({GRPO_REF_MODEL_STATE_KEY: {"weight": torch.zeros(1, 2)}})


def test_loading_an_empty_or_missing_state_is_a_no_op():
    """``None`` and ``{}`` both mean "this checkpoint has nothing to restore"."""
    task = _task_with_reference([3.0, 4.0])
    before = task._reference.weight.detach().clone()

    task.load_checkpoint_state(None)
    task.load_checkpoint_state({})

    assert torch.equal(task._reference.weight, before)
    assert task._ref_from_checkpoint is False
