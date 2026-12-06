"""DPO's frozen reference: persistence and the two resume cases.

``build_model`` snapshots the reference BEFORE the engine loads a checkpoint into
the policy, and the checkpoint never carried the reference, so a resumed run
otherwise computes log-ratios against a random model (the deep-dive finding this
fix records). ``REF_MODEL_STATE_KEY`` was never referenced from tests/ at all,
even though this is where the problem was first found -- the GRPO copy was
tested before the original.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from llm.training.tasks.dpo_task import REF_MODEL_STATE_KEY, DPOTask


def _task(values: list[float]) -> DPOTask:
    task = DPOTask.__new__(DPOTask)
    reference = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        reference.weight.copy_(torch.tensor(values).reshape(1, 2))
    for param in reference.parameters():
        param.requires_grad_(False)
    task.ref_model = reference
    task._ref_from_checkpoint = False
    return task


def test_get_checkpoint_state_snapshots_the_reference_as_a_cpu_copy():
    """Device-neutral and a COPY: a view would keep tracking the live reference."""
    task = _task([1.0, 2.0])

    state = task.get_checkpoint_state()

    assert state is not None
    payload = state[REF_MODEL_STATE_KEY]
    weight = payload["weight"]
    assert weight.device.type == "cpu"
    assert not weight.requires_grad, "a gradient must not reach the sidecar"
    assert weight.data_ptr() != task.ref_model.weight.data_ptr(), (
        "the snapshot aliases the live reference, so it would change after resume"
    )
    assert torch.equal(weight, task.ref_model.weight)


def test_get_checkpoint_state_is_none_without_a_reference():
    task = DPOTask.__new__(DPOTask)
    task.ref_model = None

    assert task.get_checkpoint_state() is None


def test_a_round_trip_restores_the_reference_and_marks_it_restored():
    saved = _task([1.0, 2.0])
    state = saved.get_checkpoint_state()

    fresh = _task([0.0, 0.0])
    fresh.load_checkpoint_state(state)

    assert torch.equal(fresh.ref_model.weight, saved.ref_model.weight)
    assert fresh._ref_from_checkpoint is True


def test_loading_without_a_reference_or_state_is_a_no_op():
    task = _task([3.0, 4.0])
    before = task.ref_model.weight.detach().clone()

    task.load_checkpoint_state(None)
    task.load_checkpoint_state({})

    assert torch.equal(task.ref_model.weight, before)
    assert task._ref_from_checkpoint is False


def test_resuming_from_a_plain_checkpoint_syncs_the_reference_to_the_policy():
    """An SFT/base checkpoint carries no DPO reference, so the policy IS the base."""
    task = _task([9.0, 9.0])
    policy = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        policy.weight.copy_(torch.tensor([[5.0, 6.0]]))

    task.on_checkpoint_loaded(policy)

    assert torch.equal(task.ref_model.weight, policy.weight), (
        "the reference must adopt the loaded base policy when no DPO reference was persisted"
    )


def test_resuming_from_a_mid_dpo_checkpoint_keeps_the_restored_reference():
    """The restored ORIGINAL base must survive: overwriting it with the moved
    policy would silently corrupt every later log-ratio."""
    saved = _task([1.0, 2.0])
    state = saved.get_checkpoint_state()

    task = _task([0.0, 0.0])
    task.load_checkpoint_state(state)
    restored = task.ref_model.weight.detach().clone()

    moved_policy = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        moved_policy.weight.copy_(torch.tensor([[7.0, 8.0]]))
    task.on_checkpoint_loaded(moved_policy)

    assert torch.equal(task.ref_model.weight, restored), (
        "on_checkpoint_loaded overwrote a checkpoint-restored reference with the moved policy"
    )


def test_on_checkpoint_loaded_without_a_reference_is_a_no_op():
    task = DPOTask.__new__(DPOTask)
    task.ref_model = None
    task._ref_from_checkpoint = False

    task.on_checkpoint_loaded(nn.Linear(2, 1, bias=False))
