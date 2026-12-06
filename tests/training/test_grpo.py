"""Tests for GRPO: group advantages, GRPO loss, and a CPU e2e."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as functional

import llm.training.tasks.builtin  # noqa: F401 - registers built-in tasks
from llm.training.task_registry import TASK_REGISTRY


def _config(**training):
    from llm.training.core.config import Config, DistributedConfig, ModelConfig, OptimizationConfig, TrainingConfig

    defaults = {
        "batch_size": 8,
        "epochs": 1,
        "num_samples": 8,
        "lr": 3e-3,
        "warmup_epochs": 0,
        "grpo_group_size": 4,
        "grpo_kl_beta": 0.01,
        "grpo_clip_eps": 0.2,
    }
    defaults.update(training)
    return Config(
        model=ModelConfig(vocab_size=32, hidden_size=24, num_layers=2, num_heads=2, max_seq_len=24),
        training=TrainingConfig(**defaults),
        optimization=OptimizationConfig(use_compile=False, use_amp=False, num_workers=0),
        distributed=DistributedConfig(parallel_strategy="ddp"),
    )


def test_group_advantages_normalizes_within_group():
    from llm.training.rlhf.grpo import group_advantages

    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    adv = group_advantages(rewards)
    assert adv.shape == rewards.shape
    # Each row is zero-mean (z-scores).
    assert torch.allclose(adv.mean(dim=-1), torch.zeros(2), atol=1e-5)
    # The rewarded response has the largest advantage within its group.
    assert torch.all(adv.argmax(dim=-1) == 0)


def test_grpo_loss_validates_config():
    from llm.training.rlhf.grpo import GRPOLoss

    with pytest.raises(ValueError, match="clip_eps"):
        GRPOLoss(clip_eps=1.5)
    with pytest.raises(ValueError, match="kl_beta"):
        GRPOLoss(kl_beta=-1.0)


def test_grpo_loss_zero_kl_and_clip_boundaries():
    from llm.training.rlhf.grpo import GRPOLoss

    # identical old/cur -> ratio 1 -> clip is a no-op; with kl_beta=0 the loss
    # is -mean(A)  (advantage already detached, so a positive advantage lowers loss).
    loss = GRPOLoss(clip_eps=0.0, kl_beta=0.0)
    lp = torch.zeros(4, 3)
    old = torch.zeros(4, 3)
    ref = torch.zeros(4, 3)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    out = loss(lp, old, ref, adv)
    assert torch.allclose(out, -adv.mean(), atol=1e-5)


def test_grpo_loss_clips_each_side_after_multiplying_by_the_advantage():
    """The clipped surrogate is ``min(r*A, clip(r)*A)``, not ``min(r, clip(r))*A``.

    The earlier version of this test asserted the second expression, building
    its expected value from the same wrong formula as the implementation — so
    it pinned the bug instead of catching it. ``clipped`` is bounded on both
    sides, which made ``min(ratio, clipped)`` reduce to ``min(ratio, 1+eps)``:
    the LOWER bound never applied, so a negative-advantage token was pushed
    away only until the ratio reached the floor. ``min`` and ``*A`` do not
    commute for ``A < 0``, and this batch — a negative advantage with a ratio
    far outside the band — is exactly where they disagree.
    """
    from llm.training.rlhf.grpo import GRPOLoss

    eps = 0.2
    loss = GRPOLoss(clip_eps=eps, kl_beta=0.0)
    cur = torch.tensor([[5.0, 5.0]])
    old = torch.tensor([[-5.0, -5.0]])  # ratio = e^10, far above 1 + eps
    ref = torch.zeros_like(cur)
    adv = torch.tensor([-1.0])

    ratio = torch.exp(cur - old)
    clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
    correct_surrogate = torch.min(ratio * adv.unsqueeze(-1), clipped * adv.unsqueeze(-1)).mean()

    assert loss(cur, old, ref, adv) == pytest.approx((-correct_surrogate).item(), abs=1e-4)
    # The distinction is not academic: the two formulas differ by 4x here.
    wrong_surrogate = (torch.min(ratio, clipped) * adv.unsqueeze(-1)).mean()
    assert (-correct_surrogate).item() != pytest.approx((-wrong_surrogate).item(), abs=1e-3)


@pytest.mark.parametrize(
    ("advantage", "ratio_value"),
    [(-1.0, 0.3), (-1.0, 0.5), (-1.0, 2.0), (-1.0, 5.0), (1.0, 0.3), (1.0, 5.0)],
)
def test_grpo_loss_matches_the_clipped_objective_across_the_band(advantage: float, ratio_value: float):
    """Every (sign, side-of-band) combination, against the paper's expression."""
    from llm.training.rlhf.grpo import GRPOLoss

    eps = 0.2
    loss = GRPOLoss(clip_eps=eps, kl_beta=0.0)
    cur = torch.full((1, 1), math.log(ratio_value))
    old = torch.zeros(1, 1)
    ref = torch.zeros(1, 1)
    adv = torch.tensor([advantage])

    ratio = torch.exp(cur - old)
    clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
    expected = -(torch.min(ratio * adv.unsqueeze(-1), clipped * adv.unsqueeze(-1)).mean())

    assert loss(cur, old, ref, adv) == pytest.approx(expected.item(), abs=1e-5)


def test_grpo_kl_penalty_matches_hand_computed_k3():
    """Pin the K3 KL estimator: mean(exp(ref - pol) - (ref - pol) - 1).

    With a zero advantage the surrogate term is exactly 0, so the returned
    loss must equal ``kl_beta * K3(q=pol || p=ref)`` computed independently.
    This guards against a silent rewrite of the KL estimator drifting the
    divergence it penalises (GRPO relies on it to hold the policy near the
    reference).
    """
    from llm.training.rlhf.grpo import GRPOLoss

    loss = GRPOLoss(clip_eps=0.2, kl_beta=1.0)
    ref = torch.tensor([[0.0, 1.0, -0.5]])
    pol = torch.tensor([[1.0, 0.5, 0.25]])
    adv = torch.zeros(ref.shape[0])  # every advantage 0 -> only the KL penalty survives
    diff = ref - pol
    expected = (torch.exp(diff) - diff - 1.0).mean().item()

    out = loss(pol, pol, ref, adv)  # old == cur -> ratio 1, unused against 0 advantage
    assert out == pytest.approx(expected, abs=1e-5)

    # Scaling: doubling kl_beta doubles the penalty term (surrogate still 0).
    assert GRPOLoss(clip_eps=0.2, kl_beta=2.0)(pol, pol, ref, adv) == pytest.approx(2 * expected, abs=1e-5)


def test_grpo_task_registered_and_builds():
    from llm.data.modules.grpo import GRPODataModule
    from llm.training.rlhf.grpo import GRPOLoss
    from llm.training.tasks.grpo_task import GRPOTask

    spec = TASK_REGISTRY.get("grpo")
    assert spec is not None
    assert spec.task_cls is GRPOTask
    config = _config()
    module = GRPODataModule(config)
    task = GRPOTask(config, module)
    assert isinstance(task.build_criterion(), GRPOLoss)


def test_grpo_datamodule_batch_and_group_rewards():
    from llm.data.modules.grpo import GRPODataModule

    config = _config()
    module = GRPODataModule(config)
    module.prepare_data()
    module.setup()
    assert module.response_tokens.shape == (8, 24)
    assert module.group_rewards.shape == (2, 4)
    loader, _ = module.train_dataloader(rank=0, world_size=1)
    batch = next(iter(loader))
    assert set(batch) == {"input_ids", "labels", "rewards"}
    assert batch["input_ids"].shape == (8, 24)
    # One reward-1 response per group (the target).
    assert batch["rewards"].reshape(2, 4).sum(dim=-1).tolist() == [1.0, 1.0]


def test_grpo_datamodule_rejects_distributed_world_size():
    """GRPO only composes with world_size=1.

    A ``DistributedSampler(shuffle=False)`` hands each rank the interleaved
    indices (``rank, rank+ws, ...``), so a multi-rank slice is not a set of
    whole groups — ``group_advantages`` would silently mix responses from
    different prompts. ``train_dataloader`` must reject world_size > 1 loudly.
    """
    from llm.data.modules.grpo import GRPODataModule

    config = _config()
    module = GRPODataModule(config)
    module.prepare_data()
    module.setup()
    assert module.train_dataset is not None
    with pytest.raises(ValueError, match="world_size=1"):
        module.train_dataloader(rank=0, world_size=2)


def test_grpo_datamodule_rejects_bad_batch_group_alignment():
    from llm.data.modules.grpo import GRPODataModule

    config = _config(batch_size=10, grpo_group_size=4)  # 10 % 4 != 0
    with pytest.raises(ValueError, match="multiple of grpo_group_size"):
        GRPODataModule(config)


def _group_reward_hits(model, module):
    model.eval()
    # Probe on the model's own device: the engine moved the model to CUDA but
    # this standalone probe feeds data-module tensors (CPU) directly — a
    # device-mismatch on GPU machines without the .to().
    response_tokens = module.response_tokens.to(next(model.parameters()).device)
    with torch.no_grad():
        logits = model(response_tokens)
        # Shifted next-token factorization, matching GRPOTask._per_token_log_probs
        #: logits[t] predicts response_tokens[t+1].
        shift_logits = logits[..., :-1, :].contiguous()
        shift_tokens = response_tokens[..., 1:].contiguous()
        lp = functional.log_softmax(shift_logits, -1).gather(-1, shift_tokens.unsqueeze(-1)).squeeze(-1).sum(-1)
    lp = lp.reshape(-1, module.group_size)
    return (lp.argmax(-1) == 0).float().mean().item()


def test_grpo_engine_improves_group_reward():
    """CPU e2e: GRPO raises the fraction of groups that favor the rewarded
    response (→ ~1), proving the group-relative objective works end-to-end.
    (The PRE-training fraction is a coin flip on a 2-group demo, so only the
    convergence is asserted.)"""
    from llm.data.modules.grpo import GRPODataModule
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.grpo_task import GRPOTask

    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = _config()
        module = GRPODataModule(config)
        module.prepare_data()
        module.setup()
        task = GRPOTask(config, module)
        engine = TrainingEngine(config=config, task=task, rank=0, world_size=1, data_module=module)

        before = _group_reward_hits(engine.model, module)
        losses = [engine._run_epoch(epoch) for epoch in range(40)]
        after = _group_reward_hits(engine.model, module)

        assert all(loss == loss for loss in losses)  # finite
        assert losses[-1] < losses[0], f"GRPO loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
        # The PRE-training group reward on a 2-group demo is a coin flip (each
        # group picks its argmax at chance, ~1/group_size) — NOT
        # deterministically "poor". The old `before < 0.5` asserted a premise
        # that only held under the unshifted metric. The real
        # invariants: loss decreases and the group reward CONVERGES to the
        # rewarded (fixed-random) target.
        assert after > 0.9, f"GRPO did not converge group reward: {before:.3f} -> {after:.3f}"
        assert after >= before
    finally:
        torch.set_num_threads(prev)


# --- the advantage normaliser must use the POPULATION std -------------------
#
# ``group_advantages`` divides by ``rewards.std(unbiased=False)``. Switching that
# to the sample std (``unbiased=True``) left all ten tests passing — verified —
# even though it changes the objective in two ways:
#   * a single-sample group gives std = NaN (the sample std divides by G-1 = 0),
#     poisoning every advantage in the batch;
#   * for larger groups the divisor is sqrt(G/(G-1)) larger, silently shrinking
#     every advantage by 15-29% for the usual G of 4-8.
# The GRPO paper and the reference implementations use the population std.


def test_a_single_sample_group_produces_zero_advantage_not_nan():
    """G=1 must yield 0: no spread means no signal, not an undefined z-score.

    The sample std divides by ``G-1``, so this is the case where the choice
    between the two conventions is not a scale difference but a NaN.
    """
    from llm.training.rlhf.grpo import group_advantages

    rewards = torch.tensor([[5.0]])  # one prompt, one sample
    advantages = group_advantages(rewards)

    assert not torch.isnan(advantages).any(), (
        "a single-sample group produced NaN; the normaliser is using the sample std"
    )
    assert torch.allclose(advantages, torch.zeros_like(advantages))


def test_the_advantage_scale_matches_the_population_std():
    """Pin the exact normalisation: (r - mean) / (population_std + eps)."""
    from llm.training.rlhf.grpo import group_advantages

    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    eps = 1e-4

    expected = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)
    actual = group_advantages(rewards, eps=eps)

    assert torch.allclose(actual, expected, atol=1e-6), (
        f"advantages {actual.tolist()} do not match the population-std normalisation {expected.tolist()}"
    )
    # And they must NOT match the sample-std form.
    sample_form = (rewards - rewards.mean()) / (rewards.std(unbiased=True) + eps)
    assert not torch.allclose(actual, sample_form, atol=1e-3), (
        "the advantages match the SAMPLE-std form; the population std is the documented choice"
    )


def test_every_group_is_centred_at_zero():
    """Z-scoring is only meaningful if each group's mean advantage is 0."""
    from llm.training.rlhf.grpo import group_advantages

    torch.manual_seed(0)
    for group_size in (2, 4, 8):
        rewards = torch.randn(3, group_size)
        advantages = group_advantages(rewards)
        assert torch.allclose(advantages.mean(dim=-1), torch.zeros(3), atol=1e-6), (
            f"group_size={group_size}: group means are {advantages.mean(dim=-1).tolist()}, not 0"
        )
        assert not torch.isnan(advantages).any()


def test_a_constant_group_yields_zero_advantage():
    """All-equal rewards carry no information; the advantages must all be 0."""
    from llm.training.rlhf.grpo import group_advantages

    rewards = torch.full((2, 4), 3.0)
    advantages = group_advantages(rewards)

    assert torch.allclose(advantages, torch.zeros_like(advantages)), (
        f"a constant reward group produced {advantages.tolist()} instead of zeros"
    )


# --- _per_token_log_probs: the shift and its guard -------------------------
#
# The docstring calls out the exact bug this prevents: gathering ``ids[t]`` from
# ``logits[t]`` instead of the shifted pair lets the model inflate the objective
# by copying its own input tokens (the embedding leaks through the residual
# stream) and adds a spurious t=0 "self-prediction" term. The SFT and DPO tasks
# each pin their equivalent guard; this one had no test at all.


def test_per_token_log_probs_is_the_shifted_next_token_distribution():
    """``logits[t]`` must score ``ids[t+1]``, never ``ids[t]``."""
    import torch
    from torch.nn import functional as functional

    from llm.training.tasks.grpo_task import GRPOTask

    torch.manual_seed(0)
    logits = torch.randn(1, 4, 6)
    ids = torch.tensor([[0, 1, 2, 3]])

    got = GRPOTask._per_token_log_probs(logits, ids)

    want = functional.log_softmax(logits[..., :-1, :], dim=-1).gather(-1, ids[..., 1:].unsqueeze(-1)).squeeze(-1)
    assert got.shape == (1, 3), f"one score per SHIFTED position, got {tuple(got.shape)}"
    assert torch.allclose(got, want), "the shift does not match gathering ids[..., 1:] from logits[..., :-1]"

    # And it is genuinely NOT the un-shifted factorization.
    unshifted = functional.log_softmax(logits, dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    assert unshifted.shape[-1] != got.shape[-1], (
        "the un-shifted form has a different width, so this test could not tell them apart"
    )


def test_per_token_log_probs_refuses_a_single_token_sequence():
    """A length-1 sequence has no next token, so a score would be fabricated."""
    import torch

    from llm.training.tasks.grpo_task import GRPOTask

    logits = torch.randn(2, 1, 5)
    ids = torch.tensor([[1], [2]])

    with pytest.raises(ValueError, match="sequence length must be > 1"):
        GRPOTask._per_token_log_probs(logits, ids)
