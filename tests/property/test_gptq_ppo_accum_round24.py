"""Property tests for GPTQ group-size/per-row scales, PPO reward normalization and accumulation tail.

Bugs (all ``example-guard`` records converted in round 24):

* ``9155ec9e`` — GPTQ/AWQ accepted a group_size that does not divide
  ``in_features`` (only ``blocksize % group_size`` was checked), which crashed
  later in packing with a broadcast/reshape error. Both quantizers now reject a
  non-divisible effective group size at construction.
* ``97f70cdc`` — ``AWQConfig(sym=False)`` / ``GPTQConfig(sym=False)``
  constructed fine and only failed deep inside calibration; both now raise
  ``NotImplementedError`` at config construction.
* ``9f015fbd`` — PPO's reward normalisation used ``.std()`` (unbiased, N-1),
  so a batch with a single reward produced NaN rewards that flowed into GAE.
  The normaliser now uses the population std.
* ``4e978cee`` — a partial gradient-accumulation tail window only accumulated
  ``window_count/accum_steps`` of a global batch, silently shrinking the
  effective LR on that step. The engine now re-scales the tail gradient by
  ``accum_steps / accum_counter``.
* ``f833405c`` — GPTQ's in-loop group scale was a whole-group scalar while the
  stored dequant scales are per output row; rows below the group max were
  quantized too coarsely. The in-loop scale is now per output row.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=30, deadline=None)
@given(
    in_features=st.sampled_from([16, 24, 30, 32]),
    group_size=st.sampled_from([3, 5, 7, 9, 16, 32]),
)
def test_gptq_rejects_a_group_size_that_does_not_divide_in_features(in_features: int, group_size: int) -> None:
    from llm.quantization.gptq import GPTQConfig, GPTQQuantizer

    gs = min(group_size, in_features)
    if in_features % gs == 0 and group_size <= 32:
        return
    layer = torch.nn.Linear(in_features, 4)
    config = GPTQConfig(bits=8, group_size=group_size, blocksize=group_size)
    with pytest.raises(ValueError, match="must divide in_features"):
        GPTQQuantizer(layer, config)


@settings(max_examples=20, deadline=None)
@given(
    in_features=st.sampled_from([16, 24, 30, 32]),
    group_size=st.sampled_from([3, 5, 7, 9]),
)
def test_awq_rejects_a_group_size_that_does_not_divide_in_features(in_features: int, group_size: int) -> None:
    from llm.quantization.awq import AWQConfig, AWQQuantizer

    gs = min(group_size, in_features)
    if in_features % gs == 0:
        return
    layer = torch.nn.Linear(in_features, 4)
    with pytest.raises(ValueError, match="must divide in_features"):
        AWQQuantizer(layer, AWQConfig(bits=8, group_size=group_size))


def test_gptq_and_awq_configs_reject_asymmetric_at_construction() -> None:
    from llm.quantization.awq import AWQConfig
    from llm.quantization.gptq import GPTQConfig

    with pytest.raises(NotImplementedError, match="Asymmetric GPTQ"):
        GPTQConfig(sym=False)
    with pytest.raises(NotImplementedError, match="Asymmetric AWQ"):
        AWQConfig(sym=False)


class _SmallTok:
    eos_token_id = None

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 100 for c in text[:10]]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i + 32) for i in ids)


def test_ppo_reward_normalization_is_finite_for_a_single_reward() -> None:
    """Single-reward PPO step must finish with finite metrics and loss."""
    from llm.models.decoder import DecoderModel
    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer
    from llm.training.tasks.reward_task import RewardModel
    from tests.support.models import decoder_model_kwargs

    kwargs = decoder_model_kwargs()
    kwargs["vocab_size"] = 100
    kwargs["max_seq_len"] = 64
    policy = DecoderModel(**kwargs)
    reward_model = RewardModel(policy)
    tokenizer = _SmallTok()
    config = PPOConfig(ppo_epochs=1, mini_batch_size=2, response_max_len=5, normalize_rewards=True)
    trainer = PPOTrainer(
        policy_model=policy,
        reward_model=reward_model,
        tokenizer=tokenizer,
        config=config,
        device="cpu",
    )
    metrics = trainer.train_step(["Hello"])
    assert torch.isfinite(torch.tensor(metrics["reward_mean"]))
    assert not torch.isnan(torch.tensor(metrics["loss"]))


@settings(max_examples=3, deadline=None)
@given(accum_steps=st.integers(min_value=2, max_value=4))
def test_partial_tail_gradient_is_rescaled_to_full_window(accum_steps: int) -> None:
    """The single-batch partial tail must be rescaled to the full-window scale."""
    from llm.training.core.callbacks import Callback
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.lm_task import LanguageModelingTask
    from tests.support.data import DummyLMDataModule

    class _Recorder(Callback):
        def __init__(self, engine: TrainingEngine) -> None:
            self._engine = engine
            self.norms: list[float] = []

        def on_optimizer_step(self, epoch: int, batch_idx: int, **kwargs) -> None:
            norm = 0.0
            for param in self._engine.model.parameters():
                if param.grad is not None:
                    norm += float(param.grad.detach().pow(2).sum())
            self.norms.append(norm**0.5)

    # accum_steps full windows + one extra batch -> partial tail of 1.
    num_samples = 2 * (accum_steps + 1)
    cfg = Config(
        model=ModelConfig(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=num_samples),
        optimization=OptimizationConfig(use_compile=False, use_amp=False, gradient_accumulation_steps=accum_steps),
    )
    cfg.distributed.backend = "gloo"
    dm = DummyLMDataModule(cfg)
    task = LanguageModelingTask(cfg, dm)
    engine = TrainingEngine(config=cfg, task=task, rank=0, world_size=1, data_module=dm, callbacks=[])
    recorder = _Recorder(engine)
    engine.callbacks.append(recorder)
    engine.run()
    full = recorder.norms[:-1]
    tail = recorder.norms[-1]
    mean_full = sum(full) / len(full)
    # Without the tail rescale the single-batch tail sits near
    # mean_full/accum_steps (measured ~0.47-0.70x); with it >= 1.4x.
    assert tail >= 1.0 * mean_full, f"tail {tail} vs full mean {mean_full}"


@settings(max_examples=15, deadline=None)
@given(
    in_f=st.sampled_from([8, 12, 16]),
    gs=st.sampled_from([2, 4]),
    seed=st.integers(min_value=0, max_value=50),
)
def test_gptq_group_quantization_uses_per_row_scales(in_f: int, gs: int, seed: int) -> None:
    """Per-group dequant reconstruction must stay close to the original weights.

    A whole-group scalar in the quantize loop mis-scales rows far below the
    group max, so the dequantized weight error explodes (~0.41 vs ~0.0007).
    """
    from llm.quantization.gptq import GPTQConfig, GPTQQuantizer

    if in_f % gs != 0:
        return
    torch.manual_seed(seed)
    out_f = 4
    layer = torch.nn.Linear(in_f, out_f, bias=False)
    with torch.no_grad():
        row_scale = torch.tensor([3.0 if i == 0 else 0.5 for i in range(out_f)]).unsqueeze(1)
        layer.weight.copy_(torch.randn(out_f, in_f) * row_scale)
    gen = torch.Generator().manual_seed(seed + 1)
    calib = torch.randn(32, in_f, generator=gen)
    config = GPTQConfig(bits=8, group_size=gs, blocksize=gs, act_order=False)
    quantizer = GPTQQuantizer(layer, config)
    quantizer.add_batch(calib)
    w_q, scales, _ = quantizer.quantize()
    assert scales.shape == (out_f, in_f // gs)

    recon = torch.zeros_like(layer.weight)
    for group in range(in_f // gs):
        start = group * gs
        recon[:, start : start + gs] = w_q[:, start : start + gs] * scales[:, group].unsqueeze(1)
    mean_abs_err = (recon - layer.weight.data).abs().mean().item()
    assert mean_abs_err < 0.05, f"per-group reconstruction error {mean_abs_err:.4f} too high"
