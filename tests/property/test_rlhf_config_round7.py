"""Property tests for PPO bookkeeping and the plateau-schedule warning.

Bugs:

* ``496663d3`` — ``RolloutBuffer`` normalized advantages with ``.std()``, whose
  default ``unbiased=True`` divides by ``N - 1`` and returns NaN for a
  single-element buffer (one sample, one-token response — the degenerate tail of
  a small rollout). Measured: ``advantages == [nan]`` and a NaN PPO loss, so the
  whole update was NaN.
* ``11790747`` — ``scheduler_type='plateau'`` with ``run_validation=False`` fed
  ``ReduceLROnPlateau`` the TRAINING loss. Measured over 10 epochs the LR never
  moved once, so a config that looked like a plateau schedule was inert.
* ``5267f4f9`` — the KL penalty masked with the UNSHIFTED response mask: state
  ``k`` predicts token ``k+1``, so the states predicting response tokens are
  ``[prompt_len - 1, total_len - 1)``. The one-position error covered the state
  after the last response token and skipped the first one's predictor.
* ``4a7d628c`` — a QAT resume recorded nothing about the quantizer precision.
  ``FakeQuantLinear.bits`` lives on the module, so resuming at a different
  ``qat_bits`` loaded cleanly and then computed something else (measured max
  |delta| 0.13).
"""

from __future__ import annotations

import logging
import types
from typing import Any

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.training.core.config import Config
from llm.training.core.engine import TrainingEngine
from llm.training.rlhf.ppo_trainer import PPOTrainer
from llm.training.rlhf.rollout_buffer import RolloutBuffer

_LOGGER = "llm.training.core.config"


@settings(max_examples=40, deadline=None)
@given(
    reward=st.floats(min_value=-2.0, max_value=2.0),
    num_samples=st.integers(min_value=1, max_value=3),
    response_len=st.integers(min_value=1, max_value=3),
)
def test_advantage_normalization_stays_finite_for_a_single_element(
    reward: float, num_samples: int, response_len: int
) -> None:
    """``.std()``'s ``unbiased=True`` made a one-element buffer raise NaN."""
    buffer = RolloutBuffer(normalize_advantages=True)
    for _ in range(num_samples):
        buffer.add(
            prompt_ids=torch.tensor([1]),
            response_ids=torch.arange(response_len) + 2,
            rewards=torch.tensor([reward]),
            old_log_probs=torch.zeros(response_len),
        )
    buffer.compute_advantages()
    for sample in buffer.samples:
        assert sample.advantages is not None
        assert torch.isfinite(sample.advantages).all(), f"NaN advantages for {num_samples}x{response_len}"

    if num_samples * response_len == 1:
        assert float(buffer.samples[0].advantages[0]) == 0.0


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    scheduler_type=st.sampled_from(["cosine", "step", "plateau"]),
    run_validation=st.booleans(),
)
def test_plateau_schedule_warns_without_validation(
    scheduler_type: str, run_validation: bool, caplog: pytest.LogCaptureFixture
) -> None:
    from llm.training.core.config import TrainingConfig

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        TrainingConfig(scheduler_type=scheduler_type, run_validation=run_validation)
    warned = [record for record in caplog.records if "plateau" in record.getMessage()]
    assert bool(warned) is (scheduler_type == "plateau" and not run_validation)


class _FixedLogits(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _ = input_ids
        return self.logits


@settings(max_examples=30, deadline=None)
@given(
    prompt_len=st.integers(min_value=1, max_value=3),
    response_len=st.integers(min_value=1, max_value=3),
    vocab=st.sampled_from([3, 4]),
    noise=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=64,
        max_size=64,
    ),
)
def test_kl_masks_the_states_that_predict_response_tokens(
    prompt_len: int, response_len: int, vocab: int, noise: list[float]
) -> None:
    total = prompt_len + response_len + 1
    values = torch.tensor(noise, dtype=torch.float32)
    policy_logits = values[: total * vocab].reshape(1, total, vocab)
    ref_logits = values[total * vocab : 2 * total * vocab].reshape(1, total, vocab)
    trainer = types.SimpleNamespace(
        ref_model=_FixedLogits(ref_logits),
        policy=_FixedLogits(policy_logits),
        device=torch.device("cpu"),
    )
    input_ids = torch.zeros(1, total, dtype=torch.long)
    attention_mask = torch.ones(1, total, dtype=torch.long)
    response_mask = torch.zeros(1, total, dtype=torch.long)
    response_mask[0, prompt_len : prompt_len + response_len] = 1

    actual = float(
        PPOTrainer.compute_kl_penalty(trainer, input_ids, attention_mask, response_mask).item()  # type: ignore[arg-type]
    )

    policy_lp = torch.log_softmax(policy_logits, dim=-1)
    ref_lp = torch.log_softmax(ref_logits, dim=-1)
    kl = (policy_lp.exp() * (policy_lp - ref_lp)).sum(dim=-1)
    state_mask = response_mask[:, 1:]
    expected = float(((kl[:, :-1] * state_mask).sum() / state_mask.sum().clamp(min=1)).item())
    assert actual == pytest.approx(expected, rel=1e-5, abs=1e-6)


@settings(max_examples=20, deadline=None)
@given(
    use_qat=st.booleans(),
    qat_bits=st.sampled_from([4, 8]),
    quant_activation=st.booleans(),
    targets=st.lists(st.sampled_from(["q_proj", "v_proj", "fc1"]), max_size=3),
)
def test_a_qat_resume_records_the_quantizer_signature(
    use_qat: bool, qat_bits: int, quant_activation: bool, targets: list[str]
) -> None:
    config: Any = Config()
    config.training.use_qat = use_qat
    config.training.qat_bits = qat_bits
    config.training.qat_quant_activation = quant_activation
    config.training.qat_target_modules = targets
    state = TrainingEngine.get_checkpoint_state(types.SimpleNamespace(config=config, global_step=3, batches_seen=7))
    assert isinstance(state, dict)
    assert state["engine.global_step"] == 3
    assert state["engine.batches_seen"] == 7
    assert "engine.rng_state" in state
    if use_qat:
        signature = state["engine.qat_signature"]
        assert signature["bits"] == qat_bits
        assert signature["quant_activation"] is quant_activation
        assert signature["target_modules"] == targets
    else:
        assert "engine.qat_signature" not in state
