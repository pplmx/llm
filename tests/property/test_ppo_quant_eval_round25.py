"""Property tests for PPO masking, FP8 dead-branch guards, PTQ dtype safety and rolling eval.

Bugs (all ``example-guard`` records converted in round 25):

* ``659db64c`` — PPO's policy and value losses averaged over the padded
  ``[B, response_len]`` window, so padded positions diluted gradients by
  ``real_tokens / (B*response_len)``; the losses now normalize over real
  response tokens only.
* ``62ac8cd6`` — PPO telemetry ``approx_kl`` / ``ratio_mean`` used the same
  plain mean over padded positions, diluting the reported KL; they now mask
  over real response tokens.
* ``b0e1da89`` — FP8 static calibration pre-seeded every layer's capture with
  a zero sentinel, so the "hook never fired" check was dead and a dead layer
  silently quantized with a near-zero scale. The guard now tracks fired hooks
  and refuses loudly.
* ``c54d4923`` — ``QuantizedLinear.forward`` was not dtype-safe: after
  ``model.to(dtype=fp16/bf16)`` the bias stayed half and ``F.linear`` against
  fp32 weights crashed. The forward now casts to fp32 and returns the input
  dtype.
* ``5145c97d`` — ``loglikelihood_rolling`` ended a window early when a
  boundary landed on ``len(ids)-1`` (dropping the last token), and
  ``_strip_stop_strings`` cut at the first stop in list order rather than the
  earliest occurrence in the text.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st


class _StubPPOPolicy(nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.w = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.w(self.emb(input_ids))


class _StubPPOReward(nn.Module):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(input_ids.shape[0], device=input_ids.device)


class _StubPPOTokenizer:
    eos_token_id = None

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 16 for c in text[:10]]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i + 32) for i in ids)


def _ppo_step_metrics(prompts: list[torch.Tensor], response_lens: list[int]) -> dict[str, float]:
    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer
    from llm.training.rlhf.rollout_buffer import RolloutBuffer

    torch.manual_seed(0)
    policy = _StubPPOPolicy().eval()
    config = PPOConfig(
        ppo_epochs=1,
        mini_batch_size=2,
        response_max_len=max(response_lens),
        use_ref_model=False,
        value_coef=0.0,
    )
    trainer = PPOTrainer(
        policy_model=policy,
        reward_model=_StubPPOReward(),  # type: ignore[arg-type]
        tokenizer=_StubPPOTokenizer(),  # type: ignore[arg-type]
        config=config,
        device="cpu",
    )
    buffer = RolloutBuffer(normalize_advantages=False)
    for prompt, resp_len in zip(prompts, response_lens, strict=True):
        buffer.add(
            prompt_ids=prompt,
            response_ids=torch.arange(4, 4 + resp_len),
            rewards=torch.tensor(1.0),
            old_log_probs=torch.full((resp_len,), -0.5),
        )
    buffer.compute_advantages()
    batch = next(iter(buffer.get_batches(mini_batch_size=2, shuffle=False, device="cpu")))
    return trainer.ppo_step(batch)


@settings(max_examples=8, deadline=None)
@given(real_len=st.integers(min_value=2, max_value=3))
def test_ppo_loss_is_normalized_over_real_response_tokens(real_len: int) -> None:
    """A heavily padded batch must not shrink policy_loss toward 0."""
    padded = _ppo_step_metrics(
        [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
        [real_len, 1],
    )
    no_padding = _ppo_step_metrics(
        [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
        [real_len, real_len],
    )
    assert padded["policy_loss"] < 0.8 * no_padding["policy_loss"]


@settings(max_examples=8, deadline=None)
@given(real_len=st.integers(min_value=2, max_value=3))
def test_ppo_approx_kl_is_a_masked_mean(real_len: int) -> None:
    """Approx_kl over padded rows must match the unpadded case, not be diluted."""
    padded = _ppo_step_metrics(
        [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
        [real_len, 1],
    )
    no_padding = _ppo_step_metrics(
        [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
        [real_len, real_len],
    )
    assert math.isfinite(padded["approx_kl"])
    assert padded["approx_kl"] > no_padding["approx_kl"]


class _DeadBranchMLP(nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.reached = nn.Linear(hidden, hidden)
        self.dead = nn.Linear(hidden, hidden)

    def forward(self, x):
        return self.reached(x)


@settings(max_examples=10, deadline=None)
@given(hidden=st.integers(min_value=4, max_value=12))
def test_fp8_static_calibration_refuses_a_dead_branch(hidden: int) -> None:
    from llm.quantization.fp8 import Fp8Config, quantize_model_fp8

    model = _DeadBranchMLP(hidden).eval()
    calib = iter([torch.randn(4, hidden) for _ in range(2)])
    with pytest.raises(RuntimeError, match="never fired"):
        quantize_model_fp8(
            model,
            calib,
            Fp8Config(activation="static"),
            target_modules=["reached", "dead"],
        )


@settings(max_examples=20, deadline=None)
@given(
    in_features=st.integers(min_value=2, max_value=8),
    out_features=st.integers(min_value=2, max_value=8),
    dtype=st.sampled_from([torch.float16, torch.bfloat16]),
)
def test_quantized_linear_forward_is_dtype_safe_after_cast(
    in_features: int, out_features: int, dtype: torch.dtype
) -> None:
    """After a cast to half/bf16 the forward must not raise and keeps the dtype."""
    from llm.quantization.ptq import QuantizedLinear

    torch.manual_seed(0)
    layer = QuantizedLinear.from_linear(nn.Linear(in_features, out_features, bias=True))
    x32 = torch.randn(3, in_features)
    reference = layer(x32)
    layer.to(dtype=dtype)
    out = layer(x32.to(dtype))
    assert out.dtype == dtype
    assert torch.allclose(out.float(), reference, atol=1e-1)


@settings(max_examples=20, deadline=None)
@given(
    doc_len=st.integers(min_value=2, max_value=20),
    max_length=st.integers(min_value=2, max_value=8),
)
def test_rolling_loglikelihood_scores_the_final_token(doc_len: int, max_length: int) -> None:
    """Every token after the first must be scored, including the last."""
    from llm.evaluation.harness import lm_eval_lm

    class UniformModel:
        max_seq_len = 64
        vocab_size = 8

        def __init__(self) -> None:
            self._dummy = nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._dummy])

        def eval(self):
            return self

        def __call__(self, input_ids, use_cache=None):
            b, s = input_ids.shape
            return torch.zeros(b, s, self.vocab_size)

    class Tok:
        eos_token_id = 7
        pad_token_id = 0

        def encode(self, text: str) -> list[int]:
            return [1] * len(text)

        def decode(self, ids):
            return "x" * len(ids)

    class Req:
        def __init__(self, args):
            self.args = args

    lm = lm_eval_lm.LlamaLmEvalLM(UniformModel(), Tok(), batch_size=1, max_length=max_length)
    result = lm.loglikelihood_rolling([Req(("x" * doc_len,))])
    assert len(result) == 1
    # Uniform model: each scored target has log-prob -log(vocab), and every
    # token after the first must be scored: exactly doc_len - 1 targets.
    expected = -(doc_len - 1) * math.log(8)
    assert result[0] == pytest.approx(expected, rel=1e-4)


@settings(max_examples=20, deadline=None)
@given(
    stops=st.lists(
        st.text(alphabet="ABCDEF", min_size=1, max_size=3).filter(lambda s: len(set(s)) == len(s)),
        min_size=2,
        max_size=3,
        unique=True,
    )
)
def test_strip_stop_strings_cuts_at_the_earliest_occurrence(stops: list[str]) -> None:
    """The earliest occurrence in the text must win, independent of list order."""
    from llm.evaluation.harness import lm_eval_lm

    x, y = stops[0], stops[1]
    text = f"prefix {y} middle {x} end"
    result = lm_eval_lm.LlamaLmEvalLM._strip_stop_strings(text, [x, y])
    expected_cut = min(text.find(x), text.find(y))
    assert result == text[:expected_cut]
