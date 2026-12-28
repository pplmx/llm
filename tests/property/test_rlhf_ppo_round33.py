"""Property tests for PPO raw returns, EOS rollout stop, context budget, raw log probs and target_kl stop.

Bugs (all ``example-guard`` records converted in round 33):

* ``1727b8eb`` — with ``normalize_advantages=True`` the buffer standardized
  ``sample.advantages`` in place and then built ``returns = normalized + value``,
  so the critic regressed to standardized targets while the next GAE bootstrap
  still consumed its raw output. Returns are now computed from the raw
  advantage before normalization.
* ``9e986320`` — PPO rollout checked ``hasattr(tokenizer, "eos_id")``, which is
  never true (tokenizers expose ``eos_token_id``), so rollouts never stopped at
  EOS and folded post-EOS junk into the training signal. The loop now stops at
  normalized EOS ids.
* ``7f1942c3`` — ``generate_responses`` used the full ``response_max_len`` even
  when the prompt left less positional context, driving learned-PE embeddings
  past the table. The budget is now capped to ``max_seq_len - prompt_len``.
* ``c5c1d424`` — ``old_log_probs`` were recorded under the temperature-scaled
  sampling distribution while ``ppo_step`` re-scores the raw policy, so the IS
  ratio mixed two differently-scaled distributions. Only the sampling
  distribution uses temperature now; logged log-probs are raw.
* ``f5b102bc`` — ``target_kl`` early stopping only broke the inner mini-batch
  loop, letting later ``ppo_epochs`` re-apply updates to the same diverged
  rollout. A breach now halts all epochs.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=10, deadline=None)
@given(
    rewards=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    values=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=4,
    ),
)
def test_ppo_returns_stay_raw_when_advantages_are_normalized(rewards: float, values: list[float]) -> None:
    """Returns must be raw_advantage + value, computed before normalization."""
    from llm.training.rlhf.rollout_buffer import RolloutBuffer

    vals = torch.tensor(values)
    buffer = RolloutBuffer(gae_lambda=1.0, gamma=1.0, normalize_advantages=True)
    buffer.add(
        prompt_ids=torch.tensor([1, 2]),
        response_ids=torch.arange(3, 3 + len(values), dtype=torch.long),
        rewards=torch.tensor(rewards),
        old_log_probs=torch.zeros(len(values)),
        values=vals,
    )
    buffer.compute_advantages()
    sample = buffer.samples[0]

    # Raw advantages: delta_t = r_t + V_{t+1} - V_t with gamma=lambda=1.
    n = len(values)
    raw = [0.0] * n
    for i in range(n):
        r = rewards if i == n - 1 else 0.0
        nxt = 0.0 if i == n - 1 else values[i + 1]
        raw[i] = r + nxt - values[i]
    for i in range(n - 2, -1, -1):
        raw[i] += raw[i + 1]
    raw_t = torch.tensor(raw)
    torch.testing.assert_close(sample.returns, raw_t + vals, atol=1e-5, rtol=1e-5)
    # Advantages are normalized (mean ~0), so they differ from raw when std > 0.
    if raw_t.std(unbiased=False) > 1e-3:
        assert not torch.allclose(sample.advantages, raw_t, atol=1e-4)


@settings(max_examples=8, deadline=None)
@given(eos_id=st.integers(min_value=1, max_value=5), max_len=st.integers(min_value=3, max_value=6))
def test_ppo_rollout_stops_at_eos_and_marks_not_truncated(eos_id: int, max_len: int) -> None:
    """The rollout loop must stop when the tokenizer's eos_token_id is emitted."""
    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer

    class _Policy(torch.nn.Module):
        max_seq_len = 64

        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.calls = 0

        def forward(self, input_ids):
            self.calls += 1
            vocab = 8
            logits = torch.full((input_ids.shape[0], input_ids.shape[1], vocab), -100.0)
            # Emit eos_id after 2 steps, otherwise token 0.
            logits[:, -1, eos_id if self.calls >= 2 else 0] = 100.0
            return logits

    class _Tok:
        def __init__(self, eos):
            self.eos_token_id = eos

        def encode(self, text: str):
            return [1, 2]

    policy = _Policy().eval()
    # PPOTrainer.__init__ needs a reward_model; provide a tiny stub.
    reward = torch.nn.Linear(1, 1)
    trainer = PPOTrainer(
        policy_model=policy,
        reward_model=reward,
        tokenizer=_Tok(eos_id),
        config=PPOConfig(
            response_max_len=max_len,
            use_ref_model=False,
            value_coef=0.0,
        ),
        device="cpu",
    )
    _prompts, responses, _lps, truncated = trainer.generate_responses(["hello"])
    assert len(responses) == 1
    assert int(responses[0][-1]) == eos_id
    assert len(responses[0]) <= max_len
    assert truncated == [False]


@settings(max_examples=8, deadline=None)
@given(prompt_len=st.integers(min_value=3, max_value=6), max_len=st.integers(min_value=4, max_value=8))
def test_ppo_rollout_budget_capped_to_model_context(prompt_len: int, max_len: int) -> None:
    """Response budget is capped to max_seq_len - prompt_len (learned PE safety)."""
    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer

    if prompt_len >= max_len:
        return

    class _Policy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.max_seq_len = max_len
            self.calls = 0

        def forward(self, input_ids):
            self.calls += 1
            assert input_ids.shape[1] <= max_len
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
            logits[:, -1, 0] = 10.0
            return logits

    class _Tok:
        eos_token_id = None

        def encode(self, text: str):
            return [1] * prompt_len

    policy = _Policy()
    trainer = PPOTrainer(
        policy_model=policy,
        reward_model=torch.nn.Linear(1, 1),
        tokenizer=_Tok(),
        config=PPOConfig(response_max_len=6, use_ref_model=False, value_coef=0.0),
        device="cpu",
    )
    _p, responses, _lps, _trunc = trainer.generate_responses(["x"])
    assert len(responses[0]) == min(6, max_len - prompt_len)


@settings(max_examples=8, deadline=None)
@given(temperature=st.floats(min_value=0.3, max_value=2.0, allow_nan=False, allow_infinity=False))
def test_ppo_old_log_probs_are_raw_policy_log_probs(temperature: float) -> None:
    """Logged old_log_probs must come from raw log_softmax, not the tempered one."""
    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer

    torch.manual_seed(0)

    class _Policy(torch.nn.Module):
        max_seq_len = 32

        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(8, 6)

        def forward(self, input_ids):
            return self.emb(input_ids)

    class _Tok:
        eos_token_id = None

        def encode(self, text: str):
            return [1, 2]

    policy = _Policy().eval()
    trainer = PPOTrainer(
        policy_model=policy,
        reward_model=torch.nn.Linear(1, 1),
        tokenizer=_Tok(),
        config=PPOConfig(
            response_max_len=2, temperature=temperature, top_k=None, top_p=None, use_ref_model=False, value_coef=0.0
        ),
        device="cpu",
    )
    prompts, responses, log_probs, _trunc = trainer.generate_responses(["hi"])
    with torch.no_grad():
        # Replay the exact rollout input ids to get raw next-token log-probs.
        inp = torch.cat([prompts[0], responses[0]]).unsqueeze(0)
        logits = policy(inp)
        logp = torch.log_softmax(logits[0, :-1, :], dim=-1)
        prompt_len = len(prompts[0])
        start = prompt_len - 1
        raw = [float(logp[start + i, int(responses[0][i])]) for i in range(len(responses[0]))]
    torch.testing.assert_close(log_probs[0], torch.tensor(raw), atol=1e-5, rtol=1e-5)


@settings(max_examples=6, deadline=None)
@given(ppo_epochs=st.integers(min_value=2, max_value=4))
def test_ppo_target_kl_breach_stops_all_epochs(ppo_epochs: int) -> None:
    """A target_kl breach in epoch 0 must prevent later epochs from running."""
    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer

    class _Reward(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None):
            return torch.zeros(input_ids.shape[0])

    class _Tok:
        eos_token_id = None

        def encode(self, text: str):
            return [1, 2]

        def decode(self, ids):
            return "x"

    class _Policy(torch.nn.Module):
        max_seq_len = 16

        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids):
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)

    trainer = PPOTrainer(
        policy_model=_Policy(),
        reward_model=_Reward(),
        tokenizer=_Tok(),
        config=PPOConfig(
            ppo_epochs=ppo_epochs,
            mini_batch_size=1,
            response_max_len=2,
            target_kl=1e-9,
            use_ref_model=False,
            value_coef=0.0,
        ),
        device="cpu",
    )
    # Guarantee a KL breach on the first step regardless of the policy output.
    calls = {"n": 0}

    def _fake_ppo_step(batch):  # noqa: ARG001
        calls["n"] += 1
        return {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "kl": 1.0,
            "kl_loss": 0.1,
            "entropy": 0.0,
            "approx_kl": 1.0,
            "ratio_mean": 1.5,
        }

    # Stub the rollout half so only the PPO epoch loop is under test.
    trainer.generate_responses = lambda prompts: (  # type: ignore[method-assign]
        [torch.tensor([1, 2]) for _ in prompts],
        [torch.tensor([3, 4]) for _ in prompts],
        [torch.zeros(2) for _ in prompts],
        [False for _ in prompts],
    )
    trainer.compute_rewards = lambda p, r: [torch.tensor(1.0) for _ in p]  # type: ignore[method-assign]
    trainer.ppo_step = _fake_ppo_step  # type: ignore[method-assign]
    trainer.train_step(["hello", "world"])
    assert calls["n"] == 1, f"target_kl breach must halt all epochs; ppo_step ran {calls['n']} times"
