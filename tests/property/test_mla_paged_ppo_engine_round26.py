"""Property tests for MLA half-precision, paged causal overlay, PPO prompt_len and engine step caps.

Bugs (all ``example-guard`` records converted in round 26):

* ``17849f7c`` — PPO derived ``prompt_len = (1 - response_mask[i]).sum()``,
  which counted trailing padding as prompt tokens and sliced padding-position
  log-probs into the ratio for non-longest samples. It now derives the real
  prompt length from ``attention_mask`` minus the response length.
* ``5b3a8613`` — ``MultiLatentAttention.forward`` built its uniform latent
  weights with ``torch.ones(...)`` (no dtype), so under a half-precision model
  the ``bmm`` raised "expected scalar type Float but found Half". The weights
  now carry ``latent_output.dtype``.
* ``994d6320`` — ``paged_attention_forward`` applied the causal overlay to every
  row whenever the batch-max query length was > 1; continuous batching
  left-pads decode rows to the batch-max length, so a decode row's single real
  query collapsed onto key 0. The overlay is now gated per-row on having more
  than one real query token.
* ``e1b80bb4`` — a GradScaler-skipped optimizer step (non-finite gradient) still
  advanced ``global_step`` and fired ``on_optimizer_step``, poisoning the
  AdaLoRA gradient EMA. Skipped steps now leave ``global_step`` unchanged and
  skip the callback.
* ``e885abaf`` — ``TrainingConfig.max_steps`` was documented as a hard cap on
  total optimizer steps but the engine never read it, training past the cap.
  The engine now stops at ``max_steps``.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=10, deadline=None)
@given(
    prompt_len=st.integers(min_value=1, max_value=4),
    resp_len=st.integers(min_value=1, max_value=3),
    pad_len=st.integers(min_value=1, max_value=3),
)
def test_ppo_prompt_len_excludes_trailing_padding(prompt_len: int, resp_len: int, pad_len: int) -> None:
    """Trailing padding must not shift PPO's response log-prob slice or critic values."""
    import torch.nn as nn

    from llm.training.core.config import PPOConfig
    from llm.training.rlhf.ppo_trainer import PPOTrainer
    from llm.training.rlhf.rollout_buffer import RolloutBatch

    class _Policy(nn.Module):
        def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.w = nn.Linear(hidden, vocab)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.w(self.emb(input_ids))

    class _Reward(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros(input_ids.shape[0], device=input_ids.device)

    class _Tokenizer:
        eos_token_id = None

        def encode(self, text: str) -> list[int]:
            return []

        def decode(self, ids: list[int]) -> str:
            return ""

    torch.manual_seed(0)
    total_len = prompt_len + resp_len + pad_len
    input_ids = torch.arange(1, total_len + 1, dtype=torch.long).unsqueeze(0) % 16
    attention_mask = torch.zeros(1, total_len, dtype=torch.long)
    attention_mask[0, : prompt_len + resp_len] = 1
    response_mask = torch.zeros(1, total_len, dtype=torch.long)
    response_mask[0, prompt_len : prompt_len + resp_len] = 1
    old_log_probs = torch.full((1, resp_len), -0.5)
    batch = RolloutBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_mask=response_mask,
        old_log_probs=old_log_probs,
        rewards=torch.ones(1),
        advantages=torch.ones(1, resp_len),
        returns=torch.ones(1, resp_len),
    )

    policy = _Policy()
    trainer = PPOTrainer(
        policy_model=policy,
        reward_model=_Reward(),
        tokenizer=_Tokenizer(),
        config=PPOConfig(
            ppo_epochs=1,
            mini_batch_size=1,
            response_max_len=resp_len,
            use_ref_model=False,
            value_coef=0.0,
        ),
        device="cpu",
    )

    with torch.no_grad():
        logits = policy(input_ids)
        token_log_probs = (
            torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        )
        correct_slice = token_log_probs[0, prompt_len - 1 : prompt_len - 1 + resp_len]
        ratio = (correct_slice - old_log_probs[0]).exp()
        expected_approx_kl = float(((ratio - 1) - ratio.log()).mean())
        expected_ratio_mean = float(ratio.mean())

    metrics = trainer.ppo_step(batch)
    assert abs(metrics["approx_kl"] - expected_approx_kl) < 1e-5
    assert abs(metrics["ratio_mean"] - expected_ratio_mean) < 1e-5

    all_values = torch.arange(total_len, dtype=torch.float32).unsqueeze(0) + 100.0
    response_values = trainer._extract_response_values(all_values, attention_mask, response_mask, resp_len)
    expected_positions = torch.arange(prompt_len - 1, prompt_len - 1 + resp_len, dtype=torch.float32) + 100.0
    assert torch.allclose(response_values[0, :resp_len], expected_positions)


@settings(max_examples=20, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=1, max_value=4),
)
def test_mla_forward_supports_half_precision(batch: int, seq_len: int) -> None:
    """MLA forward must run in fp16/bf16 without a dtype mismatch."""
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    kwargs = decoder_model_kwargs()
    kwargs.update(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
        attn_impl="mla",
        use_rope=False,
        device="cpu",
    )
    model = DecoderModel(**kwargs).to(torch.float16).eval()
    input_ids = torch.randint(0, 32, (batch, seq_len), device="cpu")
    with torch.no_grad():
        out = model(input_ids)
    out = out[0] if isinstance(out, tuple) else out
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()


@settings(max_examples=25, deadline=None)
@given(
    decode_ctx=st.integers(min_value=2, max_value=8),
    prefill_len=st.integers(min_value=2, max_value=4),
)
def test_paged_attention_decode_row_is_not_causally_clamped(decode_ctx: int, prefill_len: int) -> None:
    """A left-padded decode row (one real query) must attend to its whole context."""
    from llm.core.paged_attention.attention import paged_attention_forward

    # Row 0 = prefill with prefill_len queries; row 1 = decode with 1 real query
    # left-padded to the batch query length (query_len = prefill_len).
    block_size = 4
    max_blocks = 4
    num_heads, num_kv_heads, head_dim = 2, 2, 4
    k_cache = torch.randn(max_blocks, num_kv_heads, block_size, head_dim)
    v_cache = torch.randn(max_blocks, num_kv_heads, block_size, head_dim)
    block_tables = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    seq_lens = torch.tensor([decode_ctx + prefill_len, decode_ctx])
    query_lens = torch.tensor([prefill_len, 1])
    q = torch.randn(2, num_heads, prefill_len, head_dim)

    out = paged_attention_forward(
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        num_kv_heads,
        block_size=block_size,
        query_lens=query_lens,
    )
    assert out.shape == q.shape
    # Row 1 is a decode row: its single real query at local index 0 must
    # attend to ALL decode_ctx keys, matching a direct staged attention.
    k_list, v_list = [], []
    for pos in range(decode_ctx):
        blk = int(block_tables[1, pos // block_size])
        off = pos % block_size
        k_list.append(k_cache[blk, :, off, :])
        v_list.append(v_cache[blk, :, off, :])
    k_dec = torch.stack(k_list).transpose(0, 1)  # [kv_heads, ctx, dim]
    v_dec = torch.stack(v_list).transpose(0, 1)
    q_dec = q[1, :, 0, :]
    scores = torch.einsum("hd,hcd->hc", q_dec, k_dec) * (head_dim**-0.5)
    weights = torch.softmax(scores, dim=-1)
    expected = torch.einsum("hc,hcd->hd", weights, v_dec)
    assert torch.allclose(out[1, :, 0, :], expected, atol=1e-4), "decode row collapsed to a causal clamp"


@settings(max_examples=5, deadline=None)
@given(
    epochs=st.integers(min_value=2, max_value=6),
    max_steps=st.integers(min_value=1, max_value=4),
)
def test_engine_max_steps_is_a_hard_cap(epochs: int, max_steps: int) -> None:
    """Training must stop at max_steps instead of running the full epoch plan."""
    from torch.utils.data import DataLoader, TensorDataset

    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.lm_task import LanguageModelingTask

    torch.manual_seed(0)
    cfg = Config(
        model=ModelConfig(vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=64),
        training=TrainingConfig(
            batch_size=2,
            epochs=epochs,
            num_samples=10,
            max_steps=max_steps,
            run_validation=False,
        ),
        optimization=OptimizationConfig(use_compile=False, use_amp=False),
    )
    dm = SyntheticDataModule(cfg)
    dm.setup()
    task = LanguageModelingTask(cfg, dm)
    engine = TrainingEngine(cfg, task, rank=0, world_size=1, data_module=dm)
    ids = torch.randint(0, cfg.model.vocab_size, (64, 16), dtype=torch.long)
    engine.is_streaming = False
    engine.dataloader = DataLoader(TensorDataset(ids, ids.clone()), batch_size=2)
    engine.run()
    assert engine.global_step == max_steps


@settings(max_examples=4, deadline=None)
@given(num_batches=st.integers(min_value=1, max_value=3))
def test_gradscaler_skipped_step_does_not_advance_engine_step(num_batches: int) -> None:
    """Non-finite gradients must not advance global_step or fire optimizer callbacks."""
    from torch.utils.data import DataLoader, TensorDataset

    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.callbacks import Callback
    from llm.training.core.config import Config, ModelConfig, OptimizationConfig, TrainingConfig
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.lm_task import LanguageModelingTask

    class _SpyCallback(Callback):
        def __init__(self) -> None:
            self.calls = 0

        def on_optimizer_step(self, epoch, batch_idx, logs=None):
            self.calls += 1

    class _NaNTask(LanguageModelingTask):
        def train_step(self, batch, model, criterion):
            logits = model(batch[0] if not isinstance(batch, dict) else batch["input_ids"])
            loss = (logits * float("nan")).sum()
            return loss, {"loss": float("nan")}

    torch.manual_seed(0)
    cfg = Config(
        model=ModelConfig(vocab_size=16, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=64),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=10, run_validation=False),
        optimization=OptimizationConfig(use_compile=False, amp_dtype="float16", gradient_accumulation_steps=1),
    )
    dm = SyntheticDataModule(cfg)
    dm.setup()
    spy = _SpyCallback()
    task = _NaNTask(cfg, dm)
    engine = TrainingEngine(cfg, task, rank=0, world_size=1, data_module=dm, callbacks=[spy])
    ids = torch.randint(0, 16, (num_batches * 2, 16), dtype=torch.long)
    engine.is_streaming = False
    engine.dataloader = DataLoader(TensorDataset(ids, ids.clone()), batch_size=2)
    engine.val_dataloader = None

    engine._run_epoch(0)

    assert engine.global_step == 0
    assert spy.calls == 0
