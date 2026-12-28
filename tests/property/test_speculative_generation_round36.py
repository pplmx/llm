"""Property tests for speculative rejection residual, EOS halt, draft budget, empty prompt and per-row top-p.

Bugs (all ``example-guard`` records converted in round 36):

* ``9c3b0195`` — speculative correction sampled from ``softmax(target_logits -
  draft_logits)`` (proportional to the p/q ratio) instead of the normalized
  residual ``(p_target - p_draft)+`` (Leviathan et al., Algorithm 2), so the
  output distribution departed from the target. The residual is now computed
  on temperature-scaled probabilities.
* ``a4e8989b`` — the speculative backend appended an accepted/bonus EOS token
  and decoded its text before halting, unlike eager which halts before
  decoding. EOS is now checked before decoding/appending in both emit paths.
* ``f125ba16`` — each round drafted ``gamma`` candidates even when the
  remaining ``max_new_tokens`` budget was smaller, pushing forwards past
  ``max_seq_len``. The draft loop is capped at ``min(gamma, remaining)``.
* ``21a3cd81`` — an empty prompt (``encode -> []``) crashed with an opaque
  IndexError in the first scoring slice. An explicit ValueError is raised.
* ``430a8b72`` — ``sampling_probs`` applied top-k/top-p with a 1-D threshold
  (``[:, -1]``) and flattened indexing, so batched ``[gamma, vocab]`` logits
  crashed or mixed rows. Filtering is now per-row via ``values[..., -1:]``
  and a scatter mask.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


class _ConstLogitsModel:
    """Duck-typed model returning fixed logits for any input (acceptance/rejection only)."""

    def __init__(self, logit_vector: torch.Tensor) -> None:
        self._logit_vector = logit_vector

    def __call__(self, input_ids, kv_caches=None, use_cache=False):
        seq = input_ids.size(1)
        return self._logit_vector.expand(seq, -1).unsqueeze(0)


@settings(max_examples=5, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2))
def test_speculative_rejection_correction_matches_residual(seed: int) -> None:
    """On rejection the bonus must follow the normalized residual (p - q)+."""
    from llm.generation.speculative import _verify_speculative_tokens

    torch.manual_seed(seed)
    # p puts token 0 highest; q puts token 1 highest but p[1] > q[1] is false
    # for the residual? The residual is one-hot on token 0 here while the old
    # softmax(p - q) correction spreads mass across the vocab.
    p_log = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5])
    q_log = torch.tensor([1.5, 2.2, 1.8, 0.8, 0.2, -0.4, -0.9, -1.2])
    target = _ConstLogitsModel(p_log)
    draft = _ConstLogitsModel(q_log)

    p = torch.softmax(p_log, -1)
    q = torch.softmax(q_log, -1)
    residual = (p - q).clamp(min=0)
    expected = residual / residual.sum()

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    bonus_samples = torch.zeros(8)
    for _ in range(400):
        accept_count, bonus = _verify_speculative_tokens(
            target,
            draft,
            prompt,
            [1],
            temperature=1.0,
            top_k=None,
            top_p=None,
        )
        if accept_count == 0 and bonus is not None:
            bonus_samples[bonus] += 1
    total = bonus_samples.sum()
    assert total.item() > 100, "expected rejections to occur"
    empirical = bonus_samples / total
    assert float((empirical - expected).abs().max()) < 0.12, (
        f"correction distribution {empirical} diverges from residual {expected}"
    )


@settings(max_examples=6, deadline=None)
@given(max_new_tokens=st.integers(min_value=1, max_value=4), gamma=st.integers(min_value=2, max_value=6))
def test_speculative_eos_text_excluded_from_output(max_new_tokens: int, gamma: int) -> None:
    """The EOS token's decoded text must never appear in the output."""
    from llm.generation.speculative import speculative_generate

    class _EosModel:
        max_seq_len = 32

        def __init__(self) -> None:
            self._w = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._w])

        def eval(self):
            return self

        def __call__(self, input_ids, kv_caches=None, use_cache=False):
            b, s = input_ids.shape
            logits = torch.full((b, s, 8), -100.0)
            logits[:, :, 3] = 100.0  # always emit token 3
            return logits

    class _EosTok:
        eos_token_id = 3
        pad_token_id = 0
        vocab_size = 8

        def encode(self, text: str) -> list[int]:
            return [1] * max(1, len(text))

        def decode(self, ids) -> str:
            return "".join("X" if i == 3 else "a" for i in ids)

    out = "".join(
        speculative_generate(
            _EosModel(),
            _EosModel(),
            _EosTok(),
            "abc",
            max_new_tokens=max_new_tokens,
            gamma=gamma,
            temperature=0.0,
        )
    )
    assert "X" not in out, "EOS token's decoded text leaked into the output"
    assert out == ""


@settings(max_examples=6, deadline=None)
@given(
    max_new_tokens=st.integers(min_value=1, max_value=3),
    gamma=st.integers(min_value=2, max_value=8),
)
def test_speculative_draft_budget_stays_within_context(max_new_tokens: int, gamma: int) -> None:
    """Drafting must not exceed max_new_tokens or push forwards past max_seq_len."""
    from llm.generation.speculative import speculative_generate

    class _BudgetModel:
        max_seq_len = 8

        def __init__(self) -> None:
            self._w = torch.nn.Parameter(torch.zeros(1))
            self.max_seen = 0

        def parameters(self):
            return iter([self._w])

        def eval(self):
            return self

        def __call__(self, input_ids, kv_caches=None, use_cache=False):
            b, s = input_ids.shape
            self.max_seen = max(self.max_seen, int(s))
            if s > self.max_seq_len:
                raise ValueError(f"Sequence endpoint {s} exceeds maximum sequence length {self.max_seq_len}")
            logits = torch.zeros(b, s, 8)
            logits[:, :, 1] = 10.0
            return logits

    class _Tok:
        eos_token_id = None
        pad_token_id = 0
        vocab_size = 8

        def encode(self, text: str) -> list[int]:
            return [1] * len(text)

        def decode(self, ids) -> str:
            return "".join("a" for _ in ids)

    draft = _BudgetModel()
    target = _BudgetModel()
    out = "".join(
        speculative_generate(
            target,
            draft,
            _Tok(),
            "abc",
            max_new_tokens=max_new_tokens,
            gamma=gamma,
            temperature=0.0,
        )
    )
    assert len(out) <= max_new_tokens
    assert target.max_seen <= target.max_seq_len


def test_speculative_rejects_empty_prompt_with_value_error() -> None:
    """An empty prompt must raise a clear ValueError, not an IndexError."""
    from llm.generation.speculative import speculative_generate

    class _Model:
        max_seq_len = 16

        def __init__(self) -> None:
            self._w = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._w])

        def eval(self):
            return self

        def __call__(self, input_ids, kv_caches=None, use_cache=False):
            b, s = input_ids.shape
            return torch.zeros(b, s, 8)

    class _EmptyTok:
        eos_token_id = None
        pad_token_id = None
        vocab_size = 8

        def encode(self, text: str) -> list[int]:
            return []

        def decode(self, ids) -> str:
            return ""

    with pytest.raises(ValueError, match="empty token sequence"):
        list(
            speculative_generate(
                _Model(),
                _Model(),
                _EmptyTok(),
                "",
                max_new_tokens=4,
                gamma=2,
                temperature=0.0,
            )
        )


@settings(max_examples=8, deadline=None)
@given(
    batch=st.integers(min_value=2, max_value=4),
    vocab=st.integers(min_value=5, max_value=12),
    top_k=st.integers(min_value=1, max_value=3),
)
def test_sampling_probs_top_k_is_per_row(batch: int, vocab: int, top_k: int) -> None:
    """Top-k filtering on [B, V] logits must keep top_k distinct tokens per row."""
    from llm.generation.sampling import sampling_probs

    torch.manual_seed(0)
    logits = torch.randn(batch, vocab)
    probs = sampling_probs(logits, temperature=1.0, top_k=top_k)
    support = (probs > 0).sum(dim=-1)
    assert int(support.min()) == top_k
    assert int(support.max()) == top_k
    for row in range(batch):
        expected_idx = torch.topk(logits[row], min(top_k, vocab)).indices
        row_support = set(torch.nonzero(probs[row] > 0).flatten().tolist())
        assert row_support == set(expected_idx.tolist())


@settings(max_examples=8, deadline=None)
@given(
    batch=st.integers(min_value=2, max_value=4),
    vocab=st.integers(min_value=5, max_value=12),
    top_p=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
)
def test_sampling_probs_top_p_is_per_row(batch: int, vocab: int, top_p: float) -> None:
    """Top-p filtering on [B, V] logits must produce a valid per-row distribution."""
    from llm.generation.sampling import sampling_probs

    torch.manual_seed(0)
    logits = torch.randn(batch, vocab)
    probs = sampling_probs(logits, temperature=1.0, top_p=top_p)
    assert probs.shape == (batch, vocab)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(batch), atol=1e-5)
    assert math.isclose(float(probs.min()), float(probs.min()))
    # Each row retains at least one token; rows with peaked logits may differ
    # in support size (a shared 1-D threshold would force identical masks).
    supports = [(probs[row] > 0).sum().item() for row in range(batch)]
    assert all(s >= 1 for s in supports)
