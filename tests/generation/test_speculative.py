"""Tests for speculative decoding (audit T3 #9 / Tier 3 #9).

Pins the contract for :mod:`llm.generation.speculative`:

1. ``speculative_generate`` produces the same greedy output as the
   eager backend when both draft and target are seeded with the same
   weights (so the draft's argmax always matches the target's
   argmax — every candidate is accepted).
2. The output distribution (sampled) matches the target model's
   distribution within sampling noise — the algorithm preserves the
   target distribution under sampling.
3. The backend integrates with ``BACKEND_REGISTRY`` and rejects bad
   ``gamma``.
4. EOS / ``max_new_tokens`` short-circuits the generator.
"""

from __future__ import annotations

import pytest
import torch

from llm.generation.backends import (
    SpeculativeDecodingBackend,
)
from llm.generation.eager import generate as eager_generate
from llm.generation.registry import (
    BACKEND_REGISTRY,
    ensure_backends_registered,
    get_generation_backend,
)
from llm.generation.speculative import speculative_generate
from tests.support.devices import DEFAULT_DEVICE
from tests.support.models import decoder_model_kwargs
from tests.support.tokenizers import StubTokenizer


def _make_tiny_decoder(seed: int = 0, **overrides) -> torch.nn.Module:
    """Tiny DecoderModel with deterministic init (GPU-first, falls back to CPU)."""
    from llm.models.decoder import DecoderModel

    torch.manual_seed(seed)
    kwargs = decoder_model_kwargs(
        vocab_size=32,
        hidden_size=32,
        num_layers=1,
        num_heads=4,
        intermediate_size=64,
        max_seq_len=64,
        attn_impl="mha",
        mlp_impl="mlp",
    )
    kwargs.update(overrides)
    return DecoderModel(**kwargs)


# --- Greedy correctness: draft == target weights => all accepted ----------


def test_speculative_matches_eager_greedy_when_draft_equals_target():
    """If draft weights == target weights, every candidate is accepted.

    The eager backend and the speculative backend produce **the same
    greedy tokens** in this degenerate setup, because the draft's
    argmax always matches the target's argmax (no rejection ever
    occurs).
    """
    target = _make_tiny_decoder(seed=42)
    draft = _make_tiny_decoder(seed=42)  # identical weights
    tok = StubTokenizer()

    prompt = "abc"
    eager_out = eager_generate(target, tok, prompt, max_new_tokens=6, temperature=0.0, use_cache=False)

    spec_tokens = list(
        speculative_generate(
            target,
            draft,
            tok,
            prompt,
            max_new_tokens=6,
            gamma=3,
            temperature=0.0,
        )
    )
    spec_out = prompt + "".join(spec_tokens)

    assert spec_out == eager_out, (eager_out, spec_out)


@pytest.mark.parametrize(("draft_seed", "max_tokens"), [(123, 1), (99, 4), (5, 8)])
def test_speculative_greedy_matches_eager_with_nonmatching_draft(draft_seed, max_tokens):
    """greedy speculative == greedy eager even when the (random)
    draft never matches the target's argmax — this forces the rejection /
    correction path (the existing draft==target test only covers accept-all,
    so this guards the fallback branch against regressions)."""
    target = _make_tiny_decoder(seed=42)
    draft = _make_tiny_decoder(seed=draft_seed)  # different init -> rarely matches
    tok = StubTokenizer()
    prompt = "abc def ghi"

    eager_out = eager_generate(target, tok, prompt, max_new_tokens=max_tokens, temperature=0.0, use_cache=False)
    spec_out = prompt + "".join(
        speculative_generate(target, draft, tok, prompt, max_new_tokens=max_tokens, gamma=4, temperature=0.0)
    )
    assert spec_out == eager_out, (eager_out, spec_out)


def test_speculative_masks_undecodable_tail_vocab():
    """on the speculative backend: draft candidates AND the
    target-verified bonus must be bounded to the tokenizer's decodeable
    vocab. A padded-vocab model (model vocab > tokenizer vocab) used to
    emit an id in the tail, which ``tokenizer.decode`` rejected with
    ``KeyError`` mid-stream. The raw draft/target logits are now masked
    (pinned to ``-inf``) before sampling/acceptance, so every emitted id
    is decodable.
    """
    from unittest.mock import patch

    target = _make_tiny_decoder(seed=42)
    draft = _make_tiny_decoder(seed=42)

    def _fixed_forward(input_ids, *_args, **_kwargs):
        # Model emits a 100-wide vocab whose argmax at EVERY row is the
        # undecodable tail id 99 (> tokenizer.vocab_size=5) — so the draft
        # proposes 99, the target verifies it, and decode([99]) raises
        # KeyError unless the tail logits are masked before sampling.
        t = max(input_ids.shape[1], 8)
        logits = torch.full((1, t, 100), -1.0, device=input_ids.device)
        logits[0, :, 99] = 10.0
        return logits, None

    class _SmallVocabDecoder:
        vocab_size, pad_token_id = 5, 0

        def encode(self, text):
            return [1]

        def decode(self, ids):
            for i in ids:
                if i >= self.vocab_size:
                    raise KeyError(f"Token ID '{i}' not found in tokenizer vocabulary")
            return "".join(chr(ord("a") + i) for i in ids)

    tok = _SmallVocabDecoder()
    with (
        patch.object(target, "forward", side_effect=_fixed_forward),
        patch.object(draft, "forward", side_effect=_fixed_forward),
    ):
        tokens = list(
            speculative_generate(
                target,
                draft,
                tok,
                "abc",
                max_new_tokens=3,
                gamma=2,
                temperature=0.0,
            )
        )

    # Pre-fix, sampling id 99 crashed decode with KeyError; with the mask
    # every candidate/bonus is a decodable id in [0, 5).
    assert tokens, "speculative_generate must not crash on a padded-vocab model"
    assert all(isinstance(t, str) for t in tokens)


def test_speculative_never_emits_pad_token():
    """speculative fix: the PAD sentinel must be masked from the
    draft candidates AND the target acceptance/correction scoring, exactly like
    the eager backend does at every decode step.

    With a fixed model whose argmax is id 0 (the tokenizer's PAD), the pre-fix
    draft proposed PAD, the target accepted it, and '<PAD>' landed in the
    generated text. After the fix the threshold token stays unreachable in both
    the draft and the verified distributions.
    """
    from unittest.mock import patch

    target = _make_tiny_decoder(seed=7)
    draft = _make_tiny_decoder(seed=7)

    def _argmax_pad(input_ids, *_args, **_kwargs):
        # Every position's argmax is the PAD id 0.
        t = max(input_ids.shape[1], 8)
        logits = torch.full((1, t, 8), -1.0, device=input_ids.device)
        logits[0, :, 0] = 10.0
        return logits, None

    class _PaddedVocabTok:
        vocab_size, eos_token_id = 8, None

        @property
        def pad_token_id(self):
            return 0

        def encode(self, text):
            return [1]

        def decode(self, ids):
            return "".join("[PAD]" if i == 0 else chr(ord("a") + i) for i in ids)

    tok = _PaddedVocabTok()
    with (
        patch.object(target, "forward", side_effect=_argmax_pad),
        patch.object(draft, "forward", side_effect=_argmax_pad),
    ):
        tokens = list(
            speculative_generate(
                target,
                draft,
                tok,
                "abc",
                max_new_tokens=4,
                gamma=3,
                temperature=0.0,
            )
        )

    out = "".join(tokens)
    assert "[PAD]" not in out, f"speculative emitted the PAD sentinel: {out!r}"
    assert out, "expected some generated output"


def _make_small_ctx_decoder(seed: int = 0) -> torch.nn.Module:
    """Tiny non-RoPE decoder with a small context window (learned PE table)."""
    return _make_tiny_decoder(seed, max_seq_len=8, use_rope=False)


def test_speculative_rejects_impossible_context_budget():
    """like the eager backend, speculative must reject a
    ``max_new_tokens`` budget that cannot fit the context window up front.

    ``max_new_tokens >= max_seq_len`` leaves no room for even a single prompt
    token; without the guard the learned-position table indexed past
    ``max_seq_len`` and raised ``ValueError: Sequence endpoint ... exceeds
    maximum sequence length`` (the eager backend rejects it with a clear
    message instead).
    """
    target = _make_small_ctx_decoder(seed=0)
    draft = _make_small_ctx_decoder(seed=0)
    tok = StubTokenizer()
    with pytest.raises(ValueError, match="max_new_tokens"):
        list(
            speculative_generate(
                target,
                draft,
                tok,
                "abc",
                max_new_tokens=8,  # == max_seq_len (8) → impossible budget
                gamma=2,
                temperature=0.0,
            )
        )


def test_speculative_empty_prompt_rejected():
    """An empty prompt (encode -> []) must raise a clear ValueError, not an
    opaque IndexError from the first scoring slice with a 0-length context
    (eager fixed this at)."""
    target = _make_tiny_decoder(seed=0)
    draft = _make_tiny_decoder(seed=0)

    class _EmptyTokenizer(StubTokenizer):
        """encode('') -> [] exactly (StubTokenizer's ``token_ids or [...]``
        treats an empty list as falsy and falls back to [1, 2, 3])."""

        def encode(self, text: str) -> list[int]:
            return []

    tok = _EmptyTokenizer()
    with pytest.raises(ValueError, match="empty token sequence"):
        list(
            speculative_generate(
                target,
                draft,
                tok,
                "",  # encodes to [] once token_ids are []
                max_new_tokens=4,
                gamma=2,
                temperature=0.0,
            )
        )


def test_speculative_rejects_shorter_context_draft():
    """A draft with a shorter ``max_seq_len`` than the target must fail fast,
    not crash mid-round with an opaque positional-encoding
    IndexError once the rebuilt context overflows the draft's table."""
    from tests.support.models import decoder_model_kwargs

    def _mk(max_seq_len: int, seed: int = 0):
        from llm.models.decoder import DecoderModel

        torch.manual_seed(seed)
        kw = decoder_model_kwargs(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_heads=4,
            intermediate_size=64,
            max_seq_len=max_seq_len,
            attn_impl="mha",
            mlp_impl="mlp",
        )
        return DecoderModel(**kw)

    target = _mk(max_seq_len=16)
    draft = _mk(max_seq_len=8)  # shorter context than the target
    tok = StubTokenizer(token_ids=[1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match=r"draft\.max_seq_len"):
        list(
            speculative_generate(
                target,
                draft,
                tok,
                "abcde",
                max_new_tokens=4,
                gamma=2,
                temperature=0.0,
            )
        )


class _OrdTokenizer:
    """One token per character, ids ``[1, 2, ...]`` (mirrors StubTokenizer ids
    but with real per-char lengths so prompts can genuinely overflow)."""

    pad_token_id: int = 0

    def encode(self, text: str) -> list[int]:
        return list(range(1, len(text) + 1))

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(96 + i) for i in ids if i < 27)


def test_speculative_truncates_long_prompt_like_eager():
    """a prompt that exceeds ``max_seq_len`` is truncated to fit
    (same shrink the eager backend applies), not left to crash the learned-PE
    table. Parity: on the same inputs, speculative and eager emit the same
    decoded tokens.
    """
    from llm.generation.eager import stream_generate

    target = _make_small_ctx_decoder(seed=42)
    draft = _make_small_ctx_decoder(seed=42)
    tok = _OrdTokenizer()

    prompt = "x" * 12  # 12 tokens > max_seq_len=8
    spec_out = list(
        speculative_generate(
            target,
            draft,
            tok,
            prompt,
            max_new_tokens=2,
            gamma=2,
            temperature=0.0,
        )
    )
    eager_out = list(stream_generate(target, tok, prompt, max_new_tokens=2, temperature=0.0, use_cache=False))
    # Both must truncate rather than crash, and produce the same first tokens.
    assert spec_out, "speculative_generate must not crash on an over-long prompt"
    assert eager_out, "eager stream_generate must not crash on an over-long prompt"
    assert spec_out[0] == eager_out[0], (spec_out, eager_out)


# --- gamma validation -------------------------------------------------------


def test_speculative_gamma_zero_raises():
    """``gamma < 1`` raises ``ValueError``."""
    target = _make_tiny_decoder(seed=0)
    draft = _make_tiny_decoder(seed=0)
    tok = StubTokenizer()
    with pytest.raises(ValueError, match="gamma"):
        list(
            speculative_generate(
                target,
                draft,
                tok,
                "abc",
                max_new_tokens=4,
                gamma=0,
                temperature=0.0,
            )
        )


def test_speculative_backend_gamma_zero_raises():
    """Backend constructor also rejects ``gamma < 1``."""
    target = _make_tiny_decoder(seed=0)
    draft = _make_tiny_decoder(seed=0)
    with pytest.raises(ValueError, match="gamma"):
        SpeculativeDecodingBackend(target, draft, gamma=0)


# --- EOS / max_new_tokens --------------------------------------------------


def test_speculative_stops_on_eos():
    """Generator stops when the draft emits the tokenizer's EOS id."""
    # Vocab must include 99 (StubTokenizer's eos id); use 128 to be safe.
    target = _make_tiny_decoder(seed=1, vocab_size=128)
    draft = _make_tiny_decoder(seed=1, vocab_size=128)
    tok = StubTokenizer()  # eos_token_id = 99

    # Force the model to always predict EOS by collapsing the LM head
    # bias to a large positive value for token 99. Then every greedy
    # sample returns EOS.
    with torch.no_grad():
        for layer in [target, draft]:
            layer.lm_head.bias.zero_()
            layer.lm_head.bias[99] = 100.0

    out = "".join(
        speculative_generate(
            target,
            draft,
            tok,
            "abc",
            max_new_tokens=50,
            gamma=4,
            temperature=0.0,
        )
    )
    # We should stop within a couple of rounds because the very first
    # draft call returns EOS and the round emits exactly one token.
    assert len(out) <= 4  # gamma tokens; first one is EOS so 1 emitted


def test_speculative_eos_text_excluded_from_output():
    """The EOS token's decoded text must NOT appear in the output.

    Mismatches the eager backend: the speculative backend used to
    append the accepted EOS token to ``generated_ids`` and yield its decoded
    chunk before halting, while eager halts *before* decoding the EOS token.
    With a tokenizer whose EOS decodes to a real character the two backends
    visibly diverge.
    """
    # Vocab must include 99 (StubTokenizer's eos id); use 128 to be safe.
    target = _make_tiny_decoder(seed=1, vocab_size=128)
    draft = _make_tiny_decoder(seed=1, vocab_size=128)
    tok = StubTokenizer()  # eos_token_id = 99, decode(anything) -> "x"

    # Force the model to always predict EOS by collapsing the LM head
    # bias to a large positive value for token 99. Then every greedy
    # sample returns EOS.
    with torch.no_grad():
        for layer in [target, draft]:
            layer.lm_head.bias.zero_()
            layer.lm_head.bias[99] = 100.0

    out = "".join(
        speculative_generate(
            target,
            draft,
            tok,
            "abc",
            max_new_tokens=50,
            gamma=4,
            temperature=0.0,
        )
    )
    # Stops on the first EOS (1 emitted copy attempt); the EOS char must not leak.
    assert "x" not in out


def test_speculative_respects_max_new_tokens():
    """``max_new_tokens`` is the hard cap on emitted tokens."""
    target = _make_tiny_decoder(seed=2)
    draft = _make_tiny_decoder(seed=2)
    tok = StubTokenizer()

    out = list(
        speculative_generate(
            target,
            draft,
            tok,
            "abc",
            max_new_tokens=5,
            gamma=3,
            temperature=0.0,
        )
    )
    assert len(out) <= 5


# --- Rejection-path distributional correctness -----------------------------


class _ConstLogitsModel:
    """Duck-typed ``DecoderModel`` stub that returns fixed per-token logits.

    ``_verify_speculative_tokens`` only interacts with the models through
    ``model(full, kv_caches=None, use_cache=False)`` and reads the returned
    logits, so a fixed-logit stub exercises the whole acceptance/rejection
    algorithm without paying for real model forwards.
    """

    def __init__(self, logit_vector):
        self._logit_vector = logit_vector

    def __call__(self, input_ids, kv_caches=None, use_cache=False):
        seq = input_ids.size(1)
        return self._logit_vector.expand(seq, -1).unsqueeze(0)


def test_speculative_stochastic_rejection_preserves_target_distribution():
    """On rejection the correction token is sampled from the normalized
    residual ``(p_target - p_draft)+`` (Leviathan et al., Algorithm 2), so
    the overall output distribution matches the target.

    Regression test: the correction used to be sampled from
    ``softmax(logits_target - logits_draft)`` (proportional to the p/q
    ratio), which measurably biases the output distribution.
    """
    from llm.generation.speculative import _verify_speculative_tokens

    torch.manual_seed(0)
    vocab = 8
    p_log = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5], device=DEFAULT_DEVICE)
    q_log = torch.tensor([1.5, 2.2, 1.8, 0.8, 0.2, -0.4, -0.9, -1.2], device=DEFAULT_DEVICE)
    target = _ConstLogitsModel(p_log)
    draft = _ConstLogitsModel(q_log)
    p = torch.softmax(p_log, -1)
    q = torch.softmax(q_log, -1)

    # Draft's argmax token; the target rates it lower (q[x] > p[x]), so
    # rejection happens with probability 1 - p[x]/q[x] > 0.
    x = 1
    assert q[x] > p[x]

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long, device=DEFAULT_DEVICE)
    n = 2000
    accepted = 0
    bonus_samples = torch.zeros(vocab, device=DEFAULT_DEVICE)
    for _ in range(n):
        accept_count, bonus = _verify_speculative_tokens(
            target,
            draft,
            prompt,
            [x],
            temperature=1.0,
            top_k=None,
            top_p=None,
        )
        if accept_count == 1:
            accepted += 1
        elif bonus is not None:
            bonus_samples[bonus] += 1

    # Acceptance rate matches theory min(1, p[x]/q[x]).
    p_accept = min(1.0, (p[x] / q[x]).item())
    assert abs(accepted / n - p_accept) < 0.04

    # Correction distribution matches the normalized residual (the buggy
    # p/q-ratio correction deviates by ~0.55 on this setup).
    residual = (p - q).clamp(min=0)
    expected = residual / residual.sum()
    empirical = bonus_samples / bonus_samples.sum()
    assert float((empirical - expected).abs().max()) < 0.08


def test_speculative_top_k_acceptance_uses_filtered_distributions():
    """The acceptance ratio must be scored against the **filtered** target/draft
    distributions the samplers actually draw from.

    With ``top_k=1`` the draft proposes its argmax token (token 1, q_log[1]=3.0)
    with probability 1, and the target's filtered distribution is a one-hot on
    its own argmax (token 0). Since the proposal token is NOT the target's
    argmax, the correct acceptance probability is ``min(1, p_filtered/q_filtered)
    = min(1, 0/1) = 0``.

    The bug: ``_verify_speculative_tokens`` scores the ratio against the
    *unfiltered* full-vocab softmax, where ``p[1] ≈ 0.113`` and ``q[1] ≈ 0.859``,
    so it accepts the divergent token with probability ≈ 0.13 — a measurable
    departure from the target (eager-equivalent) distribution.
    """
    from llm.generation.speculative import _verify_speculative_tokens

    torch.manual_seed(0)
    vocab = 8
    # Target prefers token 0; token 1 (the draft's top pick) is a long tail.
    p_log = torch.full((vocab,), 0.0, device=DEFAULT_DEVICE)
    p_log[0] = 3.0
    p_log[1] = 1.2
    # Draft strongly prefers token 1, which the target rates low.
    q_log = torch.full((vocab,), -1.0, device=DEFAULT_DEVICE)
    q_log[0] = 0.1
    q_log[1] = 3.0
    target = _ConstLogitsModel(p_log)
    draft = _ConstLogitsModel(q_log)

    # Sanity: under the unfiltered softmax the draft would accept ~13% of the
    # time (the buggy behaviour); the correct filtered theory is 0.
    unfiltered_ratio = (torch.softmax(p_log, -1)[1] / torch.softmax(q_log, -1)[1]).item()
    assert 0.05 < unfiltered_ratio < 0.3, f"unexpected unfiltered ratio {unfiltered_ratio}"
    p_accept_theory = 0.0  # top_k=1: proposal (1) has p_filtered = 0

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long, device=DEFAULT_DEVICE)
    n = 2000
    accepted = 0
    for _ in range(n):
        accept_count, _ = _verify_speculative_tokens(
            target,
            draft,
            prompt,
            [1],
            temperature=1.0,
            top_k=1,
            top_p=None,
        )
        accepted += int(accept_count == 1)

    empirical = accepted / n
    assert abs(empirical - p_accept_theory) < 0.04, (
        f"top_k=1 acceptance {empirical:.3f} should match filtered theory "
        f"{p_accept_theory} but scores against the unfiltered distribution"
    )


def test_speculative_greedy_rejection_uses_target_argmax():
    """A greedy rejection emits the target's argmax at the rejection
    position — not the argmax of the logit difference.

    Regression test: the old code sampled ``argmax(logits_target -
    logits_draft)``, which can pick a token the target rates lower.
    """
    from llm.generation.speculative import _verify_speculative_tokens

    vocab = 8
    # Target prefers token 0; token 1 is the target's second choice.
    p_log = torch.full((vocab,), -5.0, device=DEFAULT_DEVICE)
    p_log[0] = 10.0
    p_log[1] = 9.9
    # Draft's distribution makes token 1 plausible but keeps it unlikely
    # relative to token 0; the logit difference p - q peaks at token 1.
    q_log = torch.full((vocab,), -5.0, device=DEFAULT_DEVICE)
    q_log[0] = 9.99
    q_log[1] = 3.0
    target = _ConstLogitsModel(p_log)
    draft = _ConstLogitsModel(q_log)

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long, device=DEFAULT_DEVICE)
    correction_tokens = set()
    for _ in range(200):
        accept_count, bonus = _verify_speculative_tokens(
            target,
            draft,
            prompt,
            [1],
            temperature=0.0,
            top_k=None,
            top_p=None,
        )
        assert accept_count == 0
        if bonus is not None:
            correction_tokens.add(bonus)

    # The target's argmax is token 0, so every greedy correction is 0.
    assert correction_tokens == {0}


# --- Sampling-time penalties are honored during verification ---------------


class _DistinctDecodeTokenizer:
    """Tokenizer whose decode is a bijection on token ids (0 -> A, ...)."""

    pad_token_id = 0
    eos_token_id = 99

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + i) for i in ids)


def _make_bias_head_decoder(seed: int, vocab_size: int = 32):
    """Tiny decoder whose logits are a fixed bias vector (W=0)."""
    torch.manual_seed(seed)
    m = _make_tiny_decoder(seed=seed, vocab_size=vocab_size)
    with torch.no_grad():
        m.lm_head.weight.zero_()
        m.lm_head.bias.zero_()
        # Token 2 (in the prompt) is the unpenalized argmax; token 4 wins
        # once token 2 is penalized (5 < 6 after repetition_penalty=2).
        m.lm_head.bias[2] = 10.0
        m.lm_head.bias[4] = 6.0
    return m


def test_speculative_greedy_matches_eager_under_penalties():
    """Under greedy decoding the speculative backend must reproduce the
    eager backend token-for-token even when sampling-time penalties are
    active (repetition / frequency / presence).

    Regression test: verification, correction, and bonus sampling used to
    ignore the penalties, so e.g. ``repetition_penalty=2.0`` produced
    ``'CCCCCCCC'`` where eager produced ``'ECCCCCCC'``.
    """
    target = _make_bias_head_decoder(seed=0)
    draft = _make_bias_head_decoder(seed=1)
    tok = _DistinctDecodeTokenizer()
    prompt = "abc"

    for kwargs in (
        {"repetition_penalty": 2.0},
        {"frequency_penalty": 1.0},
        {"presence_penalty": 1.0},
    ):
        eager_out = eager_generate(target, tok, prompt, max_new_tokens=8, use_cache=False, temperature=0.0, **kwargs)
        spec_out = prompt + "".join(
            speculative_generate(
                target,
                draft,
                tok,
                prompt,
                max_new_tokens=8,
                gamma=3,
                temperature=0.0,
                **kwargs,
            )
        )
        assert spec_out == eager_out, (kwargs, eager_out, spec_out)


def test_speculative_greedy_rejection_uses_penalized_target_argmax():
    """The greedy rejection correction must be the **penalized** target
    argmax at the rejection position.

    Regression test: penalties were previously dropped in the verification
    step, so the correction came from the unpenalized distribution.
    """
    from llm.generation.speculative import _verify_speculative_tokens

    vocab = 32
    p_log = torch.full((vocab,), 0.0, device=DEFAULT_DEVICE)
    p_log[2] = 10.0  # unpenalized argmax (also present in the prompt)
    p_log[4] = 6.0  # wins once token 2 is penalized by repetition_penalty=2
    q_log = p_log.clone()
    target = _ConstLogitsModel(p_log)
    draft = _ConstLogitsModel(q_log)

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long, device=DEFAULT_DEVICE)
    corrections = set()
    for _ in range(200):
        accept_count, bonus = _verify_speculative_tokens(
            target,
            draft,
            prompt,
            [2],
            temperature=0.0,
            top_k=None,
            top_p=None,
            repetition_penalty=2.0,
        )
        assert accept_count == 0  # draft proposes 2; penalized argmax is 4
        if bonus is not None:
            corrections.add(bonus)

    assert corrections == {4}


# --- Backend registry integration ------------------------------------------


def test_speculative_backend_in_registry():
    """``get_generation_backend('speculative', ...)`` returns the backend."""
    ensure_backends_registered()
    assert "speculative" in BACKEND_REGISTRY.names()

    target = _make_tiny_decoder(seed=3)
    draft = _make_tiny_decoder(seed=3)
    backend = get_generation_backend("speculative", target_model=target, draft_model=draft, gamma=3)
    assert isinstance(backend, SpeculativeDecodingBackend)
    assert backend.target_model is target
    assert backend.draft_model is draft
    assert backend.gamma == 3


def test_speculative_backend_factory_requires_models():
    """Factory raises when models are not supplied."""
    ensure_backends_registered()
    with pytest.raises(ValueError, match="target_model"):
        get_generation_backend("speculative")


# --- Backend streaming end-to-end ----------------------------------------


def test_speculative_backend_streams():
    """The backend's ``stream`` produces the same greedy output as the
    standalone ``speculative_generate`` when draft == target."""
    from llm.generation.backends import GenerationConfig

    target = _make_tiny_decoder(seed=7)
    draft = _make_tiny_decoder(seed=7)
    tok = StubTokenizer()

    backend = SpeculativeDecodingBackend(target, draft, gamma=3)
    out = backend.generate(target, tok, "abc", config=GenerationConfig(max_new_tokens=4, temperature=0.0))
    # The path that goes through ``generate`` calls ``list(stream(...))``,
    # which goes through the speculative algorithm. Verify the call
    # doesn't blow up and yields the prompt + something.
    assert out.startswith("abc")
    assert len(out) >= len("abc")


def test_speculative_with_identical_draft_accepts_everything():
    """When the draft IS the target, acceptance is 1.0 and the output must match.

    The module docstring's claim #2 is that the sampled output distribution
    matches the target's — but every existing test runs at ``temperature=0.0``
    (greedy), so the SAMPLING path (acceptance ratio, residual correction) was
    never exercised against its defining property.

    With ``draft is target`` the ratio ``p/q`` is exactly 1 everywhere, so every
    draft token must be accepted and the emitted tokens must equal what the target
    alone would sample from the same RNG stream. This is the one case where the
    equality is exact rather than statistical, so it isolates the acceptance math
    from sampling noise.
    """
    tokenizer = StubTokenizer()
    model = _make_tiny_decoder(seed=0).to(DEFAULT_DEVICE).eval()

    prompt = "hello"
    torch.manual_seed(1234)
    reference = eager_generate(model, tokenizer, prompt, max_new_tokens=8, temperature=0.9, use_cache=False)

    torch.manual_seed(1234)
    speculative = "".join(
        speculative_generate(
            model,
            model,  # identical draft
            tokenizer,
            prompt,
            max_new_tokens=8,
            gamma=4,
            temperature=0.9,
        )
    )

    # ``eager_generate`` returns prompt + continuation; ``speculative_generate``
    # yields only the continuation, so compare on the continuation.
    expected_continuation = reference.removeprefix(prompt)
    assert speculative == expected_continuation, (
        f"identical draft produced {speculative!r} but target-only sampling produced {expected_continuation!r}"
    )


# --- Stop sequences -------------------------------------------------------
#
# ``speculative_generate`` carries its own buffering/truncation logic for the
# ``stop`` parameter (lines ~438-487): a decoded chunk is appended to a buffer,
# matched as a suffix, and only the text BEFORE the stop is yielded; a
# non-matching buffer longer than the longest stop is flushed a character at a
# time. That whole branch was uncovered — every existing stop test targets the
# eager backend, and the speculative suite only covered EOS halting. A wrong
# boundary here silently truncates or leaks part of the stop string into the
# response.


class _SequenceLogitsModel:
    """Duck-typed model that forces a predetermined token sequence.

    ``_verify_speculative_tokens`` reads ``model(full, kv_caches=None,
    use_cache=False)`` and takes the logits at positions ``T-1 .. T+gamma``. This
    stub returns a huge logit for the token the sequence dictates at each
    position, so the greedy path accepts everything and the generated ids are
    exactly ``sequence``. That makes stop-sequence behaviour deterministic
    instead of depending on a random tiny model's argmax.
    """

    def __init__(self, sequence: list[int], vocab: int = 32):
        self._sequence = sequence
        self._vocab = vocab
        # ``speculative_generate`` calls ``.eval()`` and reads
        # ``next(target.parameters()).device`` before any forward, so the stub
        # must look enough like an nn.Module for those two calls.
        self._device = torch.device(DEFAULT_DEVICE)

    def eval(self):
        return self

    def parameters(self):
        yield torch.zeros(1, device=self._device)

    def __call__(self, input_ids, kv_caches=None, use_cache=False):
        seq = input_ids.size(1)
        logits = torch.full((1, seq, self._vocab), -100.0, device=input_ids.device)
        # Position ``p`` predicts the NEXT token. ``input_ids`` here is
        # ``prompt + draft``, and the prompt is the single token id 0 (see
        # ``_CharByTokenTokenizer.encode``), so ``p == 0`` is the prediction
        # right after the prompt and must emit ``sequence[0]``.
        for pos in range(seq):
            idx = min(pos, len(self._sequence) - 1)
            logits[0, pos, self._sequence[idx]] = 100.0
        return logits


def _run_speculative_greedy(target_seq, draft_seq, tokenizer, *, max_new_tokens, **kwargs):
    """Run the speculative generator with a forced token sequence (greedy)."""
    from llm.generation.speculative import speculative_generate

    vocab = 32
    target = _SequenceLogitsModel(target_seq, vocab)
    draft = _SequenceLogitsModel(draft_seq, vocab)
    chunks = list(
        speculative_generate(
            target,
            draft,
            tokenizer,
            "x",
            max_new_tokens,
            gamma=1,
            temperature=0.0,
            **kwargs,
        )
    )
    return "".join(chunks)


class _CharByTokenTokenizer:
    """Decode token id ``i`` to ``chr(ord('a') + i)``; prompt is token 0."""

    pad_token_id = 31
    eos_token_id = None

    def encode(self, text):
        return [0]

    def decode(self, ids):
        return "".join(chr(ord("a") + i) for i in ids)


def test_speculative_stop_sequence_excluded_from_output():
    """The stop text must not appear in the returned string (OpenAI semantics).

    Token ids 1..6 decode to 'b','c','d','e','f','g'; the stop is 'efg', so the
    output must be 'bcd' and generation must not continue past it.
    """
    tok = _CharByTokenTokenizer()
    seq = [1, 2, 3, 4, 5, 6]  # b c d e f g
    out = _run_speculative_greedy(seq, seq, tok, max_new_tokens=6, stop="efg")
    assert "efg" not in out, f"stop sequence leaked into the output: {out!r}"
    assert out == "bcd", f"expected 'bcd' (text before the stop), got {out!r}"


def test_speculative_stop_at_the_first_token_returns_empty():
    """A stop matching immediately must yield nothing, not a partial prefix."""
    tok = _CharByTokenTokenizer()
    seq = [1, 2, 3]  # b c d
    out = _run_speculative_greedy(seq, seq, tok, max_new_tokens=3, stop="b")
    assert out == "", f"expected an empty result when the stop matches at once, got {out!r}"


def test_speculative_stop_never_matching_runs_to_the_window():
    """A stop that never appears must not truncate generation."""
    tok = _CharByTokenTokenizer()
    seq = [1, 2, 3]  # b c d
    out = _run_speculative_greedy(seq, seq, tok, max_new_tokens=3, stop="zzz")
    assert out == "bcd", f"a non-matching stop must not truncate the output, got {out!r}"


def test_speculative_list_of_stops_first_match_wins():
    """With several stops, the first one to appear terminates generation."""
    tok = _CharByTokenTokenizer()
    seq = [1, 2, 3, 4]  # b c d e
    out = _run_speculative_greedy(seq, seq, tok, max_new_tokens=4, stop=["cd", "de"])
    assert out == "b", f"expected 'b' (halt on 'cd', the earlier stop), got {out!r}"


def test_speculative_stop_does_not_drop_text_before_the_boundary_chunk():
    """Buffered text emitted before the stop must still be yielded.

    The generator buffers decoded chunks and only flushes the safe prefix once
    the buffer exceeds the longest stop. With a 3-char stop, the first two chars
    of a longer run live in the buffer; if the flush is wrong they are lost.
    """
    tok = _CharByTokenTokenizer()
    seq = [1, 2, 3, 4, 5, 6, 7]  # b c d e f g h
    out = _run_speculative_greedy(seq, seq, tok, max_new_tokens=7, stop="fgh")
    assert out == "bcde", f"expected 'bcde', got {out!r}"


def test_the_combined_accept_reject_output_matches_the_target_distribution():
    """The END-TO-END guarantee: emitted tokens follow the target distribution.

    The existing rejection test checks the two halves separately — the
    acceptance rate against ``min(1, p/q)`` and the correction against the
    normalized residual. The property that matters is the combination,

        accepted_mass = min(p, q)
        output        = min(p, q) + (1 - sum(min(p, q))) * normalize((p - q)+)
                      = p

    and a pair of individually-plausible halves can still compose wrong.

    The proposal MUST be sampled from the draft distribution ``q``. Forcing a
    fixed candidate (the obvious first attempt at this test) can only ever emit
    that candidate or residual support, so its output cannot equal a ``p`` with
    mass elsewhere — measured 0.24 deviation from ``p`` for an algorithm that is
    actually correct. Sampling the proposal reproduces ``p`` to 8e-4.
    """
    from llm.generation.speculative import _verify_speculative_tokens

    torch.manual_seed(0)
    vocab = 6
    p_log = torch.tensor([2.5, 2.0, 1.2, 0.4, -0.6, -1.4], device=DEFAULT_DEVICE)
    q_log = torch.tensor([0.8, 2.6, 1.6, 1.0, -0.2, -1.0], device=DEFAULT_DEVICE)
    target = _ConstLogitsModel(p_log)
    draft = _ConstLogitsModel(q_log)
    p = torch.softmax(p_log, -1)
    q = torch.softmax(q_log, -1)

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long, device=DEFAULT_DEVICE)
    n = 6000
    emitted = torch.zeros(vocab, device=DEFAULT_DEVICE)
    for _ in range(n):
        # Draw the candidate from the DRAFT, which is what the draft model does.
        x = int(torch.multinomial(q, 1))
        accept_count, bonus = _verify_speculative_tokens(
            target,
            draft,
            prompt,
            [x],
            temperature=1.0,
            top_k=None,
            top_p=None,
        )
        token = x if accept_count == 1 else bonus
        assert token is not None, "a verification call emitted no token at all"
        emitted[token] += 1

    empirical = emitted / emitted.sum()
    deviation = float((empirical - p).abs().max())
    assert deviation < 0.05, (
        f"emitted-token distribution deviates from the target by {deviation:.4f}; "
        f"empirical={empirical.tolist()} target={p.tolist()}"
    )


def test_the_draft_model_does_not_shift_the_output_when_it_equals_the_target():
    """With draft == target every token is accepted, so the output is exactly p.

    A useful control for the test above: it isolates the acceptance path from
    the correction path. If acceptance were systematically too strict, this
    would fall back to corrections and the emitted frequencies would still be
    right — which is why the rejection-side test is needed too — but a broken
    ACCEPT branch (rejecting when it should accept) shows up here as a changed
    acceptance rate.
    """
    from llm.generation.speculative import _verify_speculative_tokens

    torch.manual_seed(0)
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0], device=DEFAULT_DEVICE)
    model = _ConstLogitsModel(logits)
    x = int(torch.argmax(logits))

    prompt = torch.tensor([[4, 5]], dtype=torch.long, device=DEFAULT_DEVICE)
    acceptances = 0
    n = 500
    for _ in range(n):
        accept_count, _ = _verify_speculative_tokens(
            model,
            model,
            prompt,
            [x],
            temperature=1.0,
            top_k=None,
            top_p=None,
        )
        acceptances += accept_count

    # ratio = p/q = 1 for the identical model, so every proposal is accepted.
    assert acceptances == n, f"only {acceptances}/{n} proposals accepted when draft == target"


# --- the incremental decoder's held bytes at the end of a stream -----------
#
# ``speculative_generate`` decodes through the same ``IncrementalDecoder`` as the
# eager backend, which holds a multi-byte character's fragments until the rest
# arrives. This backend had NO ``finalize`` call, so every exit path (EOS, the
# token budget, and the post-loop flush) dropped whatever was held.


class _ByteLevelTokenizer:
    """Decode a token id to the byte fragment it stands for, joined per call.

    ``decode`` is a pure function of the ids, which is what the incremental
    decoder requires, and the fragments below split one character across three
    tokens the way a real byte-level vocabulary does.
    """

    pad_token_id = 99
    eos_token_id = 98

    def __init__(self) -> None:
        # 0 is the prompt token: a complete ASCII character.
        self._fragments = {0: "a", 1: b"\xe4", 2: b"\xb8", 3: b"\xad", 98: "", 99: ""}

    def encode(self, text: str) -> list[int]:
        return [0]

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self._fragments.get(i, b"") for i in ids)
        return raw.decode("utf-8", "replace")


def test_speculative_reassembles_a_character_split_across_its_tokens():
    """The backend decodes through ``IncrementalDecoder``, so a character split
    over three tokens arrives whole instead of as three replacement characters."""
    tok = _ByteLevelTokenizer()
    seq = [1, 2, 3]  # the three byte fragments of U+4E2D
    out = _run_speculative_greedy(seq, seq, tok, max_new_tokens=3)
    assert out == "中", f"a character split across tokens came out as {out!r}"


def test_speculative_flushes_the_held_bytes_when_eos_ends_the_stream():
    """EOS is its own exit path, and it can land between a character's bytes.

    ``_flush_held`` exists so every early return flushes; without a test that
    actually reaches one of them the helper could regress to ``return []`` and
    nothing would notice. ``eos_token_id`` must sit inside the stub model's
    vocabulary (32), which is why it is overridden here.
    """

    class _EosInVocab(_ByteLevelTokenizer):
        eos_token_id = 31

    tok = _EosInVocab()
    # Two of the three fragments of U+4E2D, then EOS: the character never
    # completes, so the held bytes are all that can be reported.
    out = _run_speculative_greedy([1, 2, 31], [1, 2, 31], tok, max_new_tokens=5)
    assert out, "EOS dropped the bytes the model had already produced"
    assert out == "\ufffd", f"unexpected output at EOS: {out!r}"


def test_speculative_reports_a_stream_that_stops_mid_character():
    """The stream ends one fragment short, so the held bytes must still surface.

    This is the case the backend had no ``finalize`` call for: the decoder holds
    a fragment until the rest of the character arrives, and when generation ends
    first nothing arrives. Dropping the held bytes silently truncated the reply.
    """
    tok = _ByteLevelTokenizer()
    out = _run_speculative_greedy([1, 2], [1, 2], tok, max_new_tokens=2)
    assert out, "the held fragment was dropped at the end of the stream"
    assert out == "\ufffd", f"an incomplete character should be reported, not invented: {out!r}"
