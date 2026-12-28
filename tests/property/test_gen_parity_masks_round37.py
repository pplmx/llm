"""Property tests for speculative context parity, filtered acceptance, undecodable masks, batch truncation and lm_eval string stops.

Bugs (all ``example-guard`` records converted in round 37):

* ``04572e77`` — ``speculative_generate`` rebuilt the full context each round
  without checking ``max_seq_len``, so a prompt longer than the context crashed
  with "Sequence endpoint ... exceeds maximum sequence length" while eager
  truncated. The speculative backend now guards/truncates like eager.
* ``22183f75`` — ``_verify_speculative_tokens`` scored acceptance against the
  raw full-vocab softmax, but ``sample_next_token`` draws from the
  temperature/top-k/top-p filtered distribution. With top_k/top_p set it could
  accept tokens the samplers would mask; acceptance now uses ``sampling_probs``.
* ``9be98d9b`` — a padded-vocab model could sample an id in
  ``[tokenizer_vocab, model_vocab)`` whose decode raises ``KeyError``
  mid-stream. ``mask_undecodable_logits`` now masks the tail.
* ``aad2a56a`` — ``batch_generate`` truncated the padded input tensor but not
  the ``generated_ids`` lists, so penalty helpers saw token ids the model never
  attended to. Prompt truncation now happens before padding and
  ``generated_ids`` seeding.
* ``7bba7f44`` — lm_eval ``generate_until`` only matched token-id stops; string
  ``until`` entries are what lm_eval passes for almost every generation task,
  so generation ran to ``max_gen_toks`` with the delimiter embedded.
  ``_matches_any_stop`` now decodes generated ids and matches string suffixes.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


class _Tok:
    pad_token_id = 0
    eos_token_id = None
    vocab_size = 8

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 5 + 1 for c in text] or [1]

    def decode(self, ids) -> str:
        return "".join(chr(ord("a") + (i % 8)) for i in ids)


@settings(max_examples=6, deadline=None)
@given(
    prompt_len=st.integers(min_value=6, max_value=10),
    max_new_tokens=st.integers(min_value=1, max_value=2),
)
def test_speculative_truncates_long_prompt_like_eager(prompt_len: int, max_new_tokens: int) -> None:
    """A prompt longer than max_seq_len is truncated rather than crashing."""
    from llm.generation.eager import stream_generate
    from llm.generation.speculative import speculative_generate

    class _Model:
        max_seq_len = 8

        def __init__(self) -> None:
            self._w = torch.nn.Parameter(torch.zeros(1))
            self.transformer_blocks = [
                type("_Blk", (), {"self_attn": type("_A", (), {"num_kv_heads": 1, "head_dim": 4})()})()
            ]

        def parameters(self):
            return iter([self._w])

        def eval(self):
            return self

        def __call__(self, input_ids, kv_caches=None, use_cache=False, attn_mask=None):
            b, s = input_ids.shape
            if s > self.max_seq_len:
                raise ValueError(f"Sequence endpoint {s} exceeds maximum sequence length {self.max_seq_len}")
            logits = torch.zeros(b, s, 8)
            logits[:, :, 2] = 10.0
            if use_cache:
                return logits, kv_caches
            return logits

    tok = _Tok()
    prompt = "x" * prompt_len
    spec_out = list(
        speculative_generate(_Model(), _Model(), tok, prompt, max_new_tokens=max_new_tokens, gamma=2, temperature=0.0)
    )
    eager_out = list(stream_generate(_Model(), tok, prompt, max_new_tokens=max_new_tokens, temperature=0.0))
    assert spec_out == eager_out


@settings(max_examples=6, deadline=None)
@given(gamma=st.integers(min_value=1, max_value=3))
def test_speculative_acceptance_uses_filtered_distribution(gamma: int) -> None:
    """With top_k=1 the draft proposes its argmax; the target's filtered dist rejects it."""
    from llm.generation.speculative import _verify_speculative_tokens

    torch.manual_seed(0)
    vocab = 8
    # Target prefers token 0; draft proposes token 1.
    p_log = torch.full((vocab,), 0.0)
    p_log[0] = 3.0
    p_log[1] = 1.2
    q_log = torch.full((vocab,), -1.0)
    q_log[0] = 0.1
    q_log[1] = 3.0

    class _M:
        def __init__(self, v):
            self.v = v

        def __call__(self, input_ids, kv_caches=None, use_cache=False):
            return self.v.expand(input_ids.size(1), -1).unsqueeze(0)

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    n = 200
    accepted = 0
    for _ in range(n):
        accept_count, _bonus = _verify_speculative_tokens(
            _M(p_log), _M(q_log), prompt, [1] * gamma, temperature=1.0, top_k=1, top_p=None
        )
        accepted += int(accept_count == gamma)
    # top_k=1: the target's filtered distribution puts zero mass on token 1,
    # so acceptance probability is 0; the unfiltered softmax would accept ~13%.
    assert accepted == 0


@settings(max_examples=8, deadline=None)
@given(vocab=st.integers(min_value=4, max_value=10), tok_vocab=st.integers(min_value=2, max_value=3))
def test_mask_undecodable_logits_pins_tail_to_neg_inf(vocab: int, tok_vocab: int) -> None:
    """Logits for token ids the tokenizer cannot decode must be masked out."""
    from llm.generation.sampling import mask_undecodable_logits

    logits = torch.zeros(vocab)
    mask_undecodable_logits(logits, tok_vocab)
    if tok_vocab < vocab:
        assert torch.isinf(logits[tok_vocab:]).all()
        assert (logits[tok_vocab:] < 0).all()
        assert not torch.isinf(logits[:tok_vocab]).any()
    else:
        assert (logits == 0).all()


@settings(max_examples=6, deadline=None)
@given(
    prompt_len=st.integers(min_value=6, max_value=10),
    max_new_tokens=st.integers(min_value=1, max_value=2),
    penalty=st.floats(min_value=1.1, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_batch_generate_truncates_before_penalties(prompt_len: int, max_new_tokens: int, penalty: float) -> None:
    """batch_generate must seed generated_ids from the truncated prompt."""
    from llm.generation.eager import batch_generate

    class _Model:
        max_seq_len = 8

        def __init__(self) -> None:
            self._w = torch.nn.Parameter(torch.zeros(1))
            self.transformer_blocks = [
                type("_Blk", (), {"self_attn": type("_A", (), {"num_kv_heads": 1, "head_dim": 4})()})()
            ]

        def parameters(self):
            return iter([self._w])

        def eval(self):
            return self

        def __call__(self, input_ids, kv_caches=None, use_cache=False, attn_mask=None):
            b, s = input_ids.shape
            logits = torch.zeros(b, s, 8)
            logits[:, :, 2] = 10.0
            if use_cache:
                return logits, kv_caches
            return logits

    tok = _Tok()
    long_prompt = "x" * prompt_len
    out_long = batch_generate(
        _Model(),
        tok,
        [long_prompt],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        repetition_penalty=penalty,
    )
    # Equivalent to passing the already-truncated prompt explicitly.
    keep = max(1, 8 - max_new_tokens)
    out_trunc = batch_generate(
        _Model(),
        tok,
        [long_prompt[-keep:]],
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        repetition_penalty=penalty,
    )
    assert out_long == out_trunc


@settings(max_examples=6, deadline=None)
@given(stop=st.sampled_from(["ab", "ba"]))
def test_lm_eval_generate_until_stops_on_string_until(stop: str) -> None:
    """A string until must halt generation early instead of running to max_gen_toks."""
    from llm.evaluation.harness.lm_eval_lm import LlamaLmEvalLM

    pytest.importorskip("lm_eval")

    class _Model:
        max_seq_len = 64
        vocab_size = 4

        def __init__(self) -> None:
            self.calls = 0

        def parameters(self):
            return iter([torch.zeros(1)])

        def eval(self):
            return self

        def __call__(self, input_ids, use_cache=None):
            b, s = input_ids.shape
            logits = torch.zeros(b, s, self.vocab_size)
            self.calls += 1
            first = 0 if stop == "ab" else 1
            second = 1 - first
            logits[:, :, first if self.calls % 2 == 1 else second] = 10.0
            return logits

    class _EvalTok:
        eos_token_id = None

        def encode(self, text: str, add_special_tokens: bool = False):
            return [1] * max(1, len(text))

        def decode(self, ids):
            return "".join("a" if i == 0 else "b" for i in ids)

    class _Req:
        args = ("ctx", {"until": [stop], "max_gen_toks": 12})

    model = _Model()
    lm = LlamaLmEvalLM(model, _EvalTok(), batch_size=1, max_length=64)
    out = lm.generate_until([_Req()])
    assert len(out) == 1
    # With the string stop honoured, generation halts as soon as the decoded
    # suffix equals the stop (2 model calls); otherwise it runs all 12 tokens.
    assert model.calls < 12, f"generate_until did not stop on string until {stop!r} after {model.calls} calls"
    assert stop not in out[0]
