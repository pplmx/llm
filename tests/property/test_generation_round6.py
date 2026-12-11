"""Property tests for eager generation guards (EOS halt, zero budget, request bounds).

Bugs:

* ``86481345`` — the eager loop had no EOS halt: it decoded through
  ``max_new_tokens`` past the tokenizer's EOS, folding junk into the output.
* ``3a0b70f1`` — ``batch_generate`` with ``max_new_tokens=0`` and a stop sequence
  crashed: the loop that defines ``generated_part`` never ran, and the result
  assembly read an unbound local.
* ``0c32a1a6`` — the serving routes validated ``max_new_tokens`` only against the
  model window; a prompt that already ate the (possibly smaller) engine KV
  window passed the check and failed inside the already-started SSE.
"""

from __future__ import annotations

import functools
import types

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.generation.eager import batch_generate, stream_generate
from llm.models.decoder import DecoderModel
from llm.runtime.tokenizer_factory import DEFAULT_SIMPLE_CORPUS
from llm.serving.errors import APIError
from llm.serving.routers.generate import _validate_generation_bounds
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer


@functools.cache
def _tokenizer() -> SimpleCharacterTokenizer:
    return SimpleCharacterTokenizer(DEFAULT_SIMPLE_CORPUS)


@functools.cache
def _model() -> DecoderModel:
    return DecoderModel(
        vocab_size=_tokenizer().vocab_size,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=32,
        device="cpu",
    )


def _forcing_processor(ids: list[int]):
    pending = list(ids)

    def processor(logits: torch.Tensor, _text: str) -> torch.Tensor:
        if not pending:
            return logits
        target = pending.pop(0)
        masked = torch.full_like(logits, -1e9)
        masked[target] = 0.0
        return masked

    return processor


@settings(max_examples=8, deadline=None, derandomize=True)
@given(prefix=st.text(alphabet="abc", min_size=1, max_size=3), junk=st.text(alphabet="ac", min_size=1, max_size=3))
def test_eager_stream_halts_on_eos_and_excludes_the_junk_after_it(prefix: str, junk: str) -> None:
    tokenizer = _tokenizer()
    eos = tokenizer.eos_token_id
    assert eos is not None
    forced = [*tokenizer.encode(prefix), eos, *tokenizer.encode(junk)]
    output = "".join(
        stream_generate(
            _model(),
            tokenizer,
            tokenizer.decode(tokenizer.encode("d")),
            max_new_tokens=len(forced),
            temperature=0.0,
            use_cache=True,
            logits_processor=_forcing_processor(forced),
        )
    )
    assert output == prefix, f"EOS did not halt generation: got {output!r} for prefix {prefix!r} and junk {junk!r}"


class _ScriptedModel(torch.nn.Module):
    """Tiny model double that emits a fixed token-id script, one id per step."""

    def __init__(self, script: list[int], vocab_size: int, max_seq_len: int = 32) -> None:
        super().__init__()
        self.script = script
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.step = 0
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: object = None,
        use_cache: bool = True,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (kv_caches, use_cache, attn_mask)
        batch, seq = input_ids.shape
        logits = torch.full((batch, seq, self.vocab_size), -10.0)
        target = self.script[min(self.step, len(self.script) - 1)] if self.script else 0
        logits[:, -1, target] = 10.0
        self.step += 1
        return logits


@settings(max_examples=10, deadline=None)
@given(stop=st.sampled_from(["b", ["b"], "ab"]))
def test_a_zero_token_budget_with_a_stop_sequence_returns_the_prompt(stop: str | list[str]) -> None:
    """No decode step ran, so there is no generated part — it must not be unbound."""
    tokenizer = SimpleCharacterTokenizer(["ab"])
    model = _ScriptedModel([], vocab_size=tokenizer.vocab_size)
    assert batch_generate(model, tokenizer, ["a"], 0, stop=stop, use_cache=False) == ["a"]


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    prompt_len=st.integers(min_value=1, max_value=20),
    max_new_tokens=st.integers(min_value=1, max_value=32),
    model_max=st.integers(min_value=2, max_value=40),
    engine_max=st.one_of(st.none(), st.integers(min_value=2, max_value=40)),
)
def test_generation_bounds_cover_the_engine_window(
    prompt_len: int,
    max_new_tokens: int,
    model_max: int,
    engine_max: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt that fills the engine window must fail before the SSE starts."""
    engine = types.SimpleNamespace(max_seq_len=engine_max) if engine_max is not None else None
    service = types.SimpleNamespace(
        model=types.SimpleNamespace(max_seq_len=model_max),
        backend=types.SimpleNamespace(engine=engine),
        tokenizer=types.SimpleNamespace(encode=lambda text: [0] * len(text)),
    )
    import llm.serving.routers.generate as generate_router

    monkeypatch.setattr(generate_router, "_require_generation_service", lambda: service)
    prompt = "x" * prompt_len
    budget = min(value for value in (model_max, engine_max) if isinstance(value, int))
    expected_failure = max_new_tokens >= model_max or prompt_len + max_new_tokens > budget
    if expected_failure:
        with pytest.raises(APIError):
            _validate_generation_bounds(prompt, max_new_tokens)
    else:
        _validate_generation_bounds(prompt, max_new_tokens)
