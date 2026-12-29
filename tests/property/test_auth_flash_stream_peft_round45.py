"""Property tests for auth byte comparison, flash block kwargs, streaming tail, PEFT shapes and eval state.

Bugs (all ``example-guard`` records converted in round 45):

* ``4ef96d64`` / ``768e06d2`` — API credentials were compared with
  ``hmac.compare_digest`` on ``str`` operands, which raises ``TypeError`` for
  non-ASCII header values (latin-1 decoded by ASGI) and crashed auth with a
  500 instead of answering 403. Comparison now happens on UTF-8 bytes.
* ``f7ada338`` — ``TransformerBlock`` always threads ``window_size=`` and the
  RoPE kwargs, but ``FlashAttention.__init__`` declared none of them: every
  ``attn_impl='flash_attn'`` model build raised ``TypeError``. The constructor
  now accepts and honours them.
* ``dd66718c`` — the streaming window loop dropped the entire remaining buffer
  at every boundary when ``overlap == 0``, so a line longer than one window
  contributed only its first window. The tail now carries into the next window.
* ``6e1383b3`` — ``load_peft`` copied adapter tensors positionally with only a
  count check; a same-count, different-shape layout (e.g. LoRA rank 4 into
  rank 16) raised a cryptic ``copy_`` size error. It now raises a shape-aware
  ``RuntimeError`` naming the param and both shapes.
* ``f8631071`` — ``EvaluationCallback._last_eval_step`` was not checkpointed,
  so a resumed run re-evaluated the checkpoint's optimizer step once. It is now
  persisted and restored through get/load_checkpoint_state.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=6, deadline=None)
@given(provided=st.text(alphabet="abcdef0123-", min_size=1, max_size=8))
def test_api_key_check_uses_constant_time_comparison(provided: str) -> None:
    """Auth must compare credentials via hmac.compare_digest, not ``==``."""
    from unittest.mock import patch

    from llm.serving import api
    from llm.serving import auth as auth_mod
    from llm.serving.errors import APIError

    original = api.config.api_key
    api.config.api_key = "expected-secret-123"
    calls: list[tuple[str, str]] = []
    real = auth_mod.hmac.compare_digest

    def spy(left, right):
        calls.append((left, right))
        return real(left, right)

    try:
        with patch.object(auth_mod.hmac, "compare_digest", spy), contextlib.suppress(APIError):
            assert asyncio.run(api.get_api_key(api_key_header_value=provided, auth_header=None)) == provided
        assert calls, "the auth dependency must route credential comparison through hmac.compare_digest"
    finally:
        api.config.api_key = original


@settings(max_examples=8, deadline=None)
@given(suffix=st.text(alphabet="éñü中Ω", min_size=1, max_size=4))
def test_credentials_match_accepts_non_ascii(suffix: str) -> None:
    """Non-ASCII header credentials must compare as UTF-8 bytes, not raise TypeError."""
    from llm.serving import api
    from llm.serving.auth import _credentials_match
    from llm.serving.errors import APIError, ErrorCode

    expected = "key-" + suffix
    assert _credentials_match(expected, expected) is True
    assert _credentials_match("wrong-" + suffix, expected) is False

    original = api.config.api_key
    api.config.api_key = expected
    try:
        assert asyncio.run(api.get_api_key(api_key_header_value=expected, auth_header=None)) == expected
        with pytest.raises(APIError) as exc_info:
            asyncio.run(api.get_api_key(api_key_header_value="other-é", auth_header=None))
        assert exc_info.value.status_code == 403
        assert exc_info.value.code == ErrorCode.UNAUTHORIZED.value
    finally:
        api.config.api_key = original


@settings(max_examples=4, deadline=None)
@given(window=st.sampled_from([None, 2, 4]), rope=st.booleans())
def test_flash_attention_accepts_block_kwargs(window: int | None, rope: bool) -> None:
    """TransformerBlock threads window_size and RoPE kwargs; FlashAttention must accept them."""
    from unittest.mock import patch

    from llm.core.attn.flash_attn import FlashAttention

    kwargs: dict[str, object] = {
        "hidden_size": 16,
        "num_heads": 2,
        "window_size": window,
        "use_rope": rope,
    }
    if rope:
        kwargs["max_seq_len"] = 16
    with patch("llm.core.attn.flash_attn.FLASH_ATTN_AVAILABLE", True):
        attn = FlashAttention(**kwargs)  # type: ignore[arg-type]
    assert attn.window_size == window
    assert attn.use_rope is rope
    if rope:
        assert attn.rope is not None
    else:
        assert not hasattr(attn, "rope")


class _SingleLineSource:
    """Text source yielding exactly one line."""

    def __init__(self, text: str) -> None:
        self.text = text

    def iter_texts(self, skip: int = 0):
        if skip == 0:
            yield self.text


@settings(max_examples=4, deadline=None)
@given(pair=st.sampled_from([(20, 4), (13, 5), (17, 2), (9, 3)]))
def test_streaming_window_tail_is_not_discarded(pair: tuple[int, int]) -> None:
    """A line longer than one window must emit every full window at overlap=0."""
    from llm.data.datasets.streaming import StreamingTextDataset
    from tests.support.tokenizers import LineTokenizer

    length, window = pair
    line = "".join(chr(33 + (i % 60)) for i in range(length))
    tok = LineTokenizer()
    dataset = StreamingTextDataset(
        text_source=_SingleLineSource(line),
        tokenizer=tok,
        max_seq_len=window,
        overlap=0,
        rank=0,
        world_size=1,
    )
    emitted = [int(token) for sample in dataset for token in sample["input_ids"]]
    expected = [ord(char) % tok.modulus for char in line]
    assert emitted == expected[: len(emitted)], "emitted tokens must be a contiguous prefix of the corpus"
    assert len(emitted) == (length // window) * window, (
        f"all full windows must be emitted: got {len(emitted)} tokens for length={length}, window={window}"
    )


class _TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(pair=st.sampled_from([(2, 4), (4, 8), (8, 4)]))
def test_load_peft_shape_mismatch_names_param_and_shapes(pair: tuple[int, int], tmp_path_factory) -> None:
    """A same-count LoRA rank mismatch must raise a shape-aware error, not copy_ RuntimeError."""
    from llm.core.lora import apply_lora
    from llm.core.peft import load_peft, save_peft

    src_rank, dst_rank = pair
    torch.manual_seed(0)
    src = _TinyMLP()
    apply_lora(src, rank=src_rank, alpha=2.0)
    path = tmp_path_factory.mktemp("peft") / "adapter.bin"
    save_peft(src, path, "lora")

    torch.manual_seed(0)
    dst = _TinyMLP()
    apply_lora(dst, rank=dst_rank, alpha=2.0)
    with pytest.raises(RuntimeError, match=r"shape mismatch") as exc_info:
        load_peft(dst, path, "lora")
    message = str(exc_info.value)
    assert "PEFT adapter param" in message
    assert "checkpoint has" in message
    assert "live model has" in message


@settings(max_examples=4, deadline=None)
@given(interval=st.integers(min_value=2, max_value=5), multiple=st.integers(min_value=1, max_value=3))
def test_evaluation_callback_persists_last_eval_step(interval: int, multiple: int) -> None:
    """Resumed callback must restore last_eval_step and not re-evaluate the checkpoint step."""
    from llm.training.core.callbacks import EvaluationCallback

    class _Runner:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, model):
            self.calls += 1
            return {"perplexity": 2.0}

    boundary = interval * multiple
    cb = EvaluationCallback(eval_runner=_Runner(), eval_interval=interval)
    cb._last_eval_step = boundary
    state = cb.get_checkpoint_state()
    assert state is not None
    assert state["periodic_eval"]["last_eval_step"] == boundary

    runner = _Runner()
    resumed = EvaluationCallback(eval_runner=runner, eval_interval=interval)
    resumed.load_checkpoint_state(state)
    assert resumed._last_eval_step == boundary

    class _Model:
        training = True

        def eval(self):
            self.training = False
            return self

        def train(self, mode: bool = True):
            self.training = mode
            return self

    class _Engine:
        rank = 0

        def __init__(self, step: int) -> None:
            self.global_step = step
            self.model = _Model()

        def log_metrics(self, metrics):
            pass

    resumed.set_engine(_Engine(boundary))  # type: ignore[arg-type]
    resumed.on_train_step_end(0, 0, torch.tensor(1.0), {})
    assert runner.calls == 0, "resume must not re-evaluate the checkpoint's step"
