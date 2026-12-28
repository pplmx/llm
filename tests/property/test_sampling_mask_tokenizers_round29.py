"""Property tests for half-precision sampling, sdpa additive masks, empty ASR input and tokenizer specials.

Bugs (all ``example-guard`` records converted in round 29):

* ``5ba0acfb`` — ``sampling_probs`` divided logits by temperature in the
  model's dtype. With fp16 logits, large logits or small temperatures over-
  flowed to ``inf`` before softmax, producing NaN probabilities. It now widens
  the logits to float32 before scaling.
* ``4e1dbaa6`` — sdpa's complex path (window or causal + mask) silently
  dropped any non-bool ``attn_mask`` through a bare ``pass``: float additive
  masks and long 0/1 data-pipeline masks were ignored, so padding tokens
  attended. Non-bool masks are now converted to the additive/bool space and
  merged.
* ``4f77c3d2`` — ``tokens_to_spectrogram`` checked ``numel() == 0`` in the
  same condition as the range check, then built the error message with
  ``tokens.min().item()``, which itself crashes on an empty tensor. Empty is
  now its own branch with a clear ``ValueError``.
* ``42cfb242`` — ``SimpleCharacterTokenizer`` only special-cased ``<PAD>``,
  so a corpus declaring ``<EOS>``/``<BOS>`` never registered those markers and
  ``eos_token_id``/``bos_token_id`` stayed ``None``. Declared markers are now
  registered as real multi-char special tokens.
* ``f4c6e285`` — when a BPE vocab lacks ``[PAD]``, ``pad_token_id`` fell back
  to the unk id, but there was no way to notice the aliasing. The
  ``unk_token_id`` property now exposes it.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=15, deadline=None)
@given(
    temperature=st.floats(min_value=1e-7, max_value=1e-2, allow_nan=False, allow_infinity=False),
    logit_scale=st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_sampling_probs_widens_half_precision_logits(temperature: float, logit_scale: float) -> None:
    """Half-precision logits with a tiny temperature must still yield finite probabilities."""
    from llm.generation.sampling import sampling_probs

    logits = (torch.tensor([1.0, 0.5, -0.5, -1.0], dtype=torch.float16) * logit_scale).to(torch.float16)
    probs = sampling_probs(logits, temperature=temperature)
    assert torch.isfinite(probs).all()
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (probs >= 0).all()


@settings(max_examples=10, deadline=None)
@given(
    seq_len=st.integers(min_value=2, max_value=6),
    masked_col=st.integers(min_value=0, max_value=5),
)
def test_sdpa_complex_path_honors_float_additive_mask(seq_len: int, masked_col: int) -> None:
    """A float additive mask must not be dropped on the causal/window path."""
    from llm.core.attn.sdpa import sdpa

    if masked_col >= seq_len:
        return
    torch.manual_seed(0)
    q = torch.randn(1, 2, seq_len, 4)
    k = torch.randn(1, 2, seq_len, 4)
    v = torch.randn(1, 2, seq_len, 4)
    additive = torch.zeros(1, 1, 1, seq_len)
    additive[..., masked_col] = float("-inf")

    out = sdpa(q, k, v, attn_mask=additive, is_causal=True)
    causal = torch.full((seq_len, seq_len), float("-inf")).triu(1)
    expected_mask = causal.view(1, 1, seq_len, seq_len) + additive
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=expected_mask)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    out_window = sdpa(q, k, v, attn_mask=additive, window_size=max(1, seq_len // 2))
    window = torch.abs(torch.arange(seq_len)[:, None] - torch.arange(seq_len)[None, :]) > max(1, seq_len // 2)
    expected_window = (
        torch.zeros(seq_len, seq_len).masked_fill(window, float("-inf")).view(1, 1, seq_len, seq_len) + additive
    )
    ref_window = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=expected_window)
    torch.testing.assert_close(out_window, ref_window, atol=1e-5, rtol=1e-5)


@settings(max_examples=10, deadline=None)
@given(
    seq_len=st.integers(min_value=2, max_value=6),
    n_kept=st.integers(min_value=1, max_value=5),
)
def test_sdpa_complex_path_honors_long_01_mask(seq_len: int, n_kept: int) -> None:
    """Long 0/1 masks mark real tokens as 1=keep; padding tokens must be masked."""
    from llm.core.attn.sdpa import sdpa

    if n_kept >= seq_len:
        return
    torch.manual_seed(0)
    q = torch.randn(1, 2, seq_len, 4)
    k = torch.randn(1, 2, seq_len, 4)
    v = torch.randn(1, 2, seq_len, 4)
    attention_mask = torch.zeros(1, seq_len, dtype=torch.long)
    attention_mask[:, :n_kept] = 1

    out = sdpa(q, k, v, attn_mask=attention_mask, is_causal=True)
    causal = torch.full((seq_len, seq_len), float("-inf")).triu(1)
    pad = torch.zeros(seq_len, seq_len).masked_fill(
        (attention_mask[0] == 0).unsqueeze(0).expand(seq_len, -1), float("-inf")
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=(causal + pad).view(1, 1, seq_len, seq_len)
    )
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@settings(max_examples=10, deadline=None)
@given(
    n_frames=st.integers(min_value=8, max_value=32),
    n_mels=st.integers(min_value=4, max_value=16),
)
def test_tokens_to_spectrogram_empty_raises_value_error(n_frames: int, n_mels: int) -> None:
    """An empty tensor must report ValueError, not a torch reduction error."""
    from llm.multimodal.asr import tokens_to_spectrogram

    empty = torch.empty(0, dtype=torch.long)
    with pytest.raises(ValueError, match="non-empty"):
        tokens_to_spectrogram(empty, n_frames=n_frames, n_mels=n_mels, slot_h=1, vocab_size=8)


@settings(max_examples=10, deadline=None)
@given(has_eos=st.booleans(), has_bos=st.booleans(), extra_chars=st.integers(min_value=1, max_value=5))
def test_simple_tokenizer_registers_declared_eos_bos(has_eos: bool, has_bos: bool, extra_chars: int) -> None:
    """Declared <EOS>/<BOS> markers get real ids; undeclared ones stay None."""
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    corpus: list[str] = ["a", *[chr(ord("b") + i) for i in range(extra_chars)]]
    if has_eos:
        corpus.append("<EOS>")
    if has_bos:
        corpus.append("<BOS>")
    tokenizer = SimpleCharacterTokenizer(corpus)

    if has_eos:
        assert tokenizer.eos_token_id is not None
        assert tokenizer.encode("<EOS>") == [tokenizer.eos_token_id]
        assert tokenizer.itos[tokenizer.eos_token_id] == "<EOS>"
    else:
        assert tokenizer.eos_token_id is None

    if has_bos:
        assert tokenizer.bos_token_id is not None
        assert tokenizer.encode("<BOS>") == [tokenizer.bos_token_id]
    else:
        assert tokenizer.bos_token_id is None


@settings(max_examples=10, deadline=None)
@given(n_tokens=st.integers(min_value=1, max_value=8))
def test_bpe_unk_token_id_exposes_pad_alias_only_when_pad_missing(n_tokens: int) -> None:
    """unk_token_id must reveal whether pad_token_id fell back to unk."""
    from llm.tokenization.bpe_tokenizer import BPETokenizer

    tokenizer = BPETokenizer()
    for i in range(n_tokens):
        tokenizer.tokenizer.add_tokens([f"word{i}"])
    tokenizer.tokenizer.add_special_tokens(["<unk>"])
    assert tokenizer.unk_token_id == tokenizer.tokenizer.token_to_id("<unk>")
    assert tokenizer.pad_token_id == tokenizer.unk_token_id
    assert math.isfinite(float(tokenizer.pad_token_id))
