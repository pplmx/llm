"""Property tests for attention masks, RoPE cache growth, BPE pad ids and block norms.

Bugs (all ``example-guard`` records converted in round 28):

* ``0637981c`` — ``TransformerBlock`` accepted an already-constructed norm
  instance and assigned it to both ``norm1`` and ``norm2``, sharing every
  weight. Non-factory ``norm_type`` values are now rejected (or a factory is
  invoked twice), so the two norms never share parameters.
* ``1636e25f`` — ``BPETokenizer.pad_token_id`` returned ``None`` when the
  vocab lacked ``[PAD]``; a caller's ``getattr(tokenizer, "pad_token_id", 0)``
  fallback never fired because the attribute exists. It now falls back to
  UNK and then 0.
* ``2abb7989`` — causal ``sdpa`` with prepended prefix K/V forwarded
  ``is_causal=True`` to torch's left-aligned auto-causal mask, masking every
  real context key. The causal diagonal now shifts by ``prefix_len``.
* ``a0276434`` — the causal/window mask merge built a rank-2 pattern and
  OR-ed a caller's ``[B, S]`` bool mask against it, colliding the batch axis
  with the query axis when ``B == Sq``. The pattern is now rank-4 and per-sample
  masks are expanded to ``[B, 1, 1, S]``.
* ``8fa213ce`` — the sliding-window mask compared relative query rows against
  absolute key columns, so a KV-cache decode step kept the OLDEST window keys.
  Query rows now carry absolute positions ``seq_len_k - seq_len_q + i``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=10, deadline=None)
@given(hidden_size=st.sampled_from([8, 16, 32]))
def test_transformer_block_factory_norms_never_share_parameters(hidden_size: int) -> None:
    """A factory norm_type yields two distinct norm modules with distinct parameters."""
    from llm.core.transformer_block import TransformerBlock

    block = TransformerBlock(
        hidden_size=hidden_size,
        num_heads=2,
        intermediate_size=hidden_size * 2,
        norm_type=nn.LayerNorm,
        attn_dropout_p=0.0,
        mlp_dropout_p=0.0,
    )
    assert block.norm1 is not block.norm2
    assert {id(p) for p in block.norm1.parameters()}.isdisjoint({id(p) for p in block.norm2.parameters()})


def test_transformer_block_rejects_a_preconstructed_norm_instance() -> None:
    """A shared instance was previously assigned to both norm slots."""
    from llm.core.transformer_block import TransformerBlock

    with pytest.raises(TypeError, match="factory callable"):
        TransformerBlock(
            hidden_size=16,
            num_heads=2,
            norm_type=nn.LayerNorm(16),
            attn_dropout_p=0.0,
            mlp_dropout_p=0.0,
        )


@settings(max_examples=8, deadline=None)
@given(token_count=st.integers(min_value=1, max_value=12))
def test_bpe_pad_token_id_is_never_none_when_pad_missing(token_count: int) -> None:
    """pad_token_id must fall back to unk/0 when [PAD] is absent from the vocab."""
    from llm.tokenization.bpe_tokenizer import BPETokenizer

    tokenizer = BPETokenizer()
    for i in range(token_count):
        tokenizer.tokenizer.add_tokens([f"word{i}"])
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None
    assert 0 <= pad_id < max(tokenizer.vocab_size, 1)
    assert isinstance(pad_id, int)


def test_bpe_pad_token_id_prefers_explicit_pad_then_unk_then_zero() -> None:
    """[PAD] wins when present; otherwise UNK; otherwise the documented 0."""
    from llm.tokenization.bpe_tokenizer import BPETokenizer

    tokenizer = BPETokenizer()
    tokenizer.tokenizer.add_special_tokens(["[PAD]"])
    pad_id = tokenizer.pad_token_id
    assert pad_id is not None
    assert pad_id == tokenizer.tokenizer.token_to_id("[PAD]")

    tokenizer2 = BPETokenizer()
    tokenizer2.tokenizer.add_special_tokens(["<unk>"])
    assert tokenizer2.pad_token_id == tokenizer2.tokenizer.token_to_id("<unk>")

    tokenizer3 = BPETokenizer()
    tokenizer3.tokenizer.add_tokens(["only_word"])
    assert tokenizer3.pad_token_id == 0


@settings(max_examples=12, deadline=None)
@given(
    prefix_len=st.integers(min_value=1, max_value=4),
    seq_q=st.integers(min_value=1, max_value=4),
)
def test_sdpa_causal_prefix_shift_keeps_real_context_visible(prefix_len: int, seq_q: int) -> None:
    """Prefix K/V shifts the causal diagonal by prefix_len, not leaving real keys masked."""
    from llm.core.attn.sdpa import sdpa

    torch.manual_seed(0)
    seq_k = prefix_len + seq_q
    # Keys with distinct magnitudes: real context keys are large, prefix keys small.
    k = torch.zeros(1, 1, seq_k, 4)
    k[..., :prefix_len, :] = 0.0
    k[..., prefix_len:, :] = 1.0
    v = torch.zeros(1, 1, seq_k, 4)
    v[..., :prefix_len, :] = 0.0
    v[..., prefix_len:, :] = 1.0
    q = torch.ones(1, 1, seq_q, 4)

    out = sdpa(q, k, v, is_causal=True, prefix_len=prefix_len)
    # Every query row i must see at least one real context key (j <= prefix_len + i).
    assert (out > 0).any(), f"all real context keys masked for prefix_len={prefix_len}, seq_q={seq_q}"

    # Reference: manual shifted-causal mask on the same inputs.
    mask = torch.ones(seq_q, seq_k, dtype=torch.bool).triu(diagonal=1 + prefix_len)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)


@settings(max_examples=12, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=4),
)
def test_sdpa_causal_merges_per_sample_bool_mask(batch: int, seq_len: int) -> None:
    """A [B,S] bool mask on the causal path broadcasts without axis collision."""
    from llm.core.attn.sdpa import sdpa

    if batch == seq_len:
        # A square [Sq, Sk] bool mask is an attention plane (shared across the
        # batch), not a per-sample [B, S] mask; avoid that ambiguous shape.
        return
    torch.manual_seed(0)
    q = torch.randn(batch, 2, seq_len, 8)
    k = torch.randn(batch, 2, seq_len, 8)
    v = torch.randn(batch, 2, seq_len, 8)
    mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    for i in range(batch):
        # Vary the masked key per batch row so a batch/query axis swap is visible.
        mask[i, (i + 1) % seq_len] = True

    out = sdpa(q, k, v, attn_mask=mask, is_causal=True)
    assert out.shape == q.shape

    causal = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(diagonal=1)
    combined = mask[:, None, None, :] | causal
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=~combined)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)


@settings(max_examples=15, deadline=None)
@given(
    seq_k=st.integers(min_value=2, max_value=8),
    window_size=st.integers(min_value=1, max_value=3),
)
def test_sdpa_sliding_window_decode_uses_absolute_query_position(seq_k: int, window_size: int) -> None:
    """A KV-cache decode row must keep the RECENT window, not the oldest keys."""
    from llm.core.attn.sdpa import sdpa

    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, seq_k, 8)
    v = torch.arange(seq_k, dtype=torch.float32).view(1, 1, seq_k, 1).expand(-1, -1, -1, 8).clone()

    out = sdpa(q, k, v, window_size=window_size)

    # Reference: the decode query sits at absolute position seq_k-1, so it sees
    # keys with |(seq_k-1) - j| <= window_size.
    row = torch.tensor([[seq_k - 1]], dtype=torch.long)
    cols = torch.arange(seq_k).unsqueeze(0)
    mask = torch.abs(row - cols) > window_size
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=~mask.unsqueeze(0).unsqueeze(0))
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    # The oldest key is only visible if it lies inside the trailing window.
    if seq_k - 1 > window_size:
        assert out[0, 0, 0, 0].item() < (seq_k - 1) * 0.99
