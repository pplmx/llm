"""Regression tests for the vectorized paged-attention gather path (decode + prefill).

``paged_attention_forward`` dispatches one-query-token batches to
``_paged_attention_decode``, which gathers K/V with one advanced-indexing
operation instead of a Python loop over rows and blocks. These tests pin the
equivalence to a literal per-row reference and the edge cases the old loop
handled specially: padded block tables, short rows in a longer batch, zero
length rows, GQA, scrambled physical blocks and the legacy 5-D cache layout.

The reference below is deliberately written the slow, obvious way: for each
row, take each real token's block/slot, stack K/V, run scaled dot-product
attention. It does not call the implementation's gather helper.
"""

from __future__ import annotations

import hypothesis
import hypothesis.strategies as st
import pytest
import torch

from llm.core.paged_attention.attention import paged_attention_forward


def _reference_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
    query_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """One row at a time, literal gather + mask + softmax; zeros for empty rows."""
    batch_size, num_heads, query_len, head_dim = q.shape
    out = torch.zeros_like(q)
    key_index = torch.arange(max(int(seq_lens.max()), query_len))
    for row in range(batch_size):
        seq_len = int(seq_lens[row])
        if seq_len == 0:
            continue
        blocks = (seq_len + block_size - 1) // block_size
        ids = block_tables[row, :blocks]
        k_rows = []
        v_rows = []
        for position in range(seq_len):
            block_id = int(ids[position // block_size])
            offset = position % block_size
            assert block_id >= 0
            k_rows.append(k_cache[block_id, :, offset, :])
            v_rows.append(v_cache[block_id, :, offset, :])
        k = torch.stack(k_rows, dim=0)  # [S, num_kv_heads, D]
        v = torch.stack(v_rows, dim=0)
        if num_kv_heads != num_heads:
            repeat = num_heads // num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        scores = torch.einsum("hqd,shd->hqs", q[row], k) * head_dim**-0.5
        mask = torch.zeros((query_len, seq_len), dtype=torch.bool)
        if query_len > 1 and (query_lens is None or int(query_lens[row]) > 1):
            mask = key_index[:seq_len].reshape(1, -1) > torch.arange(query_len).reshape(-1, 1)
        weights = torch.softmax(scores.masked_fill(mask.unsqueeze(0), float("-inf")), dim=-1)
        out[row] = torch.einsum("hqs,shd->hqd", weights, v)
    return out


def _random_case(
    batch_size: int,
    max_seq_len: int,
    block_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seed: int,
    query_len: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    blocks_per_row = (max_seq_len + block_size - 1) // block_size
    num_blocks = blocks_per_row * batch_size + 4
    k_cache = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, generator=generator)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.full((batch_size, blocks_per_row + 2), -1, dtype=torch.long)
    seq_lens = torch.empty(batch_size, dtype=torch.long)
    for row in range(batch_size):
        ids = torch.randperm(num_blocks, generator=generator)[:blocks_per_row]
        block_tables[row, :blocks_per_row] = ids
        seq_lens[row] = int(torch.randint(query_len, max_seq_len + 1, (1,), generator=generator).item())
    q = torch.randn(batch_size, num_heads, query_len, head_dim, generator=generator)
    return q, k_cache, v_cache, block_tables, seq_lens


@hypothesis.settings(max_examples=25, deadline=None)
@hypothesis.given(
    batch_size=st.integers(min_value=1, max_value=4),
    max_seq_len=st.integers(min_value=1, max_value=20),
    block_size=st.integers(min_value=1, max_value=4),
    num_kv_heads=st.integers(min_value=1, max_value=2),
    head_factor=st.integers(min_value=1, max_value=2),
    head_dim=st.integers(min_value=2, max_value=8),
)
def test_decode_matches_literal_reference_on_random_tables(
    batch_size: int,
    max_seq_len: int,
    block_size: int,
    num_kv_heads: int,
    head_factor: int,
    head_dim: int,
) -> None:
    """Random block tables, -1 padding and mixed row lengths must match exactly."""
    q, k_cache, v_cache, block_tables, seq_lens = _random_case(
        batch_size,
        max_seq_len,
        block_size,
        num_kv_heads * head_factor,
        num_kv_heads,
        head_dim,
        seed=batch_size * 1000 + max_seq_len,
    )
    expected = _reference_attention(
        q, k_cache, v_cache, block_tables, seq_lens, num_kv_heads=num_kv_heads, block_size=block_size
    )
    actual = paged_attention_forward(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        query_lens=torch.ones(batch_size, dtype=torch.long),
    )
    assert actual.shape == q.shape
    assert torch.allclose(actual, expected, atol=1e-6), f"max|delta|={(actual - expected).abs().max().item():.3e}"


@hypothesis.settings(max_examples=15, deadline=None)
@hypothesis.given(
    batch_size=st.integers(min_value=1, max_value=3),
    max_seq_len=st.integers(min_value=2, max_value=12),
    query_len=st.integers(min_value=2, max_value=8),
    block_size=st.integers(min_value=1, max_value=4),
    num_kv_heads=st.integers(min_value=1, max_value=2),
    head_factor=st.integers(min_value=1, max_value=2),
    head_dim=st.integers(min_value=2, max_value=6),
    use_query_lens=st.booleans(),
)
def test_prefill_matches_literal_reference(
    batch_size: int,
    max_seq_len: int,
    query_len: int,
    block_size: int,
    num_kv_heads: int,
    head_factor: int,
    head_dim: int,
    use_query_lens: bool,
) -> None:
    """Multi-query prefill must match the literal causal reference row by row."""
    hypothesis.assume(query_len <= max_seq_len)
    q, k_cache, v_cache, block_tables, seq_lens = _random_case(
        batch_size,
        max_seq_len,
        block_size,
        num_kv_heads * head_factor,
        num_kv_heads,
        head_dim,
        seed=batch_size * 100 + max_seq_len,
        query_len=query_len,
    )
    query_lens = (
        torch.tensor([query_len if row % 2 == 0 else 1 for row in range(batch_size)]) if use_query_lens else None
    )
    expected = _reference_attention(
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        query_lens=query_lens,
    )
    actual = paged_attention_forward(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        query_lens=query_lens,
    )
    assert torch.allclose(actual, expected, atol=1e-6), f"max|delta|={(actual - expected).abs().max().item():.3e}"


def test_prefill_without_query_lens_is_causal_for_every_row() -> None:
    """The legacy direct-call form (no query_lens) applies the causal overlay."""
    torch.manual_seed(17)
    batch, heads, kv_heads, dim, block_size, seq_len, query_len = 2, 2, 1, 4, 4, 9, 7
    blocks = (seq_len + block_size - 1) // block_size
    k_cache = torch.randn(16, kv_heads, block_size, dim)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.arange(blocks).unsqueeze(0).expand(batch, blocks).clone()
    seq_lens = torch.tensor([seq_len, seq_len])
    q = torch.randn(batch, heads, query_len, dim)

    expected = _reference_attention(q, k_cache, v_cache, block_tables, seq_lens, kv_heads, block_size)
    actual = paged_attention_forward(q, k_cache, v_cache, block_tables, seq_lens, kv_heads, block_size=block_size)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_zero_length_row_in_a_nonempty_batch_returns_zeros() -> None:
    """A finished/empty row must not turn into NaN when another row has keys."""
    q, k_cache, v_cache, block_tables, _ = _random_case(
        batch_size=2,
        max_seq_len=12,
        block_size=4,
        num_heads=2,
        num_kv_heads=2,
        head_dim=4,
        seed=7,
    )
    seq_lens = torch.tensor([0, 10])
    reference = _reference_attention(q, k_cache, v_cache, block_tables, seq_lens, 2, 4)
    actual = paged_attention_forward(q, k_cache, v_cache, block_tables, seq_lens, 2, block_size=4)

    assert torch.equal(actual[0], torch.zeros_like(actual[0])), "an empty row must be exactly zero"
    assert torch.allclose(actual[1], reference[1], atol=1e-6)


def test_scrambled_physical_blocks_and_gqa() -> None:
    """Non-contiguous physical order and grouped-query heads must match the reference."""
    torch.manual_seed(11)
    batch_size, heads, kv_heads, head_dim, block_size, seq_len = 3, 4, 2, 8, 4, 14
    blocks = (seq_len + block_size - 1) // block_size
    k_cache = torch.randn(32, kv_heads, block_size, head_dim)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.full((batch_size, blocks + 1), -1, dtype=torch.long)
    for row in range(batch_size):
        block_tables[row, :blocks] = torch.randperm(32)[:blocks]
    seq_lens = torch.tensor([seq_len, 9, 1])
    q = torch.randn(batch_size, heads, 1, head_dim)

    reference = _reference_attention(q, k_cache, v_cache, block_tables, seq_lens, kv_heads, block_size)
    actual = paged_attention_forward(q, k_cache, v_cache, block_tables, seq_lens, kv_heads, block_size=block_size)

    assert torch.allclose(actual, reference, atol=1e-6)


def test_legacy_5d_cache_layout_uses_layer_zero() -> None:
    """Direct callers may pass the full [L, blocks, ...] buffer; layer 0 is used."""
    torch.manual_seed(5)
    batch_size, heads, kv_heads, head_dim, block_size, seq_len = 2, 2, 2, 4, 4, 9
    blocks = (seq_len + block_size - 1) // block_size
    k_cache_5d = torch.randn(2, 16, kv_heads, block_size, head_dim)
    v_cache_5d = torch.randn_like(k_cache_5d)
    block_tables = torch.arange(blocks).unsqueeze(0).expand(batch_size, blocks).clone()
    seq_lens = torch.tensor([seq_len, seq_len])
    q = torch.randn(batch_size, heads, 1, head_dim)

    expected = _reference_attention(q, k_cache_5d[0], v_cache_5d[0], block_tables, seq_lens, kv_heads, block_size)
    actual = paged_attention_forward(q, k_cache_5d, v_cache_5d, block_tables, seq_lens, kv_heads, block_size=block_size)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_all_zero_length_batch_returns_zeros() -> None:
    """The empty-batch/empty-row shortcut must return a zero tensor, not NaN."""
    torch.manual_seed(3)
    q = torch.randn(2, 2, 1, 4)
    k_cache = torch.randn(8, 2, 4, 4)
    v_cache = torch.randn_like(k_cache)
    out = paged_attention_forward(
        q,
        k_cache,
        v_cache,
        block_tables=torch.full((2, 2), -1, dtype=torch.long),
        seq_lens=torch.zeros(2, dtype=torch.long),
        num_kv_heads=2,
        block_size=4,
    )
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize(
    ("heads", "kv_heads"),
    [(2, 2), (4, 2), (8, 1)],
)
def test_gqa_factors_match_reference(heads: int, kv_heads: int) -> None:
    """Every supported GQA ratio must reproduce the repeated-head reference."""
    torch.manual_seed(heads * 10 + kv_heads)
    batch_size, head_dim, block_size, seq_len = 2, 6, 3, 11
    blocks = (seq_len + block_size - 1) // block_size
    k_cache = torch.randn(16, kv_heads, block_size, head_dim)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.arange(blocks).unsqueeze(0).expand(batch_size, blocks).clone()
    seq_lens = torch.tensor([seq_len, seq_len - 4])
    q = torch.randn(batch_size, heads, 1, head_dim)

    expected = _reference_attention(q, k_cache, v_cache, block_tables, seq_lens, kv_heads, block_size)
    actual = paged_attention_forward(q, k_cache, v_cache, block_tables, seq_lens, kv_heads, block_size=block_size)

    assert torch.allclose(actual, expected, atol=1e-6)
