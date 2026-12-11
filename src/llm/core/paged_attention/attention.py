"""Paged Attention forward implementation."""

import torch
from torch import Tensor


def paged_attention_forward(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    num_kv_heads: int,
    block_size: int = 16,
    query_lens: Tensor | None = None,
) -> Tensor:
    """Paged attention forward pass.

    Supports both prefill (``q`` with multiple query tokens) and decode
    (``q`` with a single query token per sequence). Each row of ``q``
    attends to its full cached context (the first ``seq_lens[b]`` tokens
    of sequence ``b``), regardless of how many query tokens that row
    carries. The original Python-fallback kernel gathered the whole k/v
    slice per sequence regardless of ``S_q``; the multi-token generalisation
    just lets the matmul produce ``S_q`` outputs instead of one.

    Args:
        q: Query tensor [batch, num_heads, query_len, head_dim].
        k_cache: KV cache tensor. Either the per-layer slice
            ``[num_blocks, num_kv_heads, block_size, head_dim]`` (the
            production path — caller slices ``PagedKVCache.k_cache[layer_idx]``
            before passing) or the full ``PagedKVCache`` shape
            ``[num_layers, num_blocks, num_kv_heads, block_size, head_dim]``
            (legacy / direct tests). When 5-D, the layer axis is collapsed
            by taking index 0; for a multi-layer model the caller must slice.
        v_cache: Same shape as ``k_cache``.
        block_tables: [batch, max_blocks] physical block IDs per sequence.
        seq_lens: Current sequence lengths [batch].
        num_kv_heads: Number of KV heads.
        block_size: Tokens per block.
        query_lens: Optional per-row number of REAL query tokens [batch].
            In continuous batching, ``q`` is left-padded to the batch-max
            query length so a decode row's single query lives at local index
            0, and the causal overlay (which is only meaningful for prefill
            rows with multiple query tokens) must not mask a decode row's
            full context. When ``None`` (direct tests /
            deprecated callers), the overlay applies to every row whenever
            ``query_len > 1``, mirroring the historical behaviour.

    Returns:
        Attention output tensor [batch, num_heads, query_len, head_dim].
    """
    batch_size, num_heads, _query_len, head_dim = q.shape
    gathered = _paged_attention_gather(
        q, k_cache, v_cache, block_tables, seq_lens, num_kv_heads, block_size, query_lens
    )
    if gathered is not None:
        return gathered
    if k_cache.ndim == 5:
        # Legacy / direct-test path: full ``PagedKVCache`` buffer.
        # The caller should have sliced already for a multi-layer model;
        # we fall back to layer 0 to match the historical behaviour.
        k_cache = k_cache[0]
        v_cache = v_cache[0]
    num_blocks = k_cache.shape[0]

    max_seq_len = seq_lens.max().item()

    k_gathered = []
    v_gathered = []

    for b in range(batch_size):
        seq_len = seq_lens[b].item()
        num_blocks_needed = (seq_len + block_size - 1) // block_size

        seq_block_ids = block_tables[b, :num_blocks_needed].tolist()

        k_seq = []
        v_seq = []
        for i, block_id in enumerate(seq_block_ids):
            if block_id < 0 or block_id >= num_blocks:
                continue
            start = 0
            end = seq_len - (num_blocks_needed - 1) * block_size if i == num_blocks_needed - 1 else block_size

            k_seq.append(k_cache[block_id, :, start:end, :])
            v_seq.append(v_cache[block_id, :, start:end, :])

        if k_seq:
            k_full = torch.cat(k_seq, dim=1)
            v_full = torch.cat(v_seq, dim=1)
        else:
            # No valid blocks for this sequence (e.g. seq_len == 0 or all
            # block IDs out of range): skip to the padding step below by
            # starting from an empty tensor that pad_len will extend.
            k_full = k_cache.new_zeros(num_kv_heads, 0, head_dim)
            v_full = v_cache.new_zeros(num_kv_heads, 0, head_dim)

        if k_full.shape[1] < max_seq_len:
            pad_len = int(max_seq_len - k_full.shape[1])
            k_full = torch.cat([k_full, k_full.new_zeros(num_kv_heads, pad_len, head_dim)], dim=1)
            v_full = torch.cat([v_full, v_full.new_zeros(num_kv_heads, pad_len, head_dim)], dim=1)

        k_gathered.append(k_full)
        v_gathered.append(v_full)

    k_full = torch.stack(k_gathered, dim=0).to(q.device)
    v_full = torch.stack(v_gathered, dim=0).to(q.device)

    if num_kv_heads != num_heads:
        repeat_factor = num_heads // num_kv_heads
        k_full = k_full.repeat_interleave(repeat_factor, dim=1)
        v_full = v_full.repeat_interleave(repeat_factor, dim=1)

    scale = head_dim**-0.5
    attn_weights = torch.matmul(q, k_full.transpose(-2, -1)) * scale

    # ``k_full`` is padded with zeros to the batch-max context length, so
    # columns beyond each row's real ``seq_lens[b]`` must be masked or they
    # would participate in the softmax and distort the attention weights.
    col_idx = torch.arange(max_seq_len, device=q.device).reshape(1, 1, 1, -1)
    attn_mask = col_idx >= seq_lens.reshape(-1, 1, 1, 1)  # [B, 1, 1, max_seq_len]
    if _query_len > 1:
        # Causality between query positions (query row ``s`` attends to keys
        # ``0..s``) is only meaningful for prefill rows that carry multiple
        # real query tokens. In continuous batching ``q`` is left-padded to
        # the batch-max query length, so a decode row's single real query sits
        # at local index 0 with padding after it; applying the overlay to that
        # row masks every key > 0, collapsing decode attention onto key 0 and
        # producing garbage output. Gate the overlay per-row on
        # having more than one real query token.
        if query_lens is not None:
            prefill_rows = query_lens.reshape(-1, 1, 1, 1) > 1  # [B, 1, 1, 1]
            row_idx = torch.arange(_query_len, device=q.device).reshape(1, 1, -1, 1)
            causal = col_idx > row_idx  # [1, 1, query_len, max_seq_len]
            attn_mask = attn_mask | (causal & prefill_rows)
        else:
            # Legacy / direct-test callers that don't pass query_lens: apply
            # the overlay to every row (historical behaviour).
            row_idx = torch.arange(_query_len, device=q.device).reshape(1, 1, -1, 1)
            attn_mask = attn_mask | (col_idx > row_idx)
    attn_weights = attn_weights.masked_fill(attn_mask, float("-inf"))

    attn_weights = torch.softmax(attn_weights, dim=-1)

    output = torch.matmul(attn_weights, v_full)

    return output


def _paged_attention_gather(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    num_kv_heads: int,
    block_size: int,
    query_lens: Tensor | None,
) -> Tensor | None:
    """Vectorized gather + attention for any query length.

    The general kernel gathers K/V with a Python loop over batch rows and over
    each row's blocks, calling ``seq_lens[b].item()`` per row. It then
    concatenates the per-block slices and pads every row to the batch maximum.
    For continuous batching (one token per sequence per decode step, or a
    prompt prefill) that is B+1 device synchronizations plus one ``torch.cat``
    per block per row, before the actual attention math.

    This path builds the same gathered tensors with one advanced-indexing
    gather: logical position ``p`` maps to block ``p // block_size`` and slot
    ``p % block_size`` in the row's table. Only one host read remains
    (``seq_lens.tolist()``). The causal overlay for multi-token queries is a
    broadcast mask; rows beyond their real length are masked. Returns ``None``
    for malformed/out-of-range tables or missing columns; the caller then uses
    the general kernel unchanged, preserving its historical behaviour.
    """
    if k_cache.ndim == 5:
        k_cache = k_cache[0]
        v_cache = v_cache[0]
    num_blocks = k_cache.shape[0]
    query_len = q.shape[2]
    if num_blocks == 0 or seq_lens.numel() != q.shape[0] or block_tables.shape[0] != q.shape[0]:
        return None
    seq_lengths = [int(length) for length in seq_lens.tolist()]
    if not seq_lengths or min(seq_lengths) < 0:
        return None
    max_seq_len = max(seq_lengths)
    if max_seq_len == 0:
        # Every row is empty; the general kernel's zero-filled K/V yields an
        # exact zero output (its softmax of equal scores over zero values).
        return torch.zeros_like(q)
    needed_blocks = (max_seq_len + block_size - 1) // block_size
    if block_tables.shape[1] < needed_blocks:
        return None

    cache_device = k_cache.device
    table = block_tables.to(cache_device)
    positions = torch.arange(max_seq_len, device=cache_device)
    logical_blocks = torch.div(positions, block_size, rounding_mode="floor")
    offsets = positions.remainder(block_size)
    block_ids = table[:, logical_blocks]  # [B, max_seq_len]
    # Validate only the block ids each row actually reads: engine tables are
    # padded to the batch-max block count with -1, so checking every padded
    # column would reject every batch whose rows have different lengths. The
    # general kernel silently skips out-of-range ids and shifts later blocks;
    # do not try to reproduce that malformed-table behaviour here.
    position_valid = positions.reshape(1, -1) < seq_lens.to(cache_device).reshape(-1, 1)
    used_ids = block_ids[position_valid]
    if used_ids.numel() and not bool(((used_ids >= 0) & (used_ids < num_blocks)).all().item()):
        return None

    k = k_cache[block_ids, :, offsets, :].to(q.device)  # [B, S, N_kv, D]
    v = v_cache[block_ids, :, offsets, :].to(q.device)
    k = k.permute(0, 2, 1, 3).contiguous()  # [B, N_kv, S, D]
    v = v.permute(0, 2, 1, 3).contiguous()
    if num_kv_heads != q.shape[1]:
        repeat_factor = q.shape[1] // num_kv_heads
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    scores = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)  # [B, H, Q, S]
    key_positions = positions.reshape(1, 1, 1, -1).to(q.device)
    attention_mask = key_positions >= seq_lens.to(q.device).reshape(-1, 1, 1, 1)
    if query_len > 1:
        row_positions = torch.arange(query_len, device=q.device).reshape(1, 1, -1, 1)
        causal = key_positions > row_positions
        if query_lens is not None:
            causal = causal & (query_lens.to(q.device).reshape(-1, 1, 1, 1) > 1)
        attention_mask = attention_mask | causal
    scores = scores.masked_fill(attention_mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    # A row with seq_len == 0 is the only all-masked row left: nan_to_num
    # turns its NaN softmax into zero weights, matching the general kernel's
    # zero output without conditionals or a second host read.
    weights = torch.nan_to_num(weights, nan=0.0)
    return torch.matmul(weights, v)
