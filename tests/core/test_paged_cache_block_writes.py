"""Regression for multi-block K/V writes in ``PagedKVCache.update``.

The write path used to copy one token per Python iteration. It now takes one
contiguous slice per touched block, so a prefill append can cross block
boundaries (including starting mid-block). These tests pin the written cells,
the untouched neighbours and the multi-layer offset contract.
"""

from __future__ import annotations

import torch

from llm.core.paged_attention.paged_kv_cache import PagedKVCache


def test_update_crosses_block_boundaries_without_touching_other_cells() -> None:
    cache = PagedKVCache(
        num_layers=1, num_kv_heads=1, head_dim=2, num_blocks=8, block_size=3, device="cpu", dtype=torch.float32
    )
    first = torch.zeros(1, 2, 1, 2)
    cache.update(0, first, first)  # positions 0-1 in block 0

    # Positions 2..7: starts in block 0, fills 1, fills 2, leaves 3 in block 2.
    k = torch.arange(12, dtype=torch.float32).reshape(1, 6, 1, 2).clone()
    v = k + 100
    cache.update(0, k, v)

    got_k, got_v = cache.get(0, 0, 8)
    assert torch.equal(got_k.transpose(0, 1), torch.cat([torch.zeros(2, 1, 2), k[0]], dim=0))
    assert torch.equal(got_v.transpose(0, 1), torch.cat([torch.zeros(2, 1, 2), v[0]], dim=0))

    table = cache.get_block_table(0)
    allocator = cache.block_manager.allocators[0]
    # Every block named by the table stays allocated; no cell outside the
    # written range was overwritten (the cache starts zeroed).
    assert all(allocator.is_allocated(block) for block in table)
    assert int((cache.k_cache[0, table[-1], :, 2:, :] != 0).sum()) == 0


def test_update_crosses_blocks_on_every_layer_with_matching_offsets() -> None:
    cache = PagedKVCache(
        num_layers=2, num_kv_heads=1, head_dim=2, num_blocks=8, block_size=2, device="cpu", dtype=torch.float32
    )
    start = torch.zeros(1, 1, 1, 2)
    cache.update(0, start, start, layer_idx=0)
    cache.update(0, start, start, layer_idx=1)

    k = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]).reshape(1, 3, 1, 2)  # [1, 3 tokens, 1, 2]
    v = k * 10
    cache.update(0, k, k, layer_idx=0)  # positions 1-3: block 0 tail, block 1
    cache.update(0, k, v, layer_idx=1)

    for layer_idx in (0, 1):
        got_k, got_v = cache.get(0, 1, 4, layer_idx=layer_idx)
        expected_v = k[0] if layer_idx == 0 else v[0]
        assert torch.equal(got_k.transpose(0, 1), k[0])
        assert torch.equal(got_v.transpose(0, 1), expected_v)
