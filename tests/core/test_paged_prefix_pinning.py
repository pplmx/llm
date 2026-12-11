"""Regression tests for prefix-cache block pinning.

A prefix entry stores the physical block ids of the prompt it cached. Those
blocks belong to the prefilling sequence, which may later copy-on-write its
last partial block (decode writes into it when a replayer shares it) and drop
its reference; a replayer may then free its own reference too. Storing only
ids left the entry pointing at a block that was back on the free list:

- the next replay forked the freed id and raised
  ``ValueError: Block N is not allocated``;
- earlier blocks in the same call had already been forked, so their
  refcounts leaked and the entry could never be removed by a sequence whose
  free() ran before the exception.

The fix pins the entry's blocks with a pin count separate from the sequence
reference count. Pins keep the blocks allocated AND keep the cached K/V
immutable (a COW step copies before writing shared data), but they are not
counted as "shared" so the owner's normal decode does not copy its own
boundary block just because a prefix entry exists.
"""

from __future__ import annotations

import pytest
import torch

from llm.core.paged_attention.paged_kv_cache import PagedKVCache


def _cache(num_blocks: int = 8, block_size: int = 2, max_prefixes: int = 10) -> PagedKVCache:
    return PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=num_blocks,
        block_size=block_size,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
        max_prefixes=max_prefixes,
    )


def test_prefix_blocks_survive_owner_cow_and_replayer_free() -> None:
    """The minimal repro from the counterexample: three replays, no ValueError.

    A prefills 3 tokens (blocks [0, 1]); B stages a 2-token prefix; A writes
    its fourth token, which COWs block 1 (A's table becomes [0, 2]); B writes
    its third token and frees. B's write/free must not return block 1 to the
    free list while A's prefix entry still names it.
    """
    cache = _cache()
    initial_free = cache.block_manager.num_free_blocks
    tokens = [1, 2, 3]
    k = torch.zeros(1, 3, 1, 2)

    cache.update(0, k, k)
    owner_blocks = list(cache.get_block_table(0))
    cache.add_prefix(0, tokens, owner_blocks)
    assert cache.block_manager.num_free_blocks == initial_free - 2

    cache.stage_prefix(1, owner_blocks, 2)
    cache.update(0, k[:, :1], k[:, :1])  # A writes past the 3-token prompt: COW block 1
    assert cache.get_block_table(0) == [owner_blocks[0], 2]
    assert cache.get_block_table(1) == owner_blocks

    cache.update(1, k[:, :1], k[:, :1])  # B writes the final prompt token
    cache.free(1)

    assert cache.try_get_prefix_blocks(tokens) == owner_blocks
    assert cache.block_manager.allocators[0].is_allocated(owner_blocks[1]), (
        "a replayer's free returned a block the prefix entry still names to the free list"
    )

    staged = cache.stage_prefix(2, owner_blocks, 2)  # used to raise ValueError here
    assert staged == owner_blocks

    cache.free(2)
    cache.free(0)
    assert cache.block_manager.num_free_blocks == initial_free
    assert cache._pinned_prefix_blocks == {}
    assert cache.prefix_cache is not None
    assert not cache.prefix_cache.cache


def test_stage_prefix_with_dangling_block_is_atomic() -> None:
    """A bad id must fail before any fork, not leave half-pinned layers.

    ``allocate_sequence_shared_prefix`` used to fork block by block and raise
    on the first missing id. The blocks forked before the failure stayed
    referenced forever (and on multi-layer caches only some layers were
    touched), so a cache bug became a permanent leak.
    """
    cache = _cache()
    tokens = [1, 2]
    k = torch.zeros(1, 2, 1, 2)
    cache.update(1, k, k)
    table = list(cache.get_block_table(1))
    cache.add_prefix(1, tokens, table)
    allocator = cache.block_manager.allocators[0]
    free_before = cache.block_manager.num_free_blocks
    ref_before = allocator.get_ref_count(table[0])
    pins_before = dict(allocator.pin_counts)

    with pytest.raises(ValueError, match="not allocated"):
        cache.stage_prefix(2, [table[0], 7], 2)

    assert allocator.get_ref_count(table[0]) == ref_before
    assert cache.block_manager.num_free_blocks == free_before
    assert allocator.pin_counts == pins_before
    assert 2 not in cache.block_manager.sequences


def test_lru_eviction_releases_the_evicted_entries_pins() -> None:
    """An evicted entry's blocks must be unpinned, or they leak for the cache lifetime."""
    cache = _cache(max_prefixes=1)
    initial_free = cache.block_manager.num_free_blocks
    k = torch.zeros(1, 2, 1, 2)

    cache.update(1, k, k)
    blocks_a = list(cache.get_block_table(1))
    cache.add_prefix(1, [1, 2], blocks_a)
    first_hash = cache._seq_to_hash[1]
    assert first_hash in cache._pinned_prefix_blocks

    cache.update(2, k, k)
    blocks_b = list(cache.get_block_table(2))
    cache.add_prefix(2, [3, 4], blocks_b)
    second_hash = cache._seq_to_hash[2]

    assert cache.try_get_prefix_blocks([1, 2]) is None
    assert first_hash not in cache._pinned_prefix_blocks, "LRU eviction leaked the old entry's pins"
    assert set(cache._pinned_prefix_blocks) == {second_hash}

    cache.free(1)
    cache.free(2)
    assert cache.block_manager.num_free_blocks == initial_free
    assert cache._pinned_prefix_blocks == {}


def test_owner_write_past_prefix_does_not_force_cow() -> None:
    """Pinning must not make the owner's own decode copy its boundary block.

    The pin protects the cached K/V, but it is not a sequence reference: the
    owner writing beyond the prompt must write in place. Counting the pin as
    shared would allocate a private block on every decode step of every
    cached prompt (the COW spiral).
    """
    cache = _cache()
    initial_free = cache.block_manager.num_free_blocks
    tokens = [1, 2, 3]
    k = torch.zeros(1, 3, 1, 2)
    cache.update(0, k, k)
    table = list(cache.get_block_table(0))
    cache.add_prefix(0, tokens, table)

    cache.update(0, torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 2))

    assert cache.get_block_table(0) == table, "pin was counted as a shared reference and forced a COW"
    assert cache.block_manager.num_free_blocks == initial_free - 2

    cache.free(0)
    assert cache.block_manager.num_free_blocks == initial_free


def test_same_hash_new_blocks_moves_the_pin() -> None:
    """Re-registering a prompt from a different owner must not pin both tables."""
    cache = _cache()
    initial_free = cache.block_manager.num_free_blocks
    tokens = [1, 2, 3]
    k = torch.zeros(1, 3, 1, 2)

    cache.update(1, k, k)
    blocks_a = list(cache.get_block_table(1))
    cache.add_prefix(1, tokens, blocks_a)
    prefix_hash = cache._seq_to_hash[1]

    cache.update(2, k, k)
    blocks_b = list(cache.get_block_table(2))
    cache.add_prefix(2, tokens, blocks_b)

    assert cache._pinned_prefix_blocks[prefix_hash] == blocks_b, "pin stayed on the superseded block table"

    cache.free(1)
    assert cache._pinned_prefix_blocks[prefix_hash] == blocks_b
    cache.free(2)
    assert cache.block_manager.num_free_blocks == initial_free
    assert cache._pinned_prefix_blocks == {}
