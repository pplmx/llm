"""Invariant tests for the dense and paged KV caches.

Evidence for KV-1..KV-7 and PKV-1..PKV-7 in ``docs/verification/invariants.md``.

The dense-cache tests are induction-argument evidence (the reference is
``torch.cat`` over the inputs the cache has seen); the paged tests are a seeded
bounded search that, after every operation, re-derives the whole live state and
compares the cache's ``get`` output against a Python-side reference store. The
exhaustive state-space *proofs* for the block allocator live in
``test_exhaustive_block_allocator.py``; this file covers the cache layer on top.

Run with::

    uv run --frozen pytest tests/verification/test_kv_cache_invariants.py -q
"""

from __future__ import annotations

import random
from collections import Counter

import pytest
import torch

from llm.core.kv_cache import FunctionalKVCache, KVCache
from llm.core.paged_attention.paged_kv_cache import PagedKVCache, PrefixCache

pytestmark = pytest.mark.quick


# ---------------------------------------------------------------------------
# Dense KVCache
# ---------------------------------------------------------------------------


def test_dense_cache_view_equals_torch_cat_after_every_update():
    """KV-1 (induction): after n updates the view contains exactly the inputs.

    Base: ``seq_len == 0`` and no tokens cached. Step: ``update`` writes
    ``k_new`` into ``[seq_len, seq_len + S)`` and advances ``seq_len`` by S, so
    the new view is the old view's tokens followed by ``k_new`` — exactly the
    ``torch.cat`` reference. The test replays that induction at every step.
    """
    torch.manual_seed(0)
    batch, heads, head_dim, max_seq = 3, 2, 4, 12
    cache = KVCache(batch, max_seq, heads, head_dim, device="cpu", dtype=torch.float32)
    reference_k: torch.Tensor | None = None
    reference_v: torch.Tensor | None = None
    total = 0
    for step_len in (1, 1, 2, 3):
        k_new = torch.randn(batch, heads, step_len, head_dim)
        v_new = torch.randn(batch, heads, step_len, head_dim)
        k_view, v_view = cache.update(k_new, v_new)
        total += step_len
        reference_k = k_new if reference_k is None else torch.cat([reference_k, k_new], dim=2)
        reference_v = v_new if reference_v is None else torch.cat([reference_v, v_new], dim=2)
        assert cache.seq_len == total
        assert k_view.shape == (batch, heads, total, head_dim)
        assert v_view.shape == (batch, heads, total, head_dim)
        assert torch.equal(k_view, reference_k)
        assert torch.equal(v_view, reference_v)
        # The view is the buffer's valid prefix, not a copy.
        assert k_view.data_ptr() == cache.k_cache.data_ptr()


def test_dense_cache_overflow_is_atomic():
    """KV-2: a rejected update changes neither ``seq_len`` nor the buffer."""
    cache = KVCache(2, 4, 2, 3, device="cpu", dtype=torch.float32)
    cache.update(torch.ones(2, 2, 3, 3), torch.ones(2, 2, 3, 3))
    before = cache.k_cache.clone()
    with pytest.raises(ValueError, match="Cache overflow"):
        cache.update(torch.full((2, 2, 2, 3), 9.0), torch.full((2, 2, 2, 3), 9.0))
    assert cache.seq_len == 3
    assert torch.equal(cache.k_cache, before), "the rejected update partially wrote the buffer"
    assert cache.get_usable_length(1) == 4
    assert cache.get_usable_length(10) == 13, "the helper reports the true length, it does not clamp"


def test_dense_cache_reset_returns_to_the_empty_state():
    """KV-3: reset makes the next update start at position 0 with only new tokens."""
    cache = KVCache(2, 6, 2, 3, device="cpu", dtype=torch.float32)
    cache.update(torch.ones(2, 2, 4, 3), torch.ones(2, 2, 4, 3))
    cache.reset()
    assert cache.seq_len == 0
    fresh = torch.full((2, 2, 1, 3), 7.0)
    k_view, _ = cache.update(fresh, fresh)
    assert cache.seq_len == 1
    assert k_view.shape == (2, 2, 1, 3)
    assert torch.equal(k_view, fresh), "reset must not let stale tokens leak into the returned view"


def test_dense_cache_update_at_indices_scalar_path_contract():
    """KV-4: the scalar path writes one contiguous range, leaves other slots alone,
    and does NOT touch ``seq_len`` (documented explicit-batch contract)."""
    cache = KVCache(3, 6, 2, 3, device="cpu", dtype=torch.float32)
    k_pre = torch.full((2, 2, 2, 3), 1.0)
    v_pre = torch.full((2, 2, 2, 3), 2.0)
    batch_indices = torch.tensor([0, 2])
    k_out, _ = cache.update_at_indices(batch_indices, k_pre, v_pre, 1)
    assert cache.seq_len == 0, "update_at_indices must not advance the shared seq_len counter"
    assert k_out.shape == (2, 2, cache.max_seq_len, 3), "the documented return is the full per-slot buffer"
    assert torch.equal(cache.k_cache[0, :, 1:3], k_pre[0])
    assert torch.equal(cache.k_cache[2, :, 1:3], k_pre[1])
    assert torch.equal(cache.k_cache[1], torch.zeros_like(cache.k_cache[1])), "an unselected slot was written"
    assert torch.equal(cache.k_cache[0, :, :1], torch.zeros(2, 1, 3)), "positions before start were written"
    with pytest.raises(ValueError, match="overflow"):
        cache.update_at_indices(torch.tensor([0]), torch.zeros(1, 2, 2, 3), torch.zeros(1, 2, 2, 3), 6)


def test_dense_cache_update_at_indices_mixed_batch_writes_only_real_runs():
    """KV-5: in the mixed path only each row's leading consecutive position run
    is written; left-padding zeros never clobber genuine position-0 K/V."""
    cache = KVCache(2, 8, 1, 2, device="cpu", dtype=torch.float32)
    # Seed slot 1's position 0 with a sentinel (the decode row must not clobber it).
    cache.update_at_indices(torch.tensor([1]), torch.full((1, 1, 1, 2), 5.0), torch.full((1, 1, 1, 2), 5.0), 0)
    batch_indices = torch.tensor([0, 1])
    positions = torch.tensor([[0, 1, 2, 0], [3, 0, 0, 0]])
    k_new = torch.tensor(
        [
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [99.0, 99.0]],
            [[4.0, 4.0], [98.0, 98.0], [97.0, 97.0], [96.0, 96.0]],
        ]
    ).unsqueeze(1)  # [B=2, N_kv=1, S=4, D=2]
    assert k_new.shape == (2, 1, 4, 2)
    cache.update_at_indices(batch_indices, k_new, k_new, positions)
    # Row 0's real run is columns 0..2; column 3 is a pad.
    assert torch.equal(cache.k_cache[0, 0, :3], k_new[0, 0, :3])
    assert torch.equal(cache.k_cache[0, 0, 3], torch.zeros(2)), "a padded column was written"
    # Row 1's real run is column 0 only, written at its own position 3.
    assert torch.equal(cache.k_cache[1, 0, 3], k_new[1, 0, 0])
    assert torch.equal(cache.k_cache[1, 0, 0], torch.full((2,), 5.0)), "the decode row clobbered cached position 0"
    assert torch.equal(cache.k_cache[1, 0, 4:], torch.zeros(4, 2)), "padded columns were written"


def test_dense_cache_update_at_indices_overflows_per_row_not_by_batch_max():
    """KV-5: a decode row near the cap batched with a longer prefill row is legal."""
    cache = KVCache(2, 5, 1, 2, device="cpu", dtype=torch.float32)
    batch_indices = torch.tensor([0, 1])
    # Row 0 prefill 0..2, row 1 decode at position 4 (fits exactly at the cap).
    positions = torch.tensor([[0, 1, 2, 0], [4, 0, 0, 0]])
    k_new = torch.ones(2, 1, 4, 2)
    cache.update_at_indices(batch_indices, k_new, k_new, positions)
    assert torch.equal(cache.k_cache[1, 0, 4], torch.ones(2))
    # Row 1 decode at position 5 would overflow, and the mixed path reports the slot.
    with pytest.raises(ValueError, match=r"slots \[1\]"):
        cache.update_at_indices(batch_indices, k_new, k_new, torch.tensor([[0, 1, 2, 0], [5, 0, 0, 0]]))


def test_functional_cache_matches_the_in_place_cache_and_is_capacity_free():
    """KV-6: FunctionalKVCache returns exactly the tokens seen, not the capacity."""
    functional = FunctionalKVCache(2, 8, 2, 3, device="cpu", dtype=torch.float32)
    in_place = KVCache(2, 8, 2, 3, device="cpu", dtype=torch.float32)
    k_all = v_all = None
    for step_len in (2, 1, 3):
        k_new = torch.randn(2, 2, step_len, 3)
        v_new = torch.randn(2, 2, step_len, 3)
        k_all, v_all = functional.update(k_new, v_new)
        k_ref, v_ref = in_place.update(k_new, v_new)
        assert torch.equal(k_all, k_ref)
        assert torch.equal(v_all, v_ref)
        assert k_all.shape[2] == functional.seq_len
        assert torch.equal(k_all, torch.cat([k_all[:, :, :-step_len], k_new], dim=2))
    with pytest.raises(ValueError, match="Cache overflow"):
        functional.update(torch.zeros(2, 2, 4, 3), torch.zeros(2, 2, 4, 3))
    assert functional.seq_len == 6, "a rejected functional update mutated the history"
    functional.reset()
    assert functional.seq_len == 0
    k_new = torch.ones(2, 2, 1, 3)
    k_all, _ = functional.update(k_new, k_new)
    assert torch.equal(k_all, k_new)


# ---------------------------------------------------------------------------
# PagedKVCache: seeded bounded search with a Python-side reference store
# ---------------------------------------------------------------------------


def _rows(vecs: list[torch.Tensor]) -> torch.Tensor:
    """Stack per-token [H, D] rows into the update contract's [1, S, H, D]."""
    return torch.stack(vecs).unsqueeze(0)


def _paged_get(cache: PagedKVCache, seq_id: int, length: int, layer_idx: int) -> torch.Tensor:
    return cache.get(seq_id, 0, length, layer_idx=layer_idx)[0].transpose(0, 1)


def _paged_write(
    cache: PagedKVCache,
    reference: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]],
    live: list[int],
    seq_id: int,
    vectors: list[torch.Tensor],
) -> bool:
    """Write ``vectors`` to a sequence on every layer; record them in the reference store.

    Returns False when the block pool refuses the write (sequence not added). Layer
    0 advances the block table; later layers write the SAME positions with distinct
    content (``-v``) to prove the layer slice is not broadcast.
    """
    layer0 = _rows(vectors)
    layer1 = _rows([-vector for vector in vectors])
    try:
        cache.update(seq_id, layer0, layer0 * 10, layer_idx=0)
    except RuntimeError:
        return False
    for layer_idx in range(1, cache.num_layers):
        cache.update(seq_id, layer1, layer1 * 10, layer_idx=layer_idx)
    reference.setdefault(seq_id, ([], []))
    reference[seq_id][0].extend(vectors)
    reference[seq_id][1].extend([-vector for vector in vectors])
    if seq_id not in live:
        live.append(seq_id)
    return True


def _check_paged_invariants(cache: PagedKVCache) -> None:
    """PKV-1/PKV-3: capacity accounting and block/refcount/pin partition."""
    block_manager = cache.block_manager
    occurrence: Counter[int] = Counter()
    for seq_id, info in block_manager.sequences.items():
        assert len(info.block_table) == len(set(info.block_table)), f"seq {seq_id} table has duplicates"
        assert len(info.block_table) >= -(-info.num_tokens // cache.block_size), f"seq {seq_id} is short blocks"
        assert info.num_tokens <= len(info.block_table) * cache.block_size
        occurrence.update(info.block_table)
    layer_states = set()
    for allocator in block_manager.allocators:
        free = set(allocator.free_blocks)
        assert len(free) == len(allocator.free_blocks), "free list holds duplicates"
        assert free.isdisjoint(allocator.ref_counts)
        assert free.isdisjoint(allocator.pin_counts)
        assert free | set(allocator.ref_counts) | set(allocator.pin_counts) == set(range(cache.num_blocks))
        assert all(count >= 1 for count in allocator.ref_counts.values())
        assert all(count >= 1 for count in allocator.pin_counts.values())
        assert set(allocator.ref_counts) == set(occurrence), "refcount keys != blocks named by live tables"
        for block, count in occurrence.items():
            assert allocator.ref_counts[block] == count, f"ref_count[{block}] != number of table entries"
        layer_states.add(
            (
                tuple(allocator.free_blocks),
                tuple(sorted(allocator.ref_counts.items())),
                tuple(sorted(allocator.pin_counts.items())),
            )
        )
    assert len(layer_states) == 1, "per-layer block allocators diverged"
    # Pins are exactly the prefix entries' snapshots: one pin per named block.
    pinned = Counter()
    for block_ids in cache._pinned_prefix_blocks.values():
        pinned.update(block_ids)
    assert dict(pinned) == dict(block_manager.allocators[0].pin_counts), "prefix pins diverge from the entries"


def test_paged_cache_read_after_write_matches_a_reference_store():
    """PKV-1/PKV-2/PKV-4/PKV-6/PKV-7: seeded bounded search over the public API.

    Operations: new prefills (1-3 tokens), decodes, frees and prefix replays
    (stage a cached prefix, write the last prompt token, then decode). After
    every operation all live sequences are read back through ``get()`` for both
    layers and compared against a Python list of the exact K/V rows written;
    block/refcount/pin accounting is re-derived and checked. At teardown, every
    sequence is freed and the pool must be whole again.
    """
    torch.manual_seed(0)
    rng = random.Random(1234)  # noqa: S311 - seeded bounded search, not cryptography
    num_layers, num_heads, head_dim = 2, 2, 3
    for trial in range(40):
        cache = PagedKVCache(
            num_layers=num_layers,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            num_blocks=6,
            block_size=2,
            device="cpu",
            dtype=torch.float32,
            enable_prefix_cache=True,
            max_prefixes=3,
        )
        reference: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        live: list[int] = []

        for _ in range(12):
            operation = rng.choice(("new", "new", "decode", "free", "replay"))
            if operation == "new":
                seq_id = rng.randint(1, 8)
                if seq_id in reference:
                    continue
                vectors = [torch.randn(num_heads, head_dim) for _ in range(rng.randint(1, 3))]
                _paged_write(cache, reference, live, seq_id, vectors)
            elif operation == "decode" and live:
                seq_id = rng.choice(live)
                _paged_write(cache, reference, live, seq_id, [torch.randn(num_heads, head_dim)])
            elif operation == "free" and live:
                seq_id = rng.choice(live)
                cache.free(seq_id)
                reference.pop(seq_id, None)
                live.remove(seq_id)
            elif operation == "replay" and live:
                owner = rng.choice(live)
                length = len(reference[owner][0])
                if length < 2:
                    continue
                tokens = [rng.randint(0, 50) for _ in range(length)]
                cache.add_prefix(owner, tokens, cache.get_block_table(owner))
                blocks = cache.try_get_prefix_blocks(tokens)
                if blocks is None:
                    continue
                replay_id = rng.randint(20, 40)
                if replay_id in reference:
                    continue
                cache.stage_prefix(replay_id, blocks, length - 1)
                reference[replay_id] = (
                    list(reference[owner][0][: length - 1]),
                    list(reference[owner][1][: length - 1]),
                )
                live.append(replay_id)
                _paged_write(cache, reference, live, replay_id, [torch.randn(num_heads, head_dim)])

            _check_paged_invariants(cache)
            for seq_id in live:
                for layer_idx in range(num_layers):
                    expected = torch.stack(reference[seq_id][layer_idx]).reshape(len(reference[seq_id][layer_idx]), -1)
                    got = _paged_get(cache, seq_id, len(reference[seq_id][layer_idx]), layer_idx).reshape(
                        len(reference[seq_id][layer_idx]), -1
                    )
                    assert torch.allclose(got, expected, atol=1e-5), (
                        f"trial {trial}: seq {seq_id} layer {layer_idx} read-back mismatch "
                        f"(reference has {len(reference[seq_id][layer_idx])} tokens)"
                    )

        for seq_id in live:
            cache.free(seq_id)
        for allocator in cache.block_manager.allocators:
            assert allocator.num_free_blocks == cache.num_blocks, f"trial {trial}: block leak at teardown"
            assert not allocator.ref_counts
            assert not allocator.pin_counts


def test_prefix_cache_lru_bound_and_pin_accounting():
    """PKV-6: LRU bound, no-eviction re-registration, and unpin on eviction.

    ``PrefixCache.add`` returns the evicted hash; ``PagedKVCache.add_prefix``
    pins the entry's blocks and must unpin the evicted entry (otherwise the
    physical blocks leak for the cache's lifetime).
    """
    prefix = PrefixCache(max_prefixes=2)
    assert prefix.add("a", [0]) is None
    assert prefix.add("b", [1]) is None
    assert prefix.add("a", [0]) is None, "re-adding an existing hash must not evict another entry"
    assert prefix.add("c", [2]) == "b", "adding a third entry evicts the least-recently-used one"
    assert prefix.get("b") is None
    assert prefix.get("a") == [0]
    assert prefix.add("d", [3]) == "c", "get(a) must refresh a's recency; c is now the oldest"
    assert len(prefix.cache) == 2

    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=6,
        block_size=2,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
        max_prefixes=1,
    )
    rows = _rows([torch.ones(1, 2)])
    cache.update(0, rows, rows)  # block 0
    cache.update(1, rows, rows)  # block 1
    table_a = list(cache.get_block_table(0))
    table_b = list(cache.get_block_table(1))
    cache.add_prefix(0, [1], cache.get_block_table(0))
    assert cache.block_manager.allocators[0].pin_counts == {table_a[0]: 1}
    cache.add_prefix(1, [2], cache.get_block_table(1))  # evicts A's entry (max_prefixes=1)
    pins = cache.block_manager.allocators[0].pin_counts
    assert pins == {table_b[0]: 1}, "the evicted entry's pin was not released"
    cache.free(1)  # B owns the live entry: free must unpin it before freeing blocks
    assert not cache.block_manager.allocators[0].pin_counts
    cache.free(0)
    assert cache.block_manager.allocators[0].num_free_blocks == cache.num_blocks


def test_paged_cache_token_accounting_advances_once_per_step():
    """PKV-1: ``num_tokens`` advances on the layer-0 write only, by exactly S."""
    cache = PagedKVCache(
        num_layers=2, num_kv_heads=1, head_dim=2, num_blocks=4, block_size=2, device="cpu", dtype=torch.float32
    )
    vectors = [torch.ones(1, 2)]
    cache.update(0, _rows(vectors), _rows(vectors), layer_idx=0)
    assert cache.block_manager.get_num_tokens(0) == 1
    cache.update(0, _rows(vectors), _rows(vectors), layer_idx=1)
    assert cache.block_manager.get_num_tokens(0) == 1, "a non-zero layer advanced the token count again"
    with pytest.raises(RuntimeError, match="layer 0 must update"):
        cache.update(1, _rows(vectors), _rows(vectors), layer_idx=1)


def test_paged_cache_get_bounds_and_free_semantics():
    """PKV-2/PKV-7: get() rejects empty/out-of-range ranges; free() is idempotent."""
    cache = PagedKVCache(
        num_layers=1, num_kv_heads=1, head_dim=2, num_blocks=4, block_size=2, device="cpu", dtype=torch.float32
    )
    vectors = [torch.randn(1, 2) for _ in range(3)]
    cache.update(0, _rows(vectors), _rows(vectors))
    assert cache.get(0, 0, 3)[0].transpose(0, 1).shape == (3, 1, 2)
    for start, end in ((-1, 2), (0, 4), (1, 1), (2, 1)):
        with pytest.raises(ValueError, match=r"out of bounds|must be less"):
            cache.get(0, start, end)
    cache.free(0)
    cache.free(0)  # unknown / already-freed is a no-op
    with pytest.raises(ValueError, match="does not exist"):
        cache.get(0, 0, 1)
    assert cache.block_manager.allocators[0].num_free_blocks == 4
