"""Regression tests for the two counterexamples recorded in the report.

DEF-1 (stale paged prefix-cache block): a prefix-cache entry stored physical
block ids but pinned nothing. When the owner copy-on-wrote its partially filled
boundary block, the replayer that still held the old block released it on
finish; the cache entry then named a free block. A third request with the same
prompt forked that freed id and raised ``ValueError: Block N is not allocated``
after already forking the earlier blocks (refcount leak), and in the engine path
every subsequent ``step()`` re-raised in ``_lock_step_pre``, livelocking the
whole server.

DEF-2 (non-atomic shared-prefix staging): ``allocate_sequence_shared_prefix``
forked block-by-block and layer-by-layer, so a dangling id half way through the
list left the already-forked blocks with inflated refcounts.

Both are fixed in the working tree (pins on prefix entries + validate-before-fork
in the block manager). These tests assert the desired behaviour directly, at the
same strength as the original counterexample probes:

* unit level: a third replay succeeds, preserves the cached K/V, and every block
  returns to the allocator once all sequences are freed;
* engine level: the repeated-prompt scenario no longer raises, the original
  sequence keeps decoding, and the block pool is fully reclaimed at teardown;
* DEF-2: a bad prefix raises before any fork and leaves the allocator unchanged.

Run with::

    uv run --frozen pytest tests/verification/test_counterexamples.py -q
"""

from __future__ import annotations

import pytest
import torch

from llm.core.paged_attention.paged_kv_cache import PagedKVCache
from llm.models.decoder import DecoderModel
from llm.serving.batch_engine import ContinuousBatchingEngine
from llm.serving.schemas import GenerationRequest
from tests.support.tokenizers import StubTokenizer

pytestmark = pytest.mark.quick

PROMPT_TOKENS = [1, 2, 3]


def _step_vecs(token_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic [1, len(ids), 1, 2] K/V rows, one distinct row per id."""
    k = torch.tensor([[[float(token_id), float(-token_id)]] for token_id in token_ids]).unsqueeze(0)
    assert k.shape == (1, len(token_ids), 1, 2)
    return k, k.clone()


def _snapshot(cache: PagedKVCache) -> tuple:
    allocators = tuple(
        (tuple(alloc.free_blocks), dict(alloc.ref_counts), dict(alloc.pin_counts))
        for alloc in cache.block_manager.allocators
    )
    seqs = tuple(
        sorted((sid, tuple(info.block_table), info.num_tokens) for sid, info in cache.block_manager.sequences.items())
    )
    return allocators, seqs


def test_def1_replay_after_replayer_release_reuses_the_pinned_prefix():
    """Unit-level DEF-1: a live owner's entry survives the replayer's free.

    Steps (all through the public PagedKVCache API):
    1. A prefills 3 tokens (block_size=2) and registers its prefix [0, 1].
    2. B stages the cached prefix and both A and B write the boundary block:
       A copy-on-writes it away, B finishes and frees its (now private) copy.
    3. With the pre-fix code the entry still said [0, 1] while block 1 was back
       on the free list, so C's stage_prefix raised ValueError after forking 0.
       Fixed: C stages successfully, reads the same prompt K/V, and teardown
       returns every block.
    """
    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=8,
        block_size=2,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
        max_prefixes=4,
    )
    prompt_k, prompt_v = _step_vecs(PROMPT_TOKENS)
    cache.update(0, prompt_k, prompt_v)
    assert cache.get_block_table(0) == [0, 1]
    cache.add_prefix(0, PROMPT_TOKENS, cache.get_block_table(0))
    prefix_blocks = cache.try_get_prefix_blocks(PROMPT_TOKENS)
    assert prefix_blocks == [0, 1]
    # The cache now owns a pin on every block its entry names.
    assert [cache.block_manager.allocators[0].get_pin_count(block) for block in prefix_blocks] == [1, 1]

    cache.stage_prefix(1, prefix_blocks, len(PROMPT_TOKENS) - 1)
    decode_k, decode_v = _step_vecs([4])
    cache.update(0, decode_k, decode_v)  # A enters the shared boundary block -> COW
    cache.update(1, prompt_k[:, 2:3], prompt_v[:, 2:3])  # B's idempotent last-token write
    cache.free(1)  # B finishes; its private copy of the old boundary block is released

    assert cache.try_get_prefix_blocks(PROMPT_TOKENS) is not None, (
        "the owner is still running: its prefix entry must remain replayable after the replayer finishes"
    )
    third_blocks = cache.try_get_prefix_blocks(PROMPT_TOKENS)
    assert third_blocks is not None
    staged = cache.stage_prefix(2, third_blocks, len(PROMPT_TOKENS) - 1)
    assert staged == [0, 1], "a fixed cache stages the still-pinned prefix instead of raising"

    # The cached prefix bytes are still the prompt's: owner and third request agree.
    owner_prefix = cache.get(0, 0, len(PROMPT_TOKENS))[0]
    replay_prefix = cache.get(2, 0, len(PROMPT_TOKENS) - 1)[0]
    assert torch.equal(owner_prefix[:, : len(PROMPT_TOKENS) - 1], replay_prefix)
    cache.update(2, prompt_k[:, 2:3], prompt_v[:, 2:3])
    assert torch.equal(cache.get(0, 0, len(PROMPT_TOKENS))[0], cache.get(2, 0, len(PROMPT_TOKENS))[0])

    # No leak: after every sequence is gone, so are the pins and the refcounts.
    cache.free(0)
    cache.free(2)
    for alloc in cache.block_manager.allocators:
        assert alloc.num_free_blocks == cache.num_blocks, "replay/COW leaked physical blocks"
        assert not alloc.pin_counts, "prefix pins were not released with the entries"
        assert not alloc.ref_counts


def test_def2_bad_prefix_is_rejected_before_any_block_is_forked():
    """DEF-2: a dangling prefix block must not half-fork the table.

    Validation must cover every block on every layer BEFORE the first fork, so
    the failed call leaves no inflated refcount (the pre-fix code incremented
    block 0 and then raised on block 1).
    """
    cache = PagedKVCache(
        num_layers=2,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=6,
        block_size=2,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
    )
    prompt_k, prompt_v = _step_vecs([1])
    cache.update(0, prompt_k, prompt_v)  # block 0 allocated; block 1 stays free
    before = _snapshot(cache)

    with pytest.raises(ValueError, match="not allocated"):
        cache.stage_prefix(1, [0, 1], 1)
    assert _snapshot(cache) == before, "a rejected prefix mutated the block manager (half-fork leak)"

    with pytest.raises(ValueError, match="duplicates"):
        cache.stage_prefix(1, [0, 0], 1)
    assert _snapshot(cache) == before

    # A valid prefix still works afterwards.
    staged = cache.stage_prefix(1, [0], 1)
    assert staged == [0]
    cache.free(1)
    cache.free(0)
    for alloc in cache.block_manager.allocators:
        assert alloc.num_free_blocks == cache.num_blocks


def test_def1_engine_repeated_prompt_after_replayer_release_does_not_livelock():
    """Engine-level DEF-1: A/B co-batched, B finishes, C replays the same prompt.

    Pre-fix this third ``step()`` raised ``ValueError: Block 1 is not allocated``;
    every later step re-raised in ``_lock_step_pre`` (A stopped decoding) and the
    failed staging leaked a refcount on block 0 (2 -> 3 -> 4 -> ...). The fixed
    engine must admit C, keep A advancing, and reclaim the whole block pool.
    """
    torch.manual_seed(0)
    model = DecoderModel(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    model.eval()
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=StubTokenizer(token_ids=PROMPT_TOKENS),
        device="cpu",
        max_batch_size=4,
        max_seq_len=16,
        dtype=torch.float32,
        use_paged_attention=True,
        max_blocks=8,
        block_size=2,
        enable_prefix_cache=True,
        max_prefixes=4,
    )
    paged = engine.paged_kv_cache
    assert paged is not None

    def add(request_id: str, max_new_tokens: int) -> None:
        request = GenerationRequest(prompt=request_id, max_new_tokens=max_new_tokens, temperature=0.0)
        request.request_id = request_id
        engine.add_request(request)

    add("A", 4)
    engine.step()
    assert paged.try_get_prefix_blocks(PROMPT_TOKENS) == [0, 1]
    slot_a = engine.slot_allocator.get_slot("A")

    add("B", 1)
    engine.step()  # A decodes and B stages the prefix in the SAME batch; B finishes here
    b_seq = engine.scheduler.get_sequence("B")
    assert b_seq is None or b_seq.is_finished(), "B should have completed within that step"
    assert engine.slot_allocator.get_slot("B") == -1, "B's slot must be released when it finishes"

    entry = paged.try_get_prefix_blocks(PROMPT_TOKENS)
    assert entry is not None
    a_tokens_before_c = paged.block_manager.get_num_tokens(slot_a)
    add("C", 2)
    engine.step()  # must not raise; this is the counterexample's failing call
    slot_c = engine.slot_allocator.get_slot("C")
    assert slot_c >= 0, "C should still be running after its first generated token"
    assert paged.get_block_table(slot_c) == entry, "C must stage the still-pinned cached prefix"
    assert paged.block_manager.get_num_tokens(slot_a) == a_tokens_before_c + 1, (
        "A stopped advancing: the failed prefix staging livelocked the engine"
    )

    for _ in range(20):
        if not engine.scheduler.has_pending_work:
            break
        engine.step()

    assert not engine.scheduler.has_pending_work
    assert engine.slot_allocator.num_free == engine.slot_allocator.total_slots
    for alloc in paged.block_manager.allocators:
        assert alloc.num_free_blocks == paged.num_blocks
        assert not alloc.pin_counts
        assert not alloc.ref_counts
