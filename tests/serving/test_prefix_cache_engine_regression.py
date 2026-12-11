"""Engine-level regression for the paged prefix-cache replay bug.

The bug needs the real batching engine because it is a *schedule* that frees
a shared block, not a single cache call:

1. request A prefills "abc" (3 tokens, block_size=2 -> blocks [0, 1]) and
   registers its prompt in the prefix cache;
2. request B for the same prompt joins in the next step. B stages the cached
   prefix (2 tokens) and runs the final prompt token; A writes its fourth
   token at the same time and copy-on-writes block 1, so A's table becomes
   [0, 2] while the cache entry still names [0, 1];
3. B finishes after one token and is freed. Before the fix, B's free returned
   block 1 to the free list even though A's cache entry still pointed at it;
4. request C for the same prompt stages the entry: forking freed block 1
   raised ``ValueError: Block 1 is not allocated`` *after* block 0 had been
   forked, so C's step failed and the engine kept retrying the same poisoned
   state (A never progressed either).

With the pin fix the cache entry pins block 1 while it is live, B's free
does not return it to the free list, and C's step succeeds.
"""

from __future__ import annotations

import torch

from llm.models.decoder import DecoderModel
from llm.serving.batch_engine import ContinuousBatchingEngine
from llm.serving.schemas import GenerationRequest
from tests.support.tokenizers import CharTokenizer


def _engine() -> ContinuousBatchingEngine:
    model = DecoderModel(
        vocab_size=128,
        hidden_size=16,
        num_layers=1,
        num_heads=4,
        max_seq_len=64,
        mlp_impl="mlp",
        attn_impl="mha",
        embedding_dropout_p=0.0,
        attn_dropout_p=0.0,
        mlp_dropout_p=0.0,
        device="cpu",
        dtype=torch.float32,
    )
    tokenizer = CharTokenizer()
    tokenizer.eos_token_id = 999  # never sampled: keeps requests alive on purpose
    return ContinuousBatchingEngine(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        max_batch_size=2,
        max_seq_len=64,
        dtype=torch.float32,
        enable_prefix_cache=True,
        use_paged_attention=True,
        max_blocks=32,
        block_size=2,
    )


def _drive_until_idle(engine: ContinuousBatchingEngine, limit: int = 32) -> int:
    steps = 0
    while engine.scheduler.has_pending_work:
        engine.step()
        steps += 1
        if steps > limit:
            raise AssertionError(f"engine did not drain after {limit} steps: {engine.scheduler!r}")
    return steps


def test_third_request_replaying_a_freed_shared_block_does_not_livelock() -> None:
    engine = _engine()
    cache = engine.paged_kv_cache
    assert cache is not None
    initial_free = cache.block_manager.num_free_blocks
    prompt_tokens = engine.tokenizer.encode("abc")

    engine.add_request(GenerationRequest(prompt="abc", max_new_tokens=4, temperature=0.0))
    engine.step()
    assert cache.try_get_prefix_blocks(prompt_tokens) is not None, "first request did not register its prompt"
    assert cache._pinned_prefix_blocks, "prefix entry is not pinned; the replay scenario would dangle"

    # A and B share the step; B frees the boundary block after one token.
    engine.add_request(GenerationRequest(prompt="abc", max_new_tokens=1, temperature=0.0))
    engine.step()
    engine.step()  # B is released here; this was where block 1 went back to the pool

    # Third request: forks the cached prefix. Before the fix this raised.
    engine.add_request(GenerationRequest(prompt="abc", max_new_tokens=2, temperature=0.0))
    stats = engine.step()
    assert stats.scheduled >= 1
    assert all(seq.status.name != "FAILED" for seq in engine.scheduler.running)

    _drive_until_idle(engine)

    assert cache.block_manager.num_free_blocks == initial_free, (
        f"prefix replay leaked blocks: {initial_free} -> {cache.block_manager.num_free_blocks}"
    )
    assert cache._pinned_prefix_blocks == {}, "prefix cache left pins behind after every request finished"
