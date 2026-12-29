"""Property tests for paged-attention guards, use_cache threading, dedup recycle, prefix ownership and causal masks.

Bugs (all ``example-guard`` records converted in round 59):

* ``e6380c1e`` — ``paged_attention_forward`` crashed in ``torch.cat`` when a
  sequence had no valid KV blocks (seq_len 0 or all block IDs out of range);
  ``PagedKVCache.get`` silently mis-sliced out-of-range indices. Empty
  gathers now yield zero-padded K/V and ``get`` raises clear ``ValueError``.
* ``e1fcbfb3`` — ``eager.batch_generate`` hardcoded ``use_cache=True`` and the
  eager backend's ``batch_generate`` never forwarded ``config.use_cache``, so
  the same ``GenerationConfig`` behaved differently by backend.
* ``f08bb93f`` — a corpus fully consumed and hashed in an earlier run made a
  fresh ``DedupTextSource`` classify everything as already-seen; the engine's
  corpus-cycle ``reset()`` never cleared the cross-run baseline, raising
  "streaming corpus is empty". ``reset_cross_run_seen`` now clears only the
  baseline while keeping in-pass dedup.
* ``aacacad6`` — freeing a sequence that merely replayed a shared prefix
  evicted the registering owner's prefix entry (or another owner's). Only the
  current owner may invalidate an entry.
* ``cf885ccb`` — the engine built its causal mask from the zero-initialised
  position buffer, collapsing every query row to q_pos=0 so decode attention
  saw only the first prompt token. The mask is now built from real positions.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=4, deadline=None)
@given(seq_len=st.sampled_from([0, 1, 3]))
def test_paged_attention_forward_handles_empty_or_oob_blocks(seq_len: int) -> None:
    """paged_attention_forward must not crash when a row has no valid KV blocks."""
    from llm.core.paged_attention.attention import paged_attention_forward

    batch, heads, q_len, head_dim = 1, 2, 1, 4
    q = torch.randn(batch, heads, q_len, head_dim)
    k_cache = torch.randn(4, heads, 8, head_dim)
    v_cache = torch.randn(4, heads, 8, head_dim)
    # All block ids out of range -> no valid gather, empty (or zero-length) path.
    block_tables = torch.full((batch, 2), 99, dtype=torch.long)
    seq_lens = torch.tensor([seq_len], dtype=torch.long)
    out = paged_attention_forward(q, k_cache, v_cache, block_tables, seq_lens, num_kv_heads=heads, block_size=8)
    assert out.shape == (batch, heads, q_len, head_dim)
    assert torch.isfinite(out).all()


@settings(max_examples=3, deadline=None)
@given(start=st.sampled_from([-1, -2]))
def test_paged_kv_get_rejects_out_of_bounds(start: int) -> None:
    """PagedKVCache.get must raise ValueError for an out-of-bounds range."""
    from llm.core.paged_attention.paged_kv_cache import PagedKVCache

    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        num_blocks=4,
        block_size=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    k = torch.randn(1, 4, 1, 4)
    v = torch.randn(1, 4, 1, 4)
    cache.update(seq_id=1, k_new=k, v_new=v)
    with pytest.raises(ValueError, match=r"out of bounds|must be less than"):
        cache.get(seq_id=1, start_idx=start, end_idx=2)


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(use_cache=st.booleans())
def test_batch_generate_use_cache_parity(use_cache: bool, tiny_model) -> None:
    """eager batch_generate must produce the same greedy output with and without KV cache."""
    from llm.generation.eager import batch_generate
    from tests.support.tokenizers import StubTokenizer

    tokenizer = StubTokenizer()
    out = batch_generate(tiny_model, tokenizer, ["hello"], max_new_tokens=3, temperature=0.0, use_cache=use_cache)
    out_other = batch_generate(
        tiny_model, tokenizer, ["hello"], max_new_tokens=3, temperature=0.0, use_cache=not use_cache
    )
    assert out == out_other, f"use_cache={use_cache} diverged from its opposite: {out} vs {out_other}"


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(n_records=st.sampled_from([3, 5]))
def test_eager_backend_forwards_use_cache(n_records: int, tiny_model) -> None:
    """EagerGenerationBackend.batch_generate must forward config.use_cache to eager batch_generate."""
    from llm.generation.backends import EagerGenerationBackend, GenerationConfig
    from tests.support.tokenizers import StubTokenizer

    calls: list[bool] = []
    import llm.generation.eager as eager_module

    original = eager_module.batch_generate

    def _spy(model, tokenizer, prompts, **kwargs):  # noqa: ARG001
        calls.append(kwargs.get("use_cache"))
        return ["x" for _ in prompts]

    eager_module.batch_generate = _spy  # type: ignore[assignment]
    try:
        backend = EagerGenerationBackend()
        out = backend.batch_generate(
            tiny_model,
            StubTokenizer(),
            [f"p{i}" for i in range(n_records)],
            GenerationConfig(use_cache=False),
        )
    finally:
        eager_module.batch_generate = original
    assert calls == [False], f"EagerGenerationBackend.batch_generate did not forward use_cache=False: {calls}"
    assert len(out) == n_records


@settings(max_examples=3, deadline=None)
@given(dup=st.sampled_from([True, False]))
def test_dedup_reset_cross_run_seen_recycles_corpus(dup: bool, tmp_path_factory) -> None:
    """reset_cross_run_seen must let a fresh source re-yield the corpus while dropping in-pass dupes."""
    from llm.data.sources import DedupTextSource, LocalLineTextSource

    tmp_path = tmp_path_factory.mktemp("dedup")
    data_path = tmp_path / "data.txt"
    records = ["a", "b", "c", "d"] + (["a"] if dup else [])
    data_path.write_text("\n".join(records) + "\n", encoding="utf-8")
    seen_path = tmp_path / "seen.txt"

    run1 = list(
        DedupTextSource(LocalLineTextSource(data_path), seen_hashes_path=seen_path, write_seen_hashes=True).iter_texts()
    )
    expected = ["a", "b", "c", "d"]
    assert run1 == expected

    fresh = DedupTextSource(LocalLineTextSource(data_path), seen_hashes_path=seen_path, write_seen_hashes=True)
    assert list(fresh.iter_texts()) == [], "cross-run dedup must drop everything on a fresh source"
    fresh.reset_cross_run_seen()
    recycled = list(fresh.iter_texts())
    assert recycled == expected, f"recycled pass must drop in-pass dupes and re-yield records: {recycled}"


@settings(max_examples=3, deadline=None)
@given(n_tokens=st.sampled_from([5, 9]))
def test_free_hitting_sequence_preserves_owner_prefix(n_tokens: int) -> None:
    """Freeing a sequence that replayed a shared prefix must not evict the owner's entry."""
    from llm.core.paged_attention.paged_kv_cache import PagedKVCache

    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        num_blocks=8,
        block_size=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        enable_prefix_cache=True,
    )
    k = torch.randn(1, n_tokens, 2, 8)
    v = torch.randn(1, n_tokens, 2, 8)
    table1 = cache.update(seq_id=1, k_new=k, v_new=v)
    tokens = list(range(1, n_tokens + 1))
    cache.add_prefix(seq_id=1, prefix_tokens=tokens, block_ids=table1)

    # Sanity: entry is cached before any free.
    assert cache.try_get_prefix_blocks(tokens) == table1

    # Second sequence replays the same prefix and registers its own entry on the
    # SAME hash (as a second prefill would) — the newest registrar becomes owner.
    cache.stage_prefix(seq_id=2, prefix_block_ids=table1, num_prefix_tokens=n_tokens)
    cache.add_prefix(seq_id=2, prefix_tokens=tokens, block_ids=table1)

    # Freeing seq 1 (former owner) must NOT drop the entry now owned by seq 2.
    cache.free(seq_id=1)
    assert cache.try_get_prefix_blocks(tokens) == table1, (
        "stale previous owner's free() evicted the current owner's prefix entry"
    )

    # Freeing the current owner (seq 2) drops the entry.
    cache.free(seq_id=2)
    assert cache.try_get_prefix_blocks(tokens) is None


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(prompt=st.sampled_from(["abcd", "hello"]))
def test_engine_greedy_matches_eager_reference(prompt: str, tiny_model) -> None:
    """Continuous-batching greedy output must match the eager reference token-for-token."""
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.schemas import GenerationRequest

    class _Tok:
        eos_token_id = 99
        pad_token_id = 0

        def encode(self, text: str) -> list[int]:
            return list(range(1, len(text) + 1))

        def decode(self, ids) -> str:
            return " ".join(map(str, ids))

    mock_tokenizer = _Tok()
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=next(tiny_model.parameters()).device.type,
        dtype=torch.float32,
    )
    req = GenerationRequest(prompt=prompt, max_new_tokens=6, temperature=0.0)
    req.request_id = "req-greedy"
    engine.add_request(req)
    seq = engine.scheduler.get_sequence("req-greedy")
    for _ in range(20):
        if seq.is_finished():
            break
        engine.step()
    assert seq is not None
    assert seq.is_finished()
    engine_ids = list(seq.generated_ids)

    # Reference greedy with the same pad-masked argmax as eager.generate
    ids = list(mock_tokenizer.encode(prompt))
    model_device = next(tiny_model.parameters()).device
    with torch.no_grad():
        for _ in range(6):
            out = tiny_model(torch.tensor([ids], dtype=torch.long, device=model_device), use_cache=False)
            logits = out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]
            logits = logits.clone()
            logits[mock_tokenizer.pad_token_id] = float("-inf")
            ids.append(int(logits.argmax().item()))
    eager_ids = ids[len(mock_tokenizer.encode(prompt)) :]
    assert engine_ids == eager_ids, f"engine {engine_ids} != eager {eager_ids} for prompt {prompt!r}"
