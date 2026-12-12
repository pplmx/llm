"""Round-10 coverage audit: parallelism, dedup, serving middleware/metrics,
PEFT subclasses and tokenization invariants.

Evidence for PP-1/PP-2, DEDUP-1/DEDUP-2, MW-1, MET-1, PEFT-4/PEFT-5 and TOK-3
in ``docs/verification/invariants.md``.

PEFT-4 is an OPEN counterexample (DEF-8): nested ``disable_ia3`` overwrites the
saved scale. It is pinned with a strict xfail; the others are passing checks.

Run with::

    uv run --frozen pytest tests/verification/test_coverage_round10.py -q
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from prometheus_client import CollectorRegistry
from torch import nn

from llm.core.ia3 import IA3Linear, disable_ia3, enable_ia3
from llm.data.sources import DedupTextSource, TextSource
from llm.serving.metrics import ServingMetrics
from llm.serving.middleware import RequestBodySizeLimit
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer
from llm.training.distributed.pipeline import partition_decoder_model, pp_dp_layout

pytestmark = pytest.mark.quick


class _ListSource(TextSource):
    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def iter_texts(self, skip: int = 0):
        yield from self.texts[skip:]


def _hash(text: str, normalize) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# PP-1: pipeline+DP 2D layout is a rank <-> coordinate bijection
# ---------------------------------------------------------------------------


def test_pp_1_pp_dp_layout_is_a_bijection_and_rejects_invalid_shapes():
    """PP-1: ``rank = dp_rank * pp_size + pp_rank`` is a bijection for divisors.

    Enumerated over every small world size and divisor; extents <= 0 collapse to
    one pipeline group; an oversized or non-dividing pp_size raises before any
    mapping.
    """
    for world_size in range(1, 13):
        for pp_size in [d for d in range(1, world_size + 1) if world_size % d == 0]:
            seen = set()
            for rank in range(world_size):
                resolved_pp, dp_size, dp_rank, pp_rank = pp_dp_layout(world_size, pp_size, rank)
                assert resolved_pp == pp_size
                assert dp_size == world_size // pp_size
                assert rank == dp_rank * pp_size + pp_rank
                assert dp_rank == rank // pp_size
                assert pp_rank == rank % pp_size
                assert (dp_rank, pp_rank) not in seen
                seen.add((dp_rank, pp_rank))
            assert seen == {(d, p) for d in range(world_size // pp_size) for p in range(pp_size)}
        assert pp_dp_layout(world_size, None, 0) == (world_size, 1, 0, 0)
        assert pp_dp_layout(world_size, 0, 0) == (world_size, 1, 0, 0)
        assert pp_dp_layout(world_size, -2, 0) == (world_size, 1, 0, 0)

    with pytest.raises(ValueError, match="cannot exceed"):
        pp_dp_layout(4, 8, 0)
    with pytest.raises(ValueError, match="must divide"):
        pp_dp_layout(6, 4, 0)


# ---------------------------------------------------------------------------
# PP-2: partition_decoder_model is a layer partition with shared edges
# ---------------------------------------------------------------------------


def test_pp_2_partition_decoder_model_covers_layers_once_and_shares_edges():
    """PP-2: stages partition the transformer blocks exactly once, in order.

    For 1..6 stages over a 4-layer model: the concatenated stage blocks are the
    original block objects in the original order (same identity, no duplication
    or omission); stage sizes differ by at most one; stage 0 shares the
    embedding and the last stage shares final_norm/lm_head; a model without a
    transformer-block ModuleList raises NotImplementedError.
    """
    from llm.models.decoder import DecoderModel

    model = DecoderModel(vocab_size=32, hidden_size=8, num_layers=4, num_heads=2, max_seq_len=8)
    for num_stages in (1, 2, 3, 5, 6):
        stages = partition_decoder_model(model, num_stages)
        assert len(stages) == num_stages
        flattened = [block for stage in stages for block in stage.blocks]
        assert len(flattened) == 4
        assert all(actual is expected for actual, expected in zip(flattened, model.transformer_blocks, strict=True))
        sizes = [len(stage.blocks) for stage in stages]
        assert max(sizes) - min(sizes) <= 1
        assert stages[0].embedding_layer is model.embedding_layer
        assert stages[-1].final_norm is model.final_norm
        assert stages[-1].lm_head is model.lm_head

    with pytest.raises(NotImplementedError, match="transformer_blocks"):
        partition_decoder_model(nn.Linear(3, 3), 2)


# ---------------------------------------------------------------------------
# DEDUP-1: dedup scope/order/persistence contract
# ---------------------------------------------------------------------------


def test_dedup_1_per_pass_order_baseline_and_persistence():
    """DEDUP-1: first-occurrence order, normalized duplicates, per-pass scope.

    In-memory mode drops duplicates of the *normalized* text (``"a b"`` and
    ``"a   b"`` collide; ``"A B"`` is distinct), yields first occurrences in
    order, and re-yields the same sequence on a second pass (dedup is per-pass,
    not lifetime-wide). Persisted mode seeds the seen-set from the file, appends
    each newly yielded digest once, and ``reset_cross_run_seen`` clears the
    baseline while in-memory dedup still applies.
    """
    normalize = lambda text: " ".join(text.split())  # noqa: E731 - simple test normalizer
    texts = ["a b", "A B", "a   b", "c", "a b", "d"]
    source = DedupTextSource(_ListSource(texts), normalize=normalize)
    assert list(source.iter_texts()) == ["a b", "A B", "c", "d"]
    assert list(source.iter_texts()) == ["a b", "A B", "c", "d"]

    seen_path = Path(__file__).resolve().parent / "_dedup_seen.txt"
    seen_path.unlink(missing_ok=True)
    baseline = DedupTextSource(_ListSource(texts), normalize=normalize, seen_hashes_path=seen_path)
    assert list(baseline.iter_texts()) == ["a b", "A B", "c", "d"]
    assert not seen_path.exists() or seen_path.read_text() == ""

    writer = DedupTextSource(
        _ListSource(texts), normalize=normalize, seen_hashes_path=seen_path, write_seen_hashes=True
    )
    expected = ["a b", "A B", "c", "d"]
    assert list(writer.iter_texts()) == expected
    lines = seen_path.read_text().splitlines()
    assert lines == [_hash(text, normalize) for text in expected]

    persisted = DedupTextSource(_ListSource(texts), normalize=normalize, seen_hashes_path=seen_path)
    assert list(persisted.iter_texts()) == []
    persisted.reset_cross_run_seen()
    assert list(persisted.iter_texts()) == expected

    with pytest.raises(ValueError, match="requires seen_hashes_path"):
        DedupTextSource(_ListSource(texts), write_seen_hashes=True)
    with pytest.raises(ValueError, match="hash"):
        DedupTextSource(_ListSource(texts), hash_algo="not-a-real-algorithm")
    seen_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# DEDUP-2: survivor-counted skip/resume contract
# ---------------------------------------------------------------------------


def test_dedup_2_skip_counts_survivors_in_both_modes(tmp_path: Path):
    """DEDUP-2: ``skip=k`` yields exactly the survivors after the first k.

    The raw stream contains duplicates; skip counts SURVIVORS, not raw records
    (skipping raw position 1 in ``a a b c`` would be wrong). Checked for both
    in-memory and persisted (read-only baseline) modes, plus a pre-seeded
    baseline: skip composes with cross-run dedup rather than bypassing it.
    """
    normalize = lambda text: text  # noqa: E731 - identity normalizer for the resume case
    texts = ["a", "a", "b", "c"]
    survivors = ["a", "b", "c"]

    for skip in range(len(survivors) + 2):
        source = DedupTextSource(_ListSource(texts), normalize=normalize)
        assert list(source.iter_texts(skip=skip)) == survivors[skip:]

    empty_seen = tmp_path / "empty-seen.txt"
    empty_seen.write_text("", encoding="utf-8")
    for skip in range(len(survivors) + 1):
        source = DedupTextSource(
            _ListSource(texts), normalize=normalize, seen_hashes_path=empty_seen, write_seen_hashes=False
        )
        assert list(source.iter_texts(skip=skip)) == survivors[skip:]

    baseline = tmp_path / "baseline.txt"
    baseline.write_text(_hash("a", normalize) + "\n", encoding="utf-8")
    for skip in range(3):
        source = DedupTextSource(
            _ListSource(texts), normalize=normalize, seen_hashes_path=baseline, write_seen_hashes=False
        )
        assert list(source.iter_texts(skip=skip)) == ["b", "c"][skip:]


# ---------------------------------------------------------------------------
# MW-1: request-body size middleware
# ---------------------------------------------------------------------------


def _run_middleware(middleware, scope, messages):
    sent: list[dict] = []
    pending = list(messages)

    async def receive():
        return pending.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return sent


def test_mw_1_body_size_limit_rejects_before_buffering_and_emits_413():
    """MW-1: declared/content-length and streamed bodies over the cap get 413.

    A declared ``Content-Length`` over the cap is rejected before the wrapped
    app is called; a chunked body that crosses the cap while the app reads it
    produces the same 413 envelope (``error.code=payload_too_large``) with a
    matching ``content-length``; at/below the cap the app runs normally; a
    non-HTTP scope passes through untouched.
    """
    called: list[dict] = []

    async def app(scope, receive, send):
        called.append(scope)
        if scope["type"] != "http":
            await send({"type": "lifespan.startup.complete"})
            return
        while True:
            message = await receive()
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    over_scope = {"type": "http", "headers": [(b"content-length", b"10")]}
    sent = _run_middleware(RequestBodySizeLimit(app, max_bytes=5), over_scope, [])
    assert called == [], "an oversized declared body reached the wrapped app"
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    payload = json.loads(sent[1]["body"])
    assert payload["error"]["code"] == "payload_too_large"
    assert payload["error"]["details"]["limit_bytes"] == 5
    assert sent[0]["headers"] == [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(sent[1]["body"])).encode()),
    ]

    chunked_scope = {"type": "http", "headers": []}
    chunks = [
        {"type": "http.request", "body": b"abc", "more_body": True},
        {"type": "http.request", "body": b"def", "more_body": False},
    ]
    sent = _run_middleware(RequestBodySizeLimit(app, max_bytes=5), chunked_scope, chunks)
    assert called, "the app should have started reading the chunked body"
    assert sent[0]["status"] == 413

    small_scope = {"type": "http", "headers": []}
    sent = _run_middleware(
        RequestBodySizeLimit(app, max_bytes=5),
        small_scope,
        [{"type": "http.request", "body": b"abc", "more_body": False}],
    )
    assert sent[0]["status"] == 200
    assert sent[1]["body"] == b"ok"

    non_http = {"type": "lifespan"}
    called.clear()
    _run_middleware(RequestBodySizeLimit(app, max_bytes=5), non_http, [])
    assert called == [non_http], "non-HTTP scopes must pass through unchanged"

    # A malformed declared length falls through to the incremental cap.
    sent = _run_middleware(
        RequestBodySizeLimit(app, max_bytes=5),
        {"type": "http", "headers": [(b"content-length", b"not-a-number")]},
        [{"type": "http.request", "body": b"abc", "more_body": False}],
    )
    assert sent[0]["status"] == 200


# ---------------------------------------------------------------------------
# MET-1: serving metric validation and observation
# ---------------------------------------------------------------------------


def _sample(registry: CollectorRegistry, name: str, labels: dict | None = None) -> float:
    value = registry.get_sample_value(name, labels or {})
    assert value is not None, f"metric {name} missing"
    return value


def test_met_1_metrics_validate_before_publishing():
    """MET-1: gauges only publish valid ratios; invalid values raise unchanged.

    Batch fill ratio is ``scheduled / total_active_slots`` in [0, 1]; zero slots,
    negative/over-cap counts and non-finite hit ratios raise ``ValueError``
    BEFORE the gauge changes. Token observation updates both the cumulative
    counter and the per-request histogram by the same amount; a negative count
    raises without touching either.
    """
    registry = CollectorRegistry()
    metrics = ServingMetrics(registry=registry)

    for scheduled, total, expected in ((0, 4, 0.0), (3, 4, 0.75), (4, 4, 1.0)):
        metrics.record_batch_fill_ratio(scheduled=scheduled, total_active_slots=total)
        assert math.isclose(_sample(registry, "llm_batch_fill_ratio"), expected)
    before = _sample(registry, "llm_batch_fill_ratio")
    for scheduled, total in ((0, 0), (5, 4), (-1, 4), (1, 0)):
        with pytest.raises(ValueError, match=r"fill ratio|total_active_slots"):
            metrics.record_batch_fill_ratio(scheduled=scheduled, total_active_slots=total)
        assert _sample(registry, "llm_batch_fill_ratio") == before

    for ratio in (0.0, 0.25, 1.0):
        metrics.record_kv_cache_hit_ratio(ratio)
        assert math.isclose(_sample(registry, "llm_kv_cache_hit_ratio"), ratio)
    before = _sample(registry, "llm_kv_cache_hit_ratio")
    for ratio in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="hit ratio"):
            metrics.record_kv_cache_hit_ratio(ratio)
        assert _sample(registry, "llm_kv_cache_hit_ratio") == before

    metrics.observe_tokens(endpoint="endpoint", token_count=5)
    assert _sample(registry, "llm_tokens_generated_total", {"endpoint": "endpoint"}) == 5
    assert _sample(registry, "llm_tokens_per_request_count", {"endpoint": "endpoint"}) == 1
    assert _sample(registry, "llm_tokens_per_request_sum", {"endpoint": "endpoint"}) == 5
    with pytest.raises(ValueError, match="token_count"):
        metrics.observe_tokens(endpoint="endpoint", token_count=-1)
    assert _sample(registry, "llm_tokens_generated_total", {"endpoint": "endpoint"}) == 5


# ---------------------------------------------------------------------------
# PEFT-4 (open) / PEFT-5: IA3 nested disable and merge
# ---------------------------------------------------------------------------


def test_peft_4_ia3_disable_enable_nests_and_preserves_the_scale():
    """PEFT-4/DEF-8 fixed: nested disable keeps the first snapshot; merged is inert.

    Pre-fix, ``disable_ia3`` re-snapshotted on every call, so the second call
    stored ones and ``enable_ia3`` restored ones instead of the trained scale.
    The fix snapshots only when no snapshot exists and skips an already-merged
    wrapper (nothing to disable; merge owns the folded state). Verified here for
    nested disable and for merged-disable + unmerge. Lead regression counterpart:
    ``tests/core/test_ia3_disable_nested.py`` (three cases, guard 47).
    """
    layer = IA3Linear(nn.Linear(3, 2))
    with torch.no_grad():
        layer.ia3_l.copy_(torch.tensor([2.0, 3.0]))
    original = layer.ia3_l.detach().clone()
    x = torch.randn(2, 3)
    before = layer(x).detach().clone()

    disable_ia3(layer)
    disable_ia3(layer)
    enable_ia3(layer)
    assert torch.equal(layer.ia3_l, original), "nested disable lost the trained IA3 scale"
    assert torch.allclose(layer(x), before, atol=1e-6)

    merged = IA3Linear(nn.Linear(3, 2))
    with torch.no_grad():
        merged.ia3_l.copy_(original)
    merged_before = merged(x).detach().clone()
    merged.merge_weights()
    disable_ia3(merged)  # already merged: must be a no-op
    assert torch.equal(merged.ia3_l, torch.ones(2))
    enable_ia3(merged)  # no snapshot was taken
    assert torch.equal(merged.ia3_l, torch.ones(2))
    assert torch.allclose(merged(x), merged_before, atol=1e-6)
    merged.unmerge_weights()
    assert torch.equal(merged.ia3_l, original)


def test_peft_5_ia3_merge_unmerge_preserves_forward_and_weight():
    """PEFT-5: IA3 merge folds the scale; unmerge restores it; both idempotent.

    Merge multiplies each output row (and bias) by ``ia3_l`` and sets the active
    scale to ones, so the forward is unchanged; a second merge is a no-op.
    Unmerge restores the original scaling/weight/bias and forward; a second
    unmerge is a no-op.
    """
    layer = IA3Linear(nn.Linear(3, 2), init_scale=1.0)
    with torch.no_grad():
        layer.ia3_l.copy_(torch.tensor([2.0, 3.0]))
    original_weight = layer.base_layer.weight.detach().clone()
    original_bias = layer.base_layer.bias.detach().clone()
    original_scale = layer.ia3_l.detach().clone()
    x = torch.randn(2, 3)
    before = layer(x).detach().clone()

    layer.merge_weights()
    assert torch.equal(layer.ia3_l, torch.ones(2))
    assert torch.allclose(layer(x), before, atol=1e-6)
    merged_weight = layer.base_layer.weight.detach().clone()
    layer.merge_weights()  # idempotent
    assert torch.equal(layer.base_layer.weight, merged_weight)
    assert torch.equal(layer.ia3_l, torch.ones(2))

    layer.unmerge_weights()
    assert torch.allclose(layer.ia3_l, original_scale, atol=1e-6)
    assert torch.allclose(layer.base_layer.weight, original_weight, atol=1e-6)
    assert torch.allclose(layer.base_layer.bias, original_bias, atol=1e-6)
    assert torch.allclose(layer(x), before, atol=1e-6)
    layer.unmerge_weights()  # no-op
    assert torch.allclose(layer.base_layer.weight, original_weight, atol=1e-6)


# ---------------------------------------------------------------------------
# TOK-3: simple character tokenizer contract
# ---------------------------------------------------------------------------


def test_tok_3_simple_character_tokenizer_roundtrip_and_specials():
    """TOK-3: character tokenizer is a bijective codec over its corpus chars.

    The vocabulary is the sorted corpus characters plus declared specials;
    ``stoi``/``itos`` are inverse bijections of size ``vocab_size``; ordinary
    text round-trips; registered PAD/EOS/BOS markers encode as single ids;
    unknown characters raise KeyError instead of being silently dropped; bad
    corpus/text types raise TypeError.
    """
    corpus = ["abc", "<PAD>", "<EOS>", "<BOS>"]
    tokenizer = SimpleCharacterTokenizer(corpus)
    assert tokenizer.vocab_size == len(tokenizer.stoi) == len(tokenizer.itos)
    for char, token_id in tokenizer.stoi.items():
        assert tokenizer.itos[token_id] == char
    assert sorted(tokenizer.itos) == list(range(tokenizer.vocab_size))

    encoded = tokenizer.encode("abc")
    assert [tokenizer.decode([token_id]) for token_id in encoded] == ["a", "b", "c"]
    assert tokenizer.decode(encoded) == "abc"
    assert tokenizer.pad_token_id == tokenizer.stoi["<PAD>"]
    assert tokenizer.eos_token_id == tokenizer.stoi["<EOS>"]
    assert tokenizer.bos_token_id == tokenizer.stoi["<BOS>"]
    for marker in ("<PAD>", "<EOS>", "<BOS>"):
        assert tokenizer.encode(marker) == [tokenizer.stoi[marker]]

    with pytest.raises(KeyError):
        tokenizer.encode("z")
    with pytest.raises(TypeError):
        tokenizer.encode(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SimpleCharacterTokenizer("not-a-list")  # type: ignore[arg-type]
