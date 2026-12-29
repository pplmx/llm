"""Property tests for 4-byte token hashing, tokenizer-aware token counts, marker counts, multi-byte stops and KV-slot backpressure.

Bugs (all ``example-guard`` records converted in round 51):

* ``c400b6a9`` — ``SlotPrefixCache.hash_tokens`` hashed ``bytes(tokens)``,
  which raises ``ValueError`` for ids outside [0, 256) (BPE/SentencePiece
  vocabularies routinely reach 50k-128k). Ids are now packed as 4-byte ints.
* ``0baffa87`` — ``/batch_generate`` reported ``token_count=len(text)``
  (characters) while the metric and sibling route used ``_token_count``.
  Each row now reports the tokenizer-aware count.
* ``6e085275`` — ``_token_count`` re-encoded mixed text containing a
  declared special marker as the marker's characters (e.g. "a<PAD>b" -> 7)
  instead of counting it as one token per occurrence. Markers now count 1.
* ``d8181047`` — ``batch_generate``'s stop path decoded one token at a time,
  corrupting split multi-byte characters to U+FFFD and breaking stops that
  span tokens. It now assembles text through ``IncrementalDecoder``.
* ``77fd3342`` — ``SlotAllocator.allocate`` raised a bare ``RuntimeError`` when
  the KV pool was full, which routers mapped to "model unavailable". It now
  raises ``NoFreeSlotsError`` so callers surface retryable backpressure.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=6, deadline=None)
@given(ids=st.lists(st.integers(min_value=0, max_value=200_000), min_size=1, max_size=8))
def test_prefix_hash_accepts_large_token_ids(ids: list[int]) -> None:
    """hash_tokens must hashing arbitrary non-negative token ids without ValueError."""
    from llm.serving.batch_engine import SlotPrefixCache

    h1 = SlotPrefixCache.hash_tokens(ids)
    h2 = SlotPrefixCache.hash_tokens(list(ids))
    assert isinstance(h1, str)
    assert len(h1) == 64
    assert h1 == h2, "hash must be deterministic"


@settings(max_examples=4, deadline=None)
@given(vocab=st.integers(min_value=256, max_value=100_000))
def test_prefix_hash_distinguishes_distinct_lists(vocab: int) -> None:
    """Distinct id lists must hash differently across the full int range."""
    from llm.serving.batch_engine import SlotPrefixCache

    a = [vocab, vocab + 1, vocab + 2]
    b = [vocab + 1, vocab, vocab + 2]
    assert SlotPrefixCache.hash_tokens(a) != SlotPrefixCache.hash_tokens(b)


@settings(max_examples=4, deadline=None)
@given(completion=st.sampled_from(["hello", "world-wide", "abc"]))
def test_batch_generate_token_count_is_tokenizer_tokens(completion: str) -> None:
    """/batch_generate response token_count must be _token_count, not len(text)."""
    import asyncio
    from types import SimpleNamespace

    from prometheus_client import CollectorRegistry

    import llm.serving.routers.generate as gen
    from llm.serving.metrics import ServingMetrics
    from llm.serving.schemas import BatchGenerationRequest

    metrics = ServingMetrics(registry=CollectorRegistry())
    original = (gen.metrics, gen.config, gen.inference_semaphore, gen.generation_service, gen._sync_batch_generate)
    try:
        gen.metrics = metrics
        gen.config = SimpleNamespace(request_timeout=10.0)
        gen.inference_semaphore = None
        gen.generation_service = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda t: [7] * max(1, len(t) // 2)),
            model=SimpleNamespace(max_seq_len=512),
        )
        gen._sync_batch_generate = lambda prompts, **kw: [completion for _ in prompts]  # type: ignore[assignment]

        response = asyncio.run(
            gen.batch_generate_text(
                BatchGenerationRequest(prompts=["x"], max_new_tokens=3),
                config_=gen.config,
                _api_key=None,
            )
        )
        expected = max(1, len(completion) // 2)
        assert response.results[0].token_count == expected, (
            f"expected {expected} tokens for {completion!r}, got {response.results[0].token_count}"
        )
    finally:
        (
            gen.metrics,
            gen.config,
            gen.inference_semaphore,
            gen.generation_service,
            gen._sync_batch_generate,
        ) = original


@settings(max_examples=4, deadline=None)
@given(marker=st.sampled_from(["<PAD>", "<BOS>", "<EOS>"]))
def test_token_count_counts_special_marker_as_one(marker: str) -> None:
    """Each special-marker occurrence in mixed text must count as one token."""
    import llm.serving.routers.generate as gen
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tokenizer = SimpleCharacterTokenizer(["<BOS>", "<EOS>", "<PAD>"])
    original_service = gen.generation_service
    try:
        gen.generation_service = type("_S", (), {"tokenizer": tokenizer})()
        assert gen._token_count("a" + marker + "b") == 3, f"{marker} expanded into characters"
        assert gen._token_count(marker) == 1
        assert gen._token_count(marker + "x") == 2
        assert gen._token_count(marker + marker) == 2
    finally:
        gen.generation_service = original_service


def _byte_level_tokenizer(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from llm.tokenization.tokenizer import HFTokenizer

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["abc def 123"] * 50,
        trainers.BpeTrainer(
            vocab_size=280,
            special_tokens=["<pad>", "<eos>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",  # noqa: S106
        pad_token="<pad>",  # noqa: S106
    )
    fast.save_pretrained(str(tmp_path / "byte_level"))
    return HFTokenizer.from_pretrained(str(tmp_path / "byte_level"))


@settings(max_examples=3, deadline=None)
@given(text=st.sampled_from(["中文", "éé", "a中b"]))
def test_batch_generate_stop_path_assembles_multibyte_text(text: str, tmp_path_factory) -> None:
    """batch_generate with a stop must decode split multi-byte text without U+FFFD."""
    import llm.generation.eager as eager_module
    from llm.models.decoder import DecoderModel

    tokenizer = _byte_level_tokenizer(tmp_path_factory.mktemp("bpe"))
    ids = tokenizer.encode(text)
    model = DecoderModel(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=64,
        device="cpu",
    )

    forced = iter(ids)
    original = eager_module.sample_next_token
    eager_module.sample_next_token = lambda *a, **k: next(forced)
    try:
        with_stop = eager_module.batch_generate(
            model, tokenizer, ["x"], max_new_tokens=len(ids), temperature=0.0, stop="ZZZ", use_cache=False
        )
        forced = iter(ids)
        without_stop = eager_module.batch_generate(
            model, tokenizer, ["x"], max_new_tokens=len(ids), temperature=0.0, stop=None, use_cache=False
        )
    finally:
        eager_module.sample_next_token = original

    assert with_stop == without_stop == ["x" + text], (
        f"stop path corrupted multi-byte text: {with_stop!r} vs {without_stop!r}"
    )


@settings(max_examples=3, deadline=None)
@given(n_slots=st.sampled_from([2, 3, 4]))
def test_slot_allocator_exhaustion_raises_no_free_slots(n_slots: int) -> None:
    """Allocating past capacity must raise the typed NoFreeSlotsError, not a bare RuntimeError."""
    from llm.serving.batch_engine import NoFreeSlotsError, SlotAllocator
    from llm.serving.schemas import GenerationRequest

    allocator = SlotAllocator(total_slots=n_slots)
    for i in range(n_slots):
        allocator.allocate(f"req-{i}")
    assert allocator.num_free == 0
    with pytest.raises(NoFreeSlotsError, match=r"KV cache slots are in use"):
        allocator.allocate("req-overflow")
    _ = GenerationRequest(prompt="hi")
