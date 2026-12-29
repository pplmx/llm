"""Property tests for corpus cycling, chat first token, empty JSONL warning, scheduler locks and prefix invalidation.

Bugs (all ``example-guard`` records converted in round 55):

* ``3833765e`` — when a streaming corpus was exhausted before
  ``steps_per_epoch``, re-iterating the dataloader resumed from the persisted
  end cursor and raised StopIteration. The engine now calls the dataset's
  ``reset()`` before re-iterating so pretraining cycles the corpus.
* ``29ab1369`` — the chat SSE handler stripped streamed chunks whenever
  ``prompt.startswith(token)``, silently dropping a legitimate first token
  that happened to be a prompt prefix. Chunks now stream verbatim.
* ``37984e81`` — JSONL datasets (SFT/DPO/reward) with every row skipped built
  a zero-length Dataset with no clue why; they now log a warning naming the
  file and reasons.
* ``f8231df7`` — ``Scheduler`` reads/mutations ran on the streaming thread
  without any lock while ``step()`` mutated the same deques, risking torn
  reads / "deque mutated during iteration". All access now takes an internal
  lock.
* ``c7ab648a`` — freeing a KV slot returned it to the pool without
  invalidating the prefix-cache entry that named it, so a later request could
  replay stale KV. Slots are now invalidated on release.
"""

from __future__ import annotations

import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=3, deadline=None)
@given(n_batches=st.sampled_from([1, 2]))
def test_iter_training_batches_cycles_exhausted_streaming_corpus(n_batches: int) -> None:
    """An exhausted streaming dataloader must be reset and re-iterated, not StopIteration."""
    from types import SimpleNamespace

    from llm.training.core.engine import TrainingEngine

    class _Dataset:
        def __init__(self, n_items: int) -> None:
            self.n_items = n_items
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

        def __iter__(self):
            for i in range(self.n_items):
                yield {"input_ids": torch.tensor([i])}

    class _Loader:
        def __init__(self, dataset: _Dataset) -> None:
            self.dataset = dataset

        def __iter__(self):
            return iter(self.dataset)

    dataset = _Dataset(n_batches)
    engine = TrainingEngine.__new__(TrainingEngine)
    engine.is_streaming = True
    engine.dataloader = _Loader(dataset)
    engine.config = SimpleNamespace(data=SimpleNamespace(steps_per_epoch=4))

    batches = list(engine._iter_training_batches())
    assert len(batches) == 4, f"expected 4 batches, got {len(batches)}"
    assert dataset.reset_calls >= 1, "exhausted corpus must trigger dataset.reset() before re-iterating"


@settings(max_examples=3, deadline=None)
@given(tokens=st.sampled_from([["u", "sually", " done"], ["x", "y"], ["hello", " world"]]))
def test_chat_stream_does_not_drop_prompt_prefix_token(tokens: list[str]) -> None:
    """A first generated token that is a prefix of the prompt must still be streamed."""
    import asyncio
    from types import SimpleNamespace

    import llm.serving.routers.chat as chat
    from llm.serving.schemas import ChatCompletionRequest

    original = (chat.config, chat.inference_semaphore, chat._sync_stream_generate)
    request = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        max_tokens=8,
    )
    prompt = "user: hi\nAssistant: "
    received: list[str] = []
    try:
        chat.config = SimpleNamespace(request_timeout=10.0)  # type: ignore[assignment]
        chat.inference_semaphore = None

        def _stream_gen(**_kw):
            yield from tokens

        chat._sync_stream_generate = _stream_gen  # type: ignore[assignment]

        async def _collect():
            async for chunk in chat._chat_stream_generator(request, prompt, 1.0, 0.0, 0.0, None):
                received.extend([chunk])

        asyncio.run(_collect())
    finally:
        chat.config, chat.inference_semaphore, chat._sync_stream_generate = original

    import json

    contents: list[str] = []
    for chunk in received:
        if not chunk.startswith("data: "):
            continue
        payload = chunk[len("data: ") :].strip()
        if payload == "[DONE]":
            continue
        body = json.loads(payload)
        for choice in body.get("choices", []):
            delta = choice.get("delta", {})
            if delta.get("content") is not None:
                contents.append(delta["content"])
    assert contents == tokens, f"streamed content chunks {contents!r} != expected {tokens!r}"


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(kind=st.sampled_from(["non_object", "empty"]))
def test_sft_dataset_warns_when_every_row_skipped(kind: str, tmp_path_factory, caplog) -> None:
    """A JSONL file with no usable rows must warn, not fail silently downstream."""
    import logging

    from llm.data.datasets.sft import SFTDataset
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tmp_path = tmp_path_factory.mktemp("sft")
    path = tmp_path / "data.jsonl"
    if kind == "non_object":
        path.write_text("42\n[1, 2, 3]\n", encoding="utf-8")
    else:
        path.write_text("", encoding="utf-8")

    tokenizer = SimpleCharacterTokenizer(["abc"])
    with caplog.at_level(logging.WARNING):
        dataset = SFTDataset(path, tokenizer, max_seq_len=8)
    assert len(dataset) == 0
    assert "Parsed 0 usable" in caplog.text, "empty/whitespace corpus must warn about every row skipped"


@settings(max_examples=4, deadline=None)
@given(request_id=st.sampled_from(["r1", "r2", "stream-a"]))
def test_scheduler_get_sequence_takes_internal_lock(request_id: str) -> None:
    """Scheduler accessors must serialize on the internal lock."""
    import threading

    from llm.serving.scheduler import Scheduler
    from llm.serving.schemas import Sequence

    scheduler = Scheduler(max_batch_size=2, max_waiting=8)
    seq = Sequence(request_id=request_id, prompt="hi", input_ids=[1], max_new_tokens=2)
    scheduler.add_sequence(seq)

    # Holding the lock on another thread must block get_sequence; a lock-less
    # read would return immediately.
    started = threading.Event()
    release = threading.Event()

    def _hold():
        with scheduler._lock:
            started.set()
            release.wait(timeout=2.0)

    holder = threading.Thread(target=_hold)
    holder.start()
    started.wait(timeout=2.0)
    result: list[object] = []

    def _read() -> None:
        result.append(scheduler.get_sequence(request_id))

    reader = threading.Thread(target=_read)
    reader.start()
    reader.join(timeout=0.2)
    blocked = reader.is_alive()
    release.set()
    holder.join(timeout=2.0)
    reader.join(timeout=2.0)
    assert blocked, "get_sequence did not wait on the scheduler's internal lock"


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(prompt=st.sampled_from(["abc", "hello"]))
def test_kv_slot_release_invalidates_prefix_cache(prompt: str, tiny_model, device) -> None:
    """Releasing a KV slot must invalidate the prefix-cache entry that named it."""
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.schemas import GenerationRequest

    class _Tok:
        eos_token_id = 99
        pad_token_id = 0

        def encode(self, text: str) -> list[int]:
            return list(range(1, len(text) + 1))

        def decode(self, ids) -> str:
            return " ".join(map(str, ids))

    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=_Tok(),
        device=str(device),
        max_batch_size=2,
        enable_prefix_cache=True,
    )
    req = GenerationRequest(prompt=prompt, max_new_tokens=2, temperature=0)
    req.request_id = "p1"
    engine.add_request(req)
    for _ in range(5):
        engine.step()
        seq = engine.scheduler.get_sequence("p1")
        if seq is not None and seq.is_finished():
            break
    assert engine.slot_allocator.get_slot("p1") == -1, "request should have released its slot"
    cached = engine.prefix_cache.get(req_input_ids := list(range(1, len(prompt) + 1)))
    assert cached is None, f"prefix cache still resolves after slot release: {cached} (tokens {req_input_ids})"
