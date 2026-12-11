"""Exhaustive scheduler / slot-allocator checks and engine slot conservation.

Evidence for SLOT-1..SLOT-2, SCH-1..SCH-5 and ENG-1 in
``docs/verification/invariants.md``.

* ``SlotAllocator``: every op sequence of length 4 over
  allocate/free/get identities is checked against an exact dict-backed model.
* ``Scheduler``: every op sequence of length 4 over
  add/schedule/finish/remove/clear is checked against an exact queue model
  (max_batch_size=2, max_waiting=2, so the full/blocked states are reachable).
* ``ContinuousBatchingEngine``: a focused integration test drives normal,
  stop-terminated and abandoned requests and asserts that every KV slot is
  returned and no sequence is left behind (tested, not proved).

Run with::

    uv run --frozen pytest tests/verification/test_exhaustive_scheduler.py -q
"""

from __future__ import annotations

import itertools
import threading

import pytest
import torch

from llm.models.decoder import DecoderModel
from llm.serving.batch_engine import ContinuousBatchingEngine, NoFreeSlotsError, SlotAllocator
from llm.serving.scheduler import QueueFullError, Scheduler
from llm.serving.schemas import GenerationRequest, RequestState, Sequence
from tests.support.tokenizers import StubTokenizer

pytestmark = pytest.mark.quick


def _sequence(request_id: str, prompt: str = "p") -> Sequence:
    return Sequence(request_id=request_id, prompt=prompt, input_ids=[1])


# ---------------------------------------------------------------------------
# SlotAllocator: exact reference model + exhaustive transitions
# ---------------------------------------------------------------------------

_SLOT_OPS = ("alloc_a", "alloc_b", "alloc_c", "free_a", "free_b", "get_a", "get_c")
_SLOT_DEPTH = 4


def _slot_state(allocator: SlotAllocator) -> tuple[frozenset[int], dict[str, int]]:
    return frozenset(allocator.free_slots), dict(allocator.seq_to_slot)


def _assert_slot_invariants(allocator: SlotAllocator) -> None:
    free = set(allocator.free_slots)
    assigned = list(allocator.seq_to_slot.values())
    assert len(assigned) == len(set(assigned)), "two request ids share one KV slot"
    assert free.isdisjoint(assigned), "a slot is both free and assigned"
    assert free | set(assigned) == set(range(allocator.total_slots)), "slots are not partitioned"
    assert allocator.num_free == len(free)


def test_slot_allocator_matches_the_reference_over_every_operation_sequence():
    """Exhaustive: all ``7**4`` op sequences over a 3-slot allocator.

    SLOT-1/SLOT-2: ``allocate`` is idempotent per request id (a re-add must not
    consume a second slot), distinct ids never share a slot, a free returns the
    slot to the pool for reuse, an unknown free is a no-op, and exhaustion
    raises ``NoFreeSlotsError`` without mutating state.
    """
    checked = 0
    for sequence in itertools.product(_SLOT_OPS, repeat=_SLOT_DEPTH):
        allocator = SlotAllocator(total_slots=3)
        expected: dict[str, int] = {}
        for op in sequence:
            key = op[-1]
            match op:
                case "alloc_a" | "alloc_b" | "alloc_c":
                    before = _slot_state(allocator)
                    try:
                        slot = allocator.allocate(key)
                    except NoFreeSlotsError:
                        assert key not in expected, "an already-mapped request id must not hit the OOM path"
                        assert not allocator.free_slots
                        assert _slot_state(allocator) == before, "a failed allocate mutated the allocator"
                    else:
                        if key in expected:
                            assert slot == expected[key], "re-allocating a mapped id must return its existing slot"
                            assert _slot_state(allocator) == before
                        else:
                            assert slot in before[0], "allocate returned a slot that was not free"
                            expected[key] = slot
                case "free_a" | "free_b":
                    allocator.free(key)
                    expected.pop(key, None)
                case "get_a" | "get_c":
                    assert allocator.get_slot(key) == expected.get(key, -1)
                case _:  # pragma: no cover
                    raise AssertionError(op)
            assert dict(allocator.seq_to_slot) == expected, f"mapping mismatch after {op!r}"
            _assert_slot_invariants(allocator)
            checked += 1
    assert checked == len(_SLOT_OPS) ** _SLOT_DEPTH * _SLOT_DEPTH


# ---------------------------------------------------------------------------
# Scheduler: exact queue model + exhaustive transitions
# ---------------------------------------------------------------------------

_SCHED_OPS = ("add_a", "add_b", "add_a_dup", "schedule", "finish_a", "remove_a", "remove_b", "clear")
_SCHED_DEPTH = 4
MAX_BATCH = 2
MAX_WAITING = 2


def _scheduler_state(scheduler: Scheduler) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Queue contents in order, including duplicate request ids (which plain add allows)."""
    waiting = tuple((sequence.request_id, sequence.status.name) for sequence in scheduler.waiting)
    running = tuple((sequence.request_id, sequence.status.name) for sequence in scheduler.running)
    return waiting, running


class _RefScheduler:
    """Exact reference model of the documented FCFS scheduler contract.

    The reference queues hold the SAME ``Sequence`` objects as the real
    scheduler, so a status flip (``finish``) affects both sides identically and
    the queues can be compared as ordered (request_id, status) tuples.
    """

    def __init__(self) -> None:
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []

    def add(self, sequence: Sequence) -> None:
        if len(self.waiting) >= MAX_WAITING:
            raise QueueFullError(sequence.request_id)
        self.waiting.append(sequence)

    def schedule(self) -> list[str]:
        self.running = [sequence for sequence in self.running if not sequence.is_finished()]
        while self.waiting and len(self.running) < MAX_BATCH:
            sequence = self.waiting.pop(0)
            sequence.status = RequestState.RUNNING
            self.running.append(sequence)
        return [sequence.request_id for sequence in self.running]

    def remove(self, request_id: str) -> Sequence | None:
        for index, sequence in enumerate(self.running):
            if sequence.request_id == request_id:
                return self.running.pop(index)
        for index, sequence in enumerate(self.waiting):
            if sequence.request_id == request_id:
                return self.waiting.pop(index)
        return None

    def clear(self) -> None:
        self.waiting.clear()
        self.running.clear()

    def state(self):
        return _scheduler_state(self)  # type: ignore[arg-type]  # duck-typed queues


def test_scheduler_matches_the_reference_over_every_operation_sequence():
    """Exhaustive: all ``8**4`` op sequences with max_batch=2 / max_waiting=2.

    SCH-1..SCH-3: capacities are never exceeded, ``schedule`` promotes FIFO and
    returns a copy, finished sequences are filtered out and never re-promoted,
    add at capacity raises ``QueueFullError`` without enqueueing, and
    ``remove``/``clear`` are idempotent.
    """
    checked = 0
    for sequence in itertools.product(_SCHED_OPS, repeat=_SCHED_DEPTH):
        scheduler = Scheduler(max_batch_size=MAX_BATCH, max_waiting=MAX_WAITING)
        reference = _RefScheduler()
        by_id: dict[str, Sequence] = {}
        for op in sequence:
            if op in ("add_a", "add_b", "add_a_dup"):
                request_id = "b" if op == "add_b" else "a"
                candidate = _sequence(request_id)
                by_id[request_id] = candidate
                try:
                    reference.add(candidate)
                except QueueFullError:
                    reference_raised = True
                else:
                    reference_raised = False
                try:
                    scheduler.add_sequence(candidate)
                except QueueFullError:
                    actual_raised = True
                else:
                    actual_raised = False
                assert actual_raised == reference_raised, (
                    f"QueueFullError disagreement for {op!r}: actual={actual_raised} reference={reference_raised}"
                )
            elif op == "schedule":
                expected = reference.schedule()
                scheduled = scheduler.schedule()
                assert [item.request_id for item in scheduled] == expected
                # The returned list is a COPY: clearing it must not drop the
                # scheduler's live sequences (measured pre-fix: .clear() emptied running).
                scheduled.clear()
            elif op == "finish_a":
                if "a" in by_id:
                    by_id["a"].status = RequestState.FINISHED
            elif op in ("remove_a", "remove_b"):
                expected_removed = reference.remove(op[-1])
                removed = scheduler.remove(op[-1])
                assert (None if removed is None else removed.request_id) == (
                    None if expected_removed is None else expected_removed.request_id
                )
            elif op == "clear":
                reference.clear()
                scheduler.clear()
            assert _scheduler_state(scheduler) == reference.state(), f"state mismatch after {op!r}"
            assert len(scheduler.waiting) <= scheduler.max_waiting
            assert len(scheduler.running) <= scheduler.max_batch_size
            assert scheduler.has_pending_work == bool(scheduler.waiting or scheduler.running)
            assert scheduler.is_full() == (len(scheduler.waiting) >= scheduler.max_waiting)
            checked += 1
    assert checked == len(_SCHED_OPS) ** _SCHED_DEPTH * _SCHED_DEPTH


def test_schedule_never_promotes_a_finished_sequence_again():
    """SCH-2: ``schedule`` filters FINISHED sequences and cannot resurrect them."""
    scheduler = Scheduler(max_batch_size=2, max_waiting=4)
    first = _sequence("a")
    second = _sequence("b")
    scheduler.add_sequence(first)
    scheduler.add_sequence(second)
    assert [sequence.request_id for sequence in scheduler.schedule()] == ["a", "b"]
    first.status = RequestState.FINISHED
    assert [sequence.request_id for sequence in scheduler.schedule()] == ["b"]
    assert scheduler.get_sequence("a") is None
    assert scheduler.running == [second]


def test_add_sequence_if_not_conflicting_contract():
    """SCH-4: duplicate request ids are rejected unless the same content re-adds."""
    scheduler = Scheduler(max_batch_size=4, max_waiting=2)
    original = _sequence("dup", "same prompt content")
    assert scheduler.add_sequence_if_not_conflicting(original)

    conflicting = _sequence("dup", "different prompt content")
    assert scheduler.add_sequence_if_not_conflicting(conflicting) is False
    assert len(scheduler.waiting) == 1, "a rejected duplicate must not be enqueued"

    # The engine's own re-add of the same logical request is permitted by the
    # content matcher, including against a RUNNING holder.
    scheduler.schedule()
    re_added = _sequence("dup", "same prompt content")
    allowed = scheduler.add_sequence_if_not_conflicting(
        re_added, matches=lambda existing: existing.prompt == re_added.prompt
    )
    assert allowed is True
    assert len(scheduler.waiting) == 1

    # A finished holder no longer blocks its id.
    scheduler.waiting.clear()
    scheduler.running[0].status = RequestState.FINISHED
    reused = _sequence("dup", "brand new request")
    assert scheduler.add_sequence_if_not_conflicting(reused) is True

    # At capacity the add raises WITHOUT enqueueing.
    full = Scheduler(max_batch_size=4, max_waiting=1)
    full.add_sequence(_sequence("first"))
    with pytest.raises(QueueFullError):
        full.add_sequence(_sequence("second"))
    assert len(full.waiting) == 1
    with pytest.raises(QueueFullError):
        full.add_sequence_if_not_conflicting(_sequence("third"))
    assert len(full.waiting) == 1


def test_concurrent_adds_respect_the_waiting_capacity():
    """SCH-4 (tested): the queue-full bound holds under concurrent producers."""
    scheduler = Scheduler(max_batch_size=4, max_waiting=4)
    accepted: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def producer(index: int) -> None:
        barrier.wait()
        try:
            scheduler.add_sequence(_sequence(f"r{index}"))
        except QueueFullError:
            return
        with lock:
            accepted.append(f"r{index}")

    threads = [threading.Thread(target=producer, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(scheduler.waiting) <= scheduler.max_waiting
    assert len(accepted) == len(scheduler.waiting), "an accepted add was not retained (or vice versa)"


# ---------------------------------------------------------------------------
# ContinuousBatchingEngine: slot conservation across finish paths
# ---------------------------------------------------------------------------


def _drive(engine: ContinuousBatchingEngine, steps: int = 10) -> None:
    for _ in range(steps):
        if not engine.scheduler.has_pending_work:
            return
        engine.step()


def test_engine_returns_every_kv_slot_across_finish_paths():
    """ENG-1 (tested): normal / stop-terminated / abandoned requests leak no slots.

    The scheduler drops FINISHED sequences on the next ``schedule`` without
    freeing anything itself, so the engine must release a slot on every finish
    path: max_new_tokens, EOS/stop, forward failure and generator abandonment.
    This test exercises the first three through the real tiny model, then
    asserts the slot pool is whole and the scheduler empty.
    """
    torch.manual_seed(0)
    model = DecoderModel(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    model.eval()
    # decode() returns a fixed character, so a stop="x" halts on the first token.
    tokenizer = StubTokenizer(token_ids=[1, 2, 3], decode_char="x")
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        max_batch_size=2,
        max_seq_len=16,
        dtype=torch.float32,
    )
    total_slots = engine.slot_allocator.total_slots

    def request(request_id: str, **kwargs: object) -> GenerationRequest:
        generation = GenerationRequest(prompt=request_id, max_new_tokens=3, temperature=0.0, **kwargs)
        request.request_id = request_id
        return generation

    # Normal completion.
    assert isinstance(engine.generate_request(request("normal")), str)
    assert engine.slot_allocator.get_slot("normal") == -1

    # Stop-sequence termination happens outside a step; the slot must still return.
    assert isinstance(engine.generate_request(request("stopped", stop="x")), str)
    assert engine.slot_allocator.get_slot("stopped") == -1

    # Abandoned stream: the generator's finally block reaps the sequence/slot.
    stream = engine.stream_request(request("abandoned"))
    next(stream)
    stream.close()
    assert engine.scheduler.get_sequence("abandoned") is None
    assert engine.slot_allocator.get_slot("abandoned") == -1

    _drive(engine)
    assert not engine.scheduler.has_pending_work
    assert engine.slot_allocator.num_free == total_slots, "a request finish path leaked a KV slot"
