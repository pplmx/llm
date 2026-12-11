"""Exhaustive state-space checks for the paged-attention block allocator/manager.

Evidence for BA-1..BA-5 and BM-1..BM-6 in ``docs/verification/invariants.md``.

Both checkers enumerate every operation sequence of length ``DEPTH`` over a
declared alphabet from the initial state, compare the implementation against an
independently written reference model, and re-assert the structural invariants
after every transition (including the failing ones). Runtime is bounded by the
alphabet size, not by the number of physical blocks: ``num_blocks`` stays tiny
so the whole reachable graph is explored quickly.

The reference models are written from the documented contract, not transcribed
from the implementation:

* ``BlockAllocator``: a free deque, a ``{block: ref_count}`` map and a
  ``{block: pin_count}`` map. A pin keeps a block out of the free list without
  counting as a sequence reference.
* ``BlockManager``: one such allocator per layer, plus
  ``{seq_id: (block_table, num_tokens)}``. A failed operation must leave the
  whole manager unchanged (all-or-nothing OOM / validation handling).

Run with::

    uv run --frozen pytest tests/verification/test_exhaustive_block_allocator.py -q
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable

import pytest

from llm.core.paged_attention.block_allocator import BlockAllocator
from llm.core.paged_attention.block_manager import BlockManager

pytestmark = pytest.mark.quick

SCAN_DEPTH = 4
MANAGER_DEPTH = 3
MANAGER_LAYERS = 2
MANAGER_BLOCKS = 3
MANAGER_BLOCK_SIZE = 2


def _blocks_needed(num_tokens: int, block_size: int) -> int:
    return 0 if num_tokens <= 0 else (num_tokens + block_size - 1) // block_size


def _validate_integer(block: int, num_blocks: int) -> int:
    assert 0 <= block < num_blocks
    return block


# ---------------------------------------------------------------------------
# BlockAllocator: independent reference model + exhaustive transitions
# ---------------------------------------------------------------------------

AllocatorState = tuple[tuple[int, ...], dict[int, int], dict[int, int]]

_ALLOCATOR_OPS = (
    "allocate",
    "allocate_n2",
    "free0",
    "free1",
    "fork0",
    "fork1",
    "pin0",
    "unpin0",
    "cow0",
    "cow1",
    "reset",
)


def _allocator_state(alloc: BlockAllocator) -> AllocatorState:
    return tuple(alloc.free_blocks), dict(alloc.ref_counts), dict(alloc.pin_counts)


def _ref_allocate(free: tuple[int, ...], refs: dict[int, int], _pins: dict[int, int]):
    """Spec: pop the left-most free block, ref_count 1; RuntimeError when empty."""
    if not free:
        return None
    block = free[0]
    new_refs = dict(refs)
    new_refs[block] = 1
    return block, free[1:], new_refs


def _ref_allocate_n(free: tuple[int, ...], refs: dict[int, int], _pins: dict[int, int], n: int):
    """Spec: all-or-nothing; RuntimeError when fewer than ``n`` blocks are free."""
    if len(free) < n:
        return None
    new_refs = dict(refs)
    for block in free[:n]:
        new_refs[block] = 1
    return list(free[:n]), free[n:], new_refs


def _ref_free(free: tuple[int, ...], refs: dict[int, int], pins: dict[int, int], block: int):
    """Spec: decrement; return to the free list at zero only when unpinned."""
    if block not in refs:
        return None
    new_refs = dict(refs)
    count = new_refs[block] - 1
    if count == 0:
        del new_refs[block]
        return (free if block in pins else (*free, block)), new_refs
    new_refs[block] = count
    return free, new_refs


def _ref_fork(free: tuple[int, ...], refs: dict[int, int], pins: dict[int, int], block: int):
    """Spec: ref_count += 1; ValueError unless referenced or pinned."""
    if block not in refs and block not in pins:
        return None
    new_refs = dict(refs)
    new_refs[block] = new_refs.get(block, 0) + 1
    return free, new_refs


def _ref_pin(free: tuple[int, ...], refs: dict[int, int], pins: dict[int, int], block: int):
    """Spec: pin_count += 1; ValueError unless referenced or pinned."""
    if block not in refs and block not in pins:
        return None
    new_pins = dict(pins)
    new_pins[block] = new_pins.get(block, 0) + 1
    return free, new_pins


def _ref_unpin(free: tuple[int, ...], refs: dict[int, int], pins: dict[int, int], block: int):
    """Spec: pin_count -= 1; released to the free list when no reference remains."""
    count = pins.get(block, 0)
    if count == 0:
        return None
    new_pins = dict(pins)
    if count > 1:
        new_pins[block] = count - 1
        return free, new_pins
    del new_pins[block]
    if refs.get(block, 0) == 0:
        return (*free, block), new_pins
    return free, new_pins


def _ref_cow(free: tuple[int, ...], refs: dict[int, int], pins: dict[int, int], block: int):
    """Spec: shared (ref_count > 1) -> allocate + decrement; else same id."""
    if refs.get(block, 0) <= 1:
        return block, free, refs
    if not free:
        return None
    new_block = free[0]
    rest = free[1:]
    new_refs = dict(refs)
    new_refs[block] -= 1
    if new_refs[block] == 0:
        del new_refs[block]
        if block not in pins:
            rest = (*rest, block)
    new_refs[new_block] = 1
    return new_block, rest, new_refs


def _apply_allocator_op(alloc: BlockAllocator, op: str) -> tuple[str, object]:
    """Run one op, returning ``("ok", result)`` or ``("err", exception_type)``."""
    try:
        match op:
            case "allocate":
                return "ok", alloc.allocate()
            case "allocate_n2":
                return "ok", alloc.allocate_n(2)
            case "free0" | "free1":
                alloc.free(int(op[-1]))
            case "fork0" | "fork1":
                return "ok", alloc.fork(int(op[-1]))
            case "pin0":
                alloc.pin(0)
            case "unpin0":
                alloc.unpin(0)
            case "cow0" | "cow1":
                return "ok", alloc.copy_on_write(int(op[-1]))
            case "reset":
                alloc.reset()
            case _:  # pragma: no cover - alphabet is closed
                raise AssertionError(op)
        return "ok", None
    except (ValueError, RuntimeError) as exc:
        return "err", type(exc)


def _expected_allocator_op(state: AllocatorState, op: str, num_blocks: int) -> tuple[str, object, AllocatorState]:
    free, refs, pins = state
    match op:
        case "allocate":
            result = _ref_allocate(free, refs, pins)
            if result is None:
                return "err", RuntimeError, state
            block, free, refs = result
            return "ok", block, (free, refs, pins)
        case "allocate_n2":
            result = _ref_allocate_n(free, refs, pins, 2)
            if result is None:
                return "err", RuntimeError, state
            blocks, free, refs = result
            return "ok", blocks, (free, refs, pins)
        case "free0" | "free1":
            result = _ref_free(free, refs, pins, int(op[-1]))
            if result is None:
                return "err", ValueError, state
            free, refs = result
            return "ok", None, (free, refs, pins)
        case "fork0" | "fork1":
            result = _ref_fork(free, refs, pins, int(op[-1]))
            if result is None:
                return "err", ValueError, state
            free, refs = result
            return "ok", int(op[-1]), (free, refs, pins)
        case "pin0":
            result = _ref_pin(free, refs, pins, 0)
            if result is None:
                return "err", ValueError, state
            free, pins = result
            return "ok", None, (free, refs, pins)
        case "unpin0":
            result = _ref_unpin(free, refs, pins, 0)
            if result is None:
                return "err", ValueError, state
            free, pins = result
            return "ok", None, (free, refs, pins)
        case "cow0" | "cow1":
            result = _ref_cow(free, refs, pins, int(op[-1]))
            if result is None:
                return "err", RuntimeError, state
            block, free, refs = result
            return "ok", block, (free, refs, pins)
        case "reset":
            return "ok", None, (tuple(range(num_blocks)), {}, {})
        case _:  # pragma: no cover
            raise AssertionError(op)


def _assert_allocator_invariants(alloc: BlockAllocator) -> None:
    free = list(alloc.free_blocks)
    assert len(free) == len(set(free)), "free list contains a duplicate block id"
    assert set(free).isdisjoint(alloc.ref_counts), "a block is both free and referenced"
    assert set(free).isdisjoint(alloc.pin_counts), "a block is both free and pinned"
    assert set(free) | set(alloc.ref_counts) | set(alloc.pin_counts) == set(range(alloc.num_blocks)), (
        "blocks are not partitioned into free / referenced / pinned"
    )
    assert all(count >= 1 for count in alloc.ref_counts.values()), "ref_count below 1 while referenced"
    assert all(count >= 1 for count in alloc.pin_counts.values()), "pin_count below 1 while pinned"
    assert alloc.num_free_blocks == len(free)
    assert alloc.num_allocated_blocks == alloc.num_blocks - len(free)


def test_block_allocator_matches_the_reference_over_every_operation_sequence():
    """Exhaustive: every op sequence up to ``SCAN_DEPTH`` from the initial state.

    BA-1..BA-4 in the report. The reference model is independent of the
    implementation; exact state equality (including FIFO free-list order) is
    asserted after each transition, so the checker proves operation semantics,
    not just invariants.
    """
    checked = 0
    for seq in itertools.product(_ALLOCATOR_OPS, repeat=SCAN_DEPTH):
        alloc = BlockAllocator(2)
        state: AllocatorState = ((0, 1), {}, {})
        for op in seq:
            before = _allocator_state(alloc)
            outcome, result = _apply_allocator_op(alloc, op)
            expected_outcome, expected_result, expected_state = _expected_allocator_op(state, op, 2)
            assert outcome == expected_outcome, f"outcome mismatch for {op!r}: {outcome} vs {expected_outcome}"
            if outcome == "err":
                assert result is expected_result, f"wrong exception type for {op!r}: {result}"
                assert _allocator_state(alloc) == before, f"failed {op!r} mutated the allocator"
            else:
                assert result == expected_result, f"return value mismatch for {op!r}: {result!r}"
                assert _allocator_state(alloc) == expected_state, f"state mismatch after {op!r}"
            state = expected_state
            _assert_allocator_invariants(alloc)
            checked += 1
    assert checked == len(_ALLOCATOR_OPS) ** SCAN_DEPTH * SCAN_DEPTH


def test_block_allocator_pin_cycle_keeps_blocks_allocated_without_sharing():
    """Directed pin/unpin contract, complementing the bounded exhaustive scan.

    A pin keeps a block allocated after its last sequence reference is gone,
    does NOT make the block look shared (so the owner does not COW just because
    a prefix entry exists), and is released exactly once per pin.
    """
    alloc = BlockAllocator(4)
    first = alloc.allocate()
    second = alloc.allocate()
    third = alloc.allocate()
    assert alloc.fork(first) == first
    alloc.pin(first)
    assert alloc.get_pin_count(first) == 1
    assert alloc.is_shared(first), "forked block is shared on sequence references"
    fresh = alloc.copy_on_write(first)
    assert fresh not in (first, second, third)
    assert alloc.get_ref_count(first) == 1
    alloc.free(first)
    assert first not in alloc.free_blocks, "a pinned block must not return to the free list at ref_count 0"
    assert alloc.get_pin_count(first) == 1
    alloc.unpin(first)
    assert first in alloc.free_blocks
    for block in (second, third, fresh):
        alloc.free(block)
    assert alloc.num_free_blocks == 4
    assert alloc.allocate() == first, "the free list is FIFO: the first freed block is reused first"

    # A pinned-but-unreferenced block is still allocatable-for-fork and is not
    # "shared" until a real reference coexists with another.
    lone = BlockAllocator(2)
    block = lone.allocate()
    lone.pin(block)
    lone.free(block)
    assert not lone.is_shared(block)
    assert lone.fork(block) == block
    assert not lone.is_shared(block)
    lone.unpin(block)
    assert block not in lone.free_blocks, "one sequence reference remains after unpin"
    lone.free(block)
    assert block in lone.free_blocks
    _assert_allocator_invariants(alloc)
    _assert_allocator_invariants(lone)

    with pytest.raises(ValueError, match="not allocated"):
        alloc.pin(99)
    with pytest.raises(ValueError, match="not pinned"):
        alloc.unpin(99)


# ---------------------------------------------------------------------------
# BlockManager: independent reference model + exhaustive transitions
# ---------------------------------------------------------------------------


class _RefManager:
    """Reference implementation of the documented BlockManager contract.

    Per layer: a free list (FIFO, like ``deque.popleft``), ref counts and pin
    counts. Sequences map to ``(block_table, num_tokens)``. Every operation is
    all-or-nothing: it validates before mutating, so a raised exception means
    the state is unchanged.
    """

    def __init__(self, num_blocks: int, block_size: int, num_layers: int) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.free: list[list[int]] = [list(range(num_blocks)) for _ in range(num_layers)]
        self.refs: list[dict[int, int]] = [{} for _ in range(num_layers)]
        self.pins: list[dict[int, int]] = [{} for _ in range(num_layers)]
        self.seqs: dict[int, tuple[list[int], int]] = {}

    def canonical(self) -> tuple:
        layers = tuple(
            (tuple(self.free[i]), tuple(sorted(self.refs[i].items())), tuple(sorted(self.pins[i].items())))
            for i in range(self.num_layers)
        )
        seqs = tuple(sorted((sid, tuple(table), num_tokens) for sid, (table, num_tokens) in self.seqs.items()))
        return layers, seqs

    def _take(self, layer: int, n: int) -> list[int]:
        blocks = self.free[layer][:n]
        self.free[layer] = self.free[layer][n:]
        for block in blocks:
            self.refs[layer][block] = 1
        return blocks

    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        if seq_id in self.seqs:
            raise ValueError(seq_id)
        need = _blocks_needed(num_tokens, self.block_size)
        if any(len(layer_free) < need for layer_free in self.free):
            raise RuntimeError(seq_id)
        table: list[int] = []
        for layer in range(self.num_layers):
            blocks = self._take(layer, need)
            if layer == 0:
                table = blocks
        self.seqs[seq_id] = (table, num_tokens)
        return table

    def extend(self, seq_id: int, num_new_tokens: int) -> list[int]:
        if seq_id not in self.seqs:
            raise ValueError(seq_id)
        table, num_tokens = self.seqs[seq_id]
        new_total = num_tokens + num_new_tokens
        extra = _blocks_needed(new_total, self.block_size) - len(table)
        if extra > 0:
            if any(len(layer_free) < extra for layer_free in self.free):
                raise RuntimeError(seq_id)
            for layer in range(self.num_layers):
                blocks = self._take(layer, extra)
                if layer == 0:
                    table.extend(blocks)
        self.seqs[seq_id] = (table, new_total)
        return table

    def free_sequence(self, seq_id: int) -> None:
        if seq_id not in self.seqs:
            return
        table, _ = self.seqs.pop(seq_id)
        for layer in range(self.num_layers):
            for block in table:
                count = self.refs[layer][block] - 1
                if count == 0:
                    del self.refs[layer][block]
                    if block not in self.pins[layer]:
                        self.free[layer].append(block)
                else:
                    self.refs[layer][block] = count

    def fork_sequence(self, src: int, dst: int) -> list[int]:
        if src not in self.seqs or dst in self.seqs:
            raise ValueError(src)
        table, num_tokens = self.seqs[src]
        for layer in range(self.num_layers):
            for block in table:
                self.refs[layer][block] = self.refs[layer].get(block, 0) + 1
        self.seqs[dst] = (list(table), num_tokens)
        return list(table)

    def cow_block(self, block: int) -> int:
        if self.refs[0].get(block, 0) <= 1:
            if any(self.refs[layer].get(block, 0) > 1 for layer in range(1, self.num_layers)):
                raise RuntimeError(f"layers disagree on sharedness for block {block}")
            return block
        if any(not layer_free for layer_free in self.free):
            raise RuntimeError(block)
        new_ids = []
        for layer in range(self.num_layers):
            new_block = self.free[layer].pop(0)
            self.refs[layer][block] -= 1
            if self.refs[layer][block] == 0:
                del self.refs[layer][block]
                if block not in self.pins[layer]:
                    self.free[layer].append(block)
            self.refs[layer][new_block] = 1
            new_ids.append(new_block)
        if len(set(new_ids)) != 1:
            raise RuntimeError(f"diverged block ids {new_ids}")
        return new_ids[0]

    def stage_prefix(self, seq_id: int, prefix_table: list[int], num_tokens: int) -> list[int]:
        if seq_id in self.seqs:
            raise ValueError(seq_id)
        if not prefix_table:
            raise ValueError("empty prefix")
        if _blocks_needed(num_tokens, self.block_size) > len(prefix_table):
            raise ValueError("prefix too short")
        if len(set(prefix_table)) != len(prefix_table):
            raise ValueError("duplicate prefix block")
        for layer in range(self.num_layers):
            for block in prefix_table:
                if block not in self.refs[layer] and block not in self.pins[layer]:
                    raise ValueError(f"block {block} not allocated")
        for layer in range(self.num_layers):
            for block in prefix_table:
                self.refs[layer][block] = self.refs[layer].get(block, 0) + 1
        self.seqs[seq_id] = (list(prefix_table), num_tokens)
        return list(prefix_table)

    def pin_blocks(self, block_ids: list[int]) -> None:
        for layer in range(self.num_layers):
            for block in block_ids:
                if block not in self.refs[layer] and block not in self.pins[layer]:
                    raise ValueError(f"block {block} not allocated")
        for layer in range(self.num_layers):
            for block in block_ids:
                self.pins[layer][block] = self.pins[layer].get(block, 0) + 1

    def unpin_blocks(self, block_ids: list[int]) -> None:
        for layer in range(self.num_layers):
            for block in block_ids:
                if self.pins[layer].get(block, 0) == 0:
                    raise ValueError(f"block {block} not pinned")
        for layer in range(self.num_layers):
            for block in block_ids:
                count = self.pins[layer][block]
                if count > 1:
                    self.pins[layer][block] = count - 1
                    continue
                del self.pins[layer][block]
                if self.refs[layer].get(block, 0) == 0:
                    self.free[layer].append(block)


def _canonical_manager(mgr: BlockManager) -> tuple:
    layers = tuple(
        (
            tuple(alloc.free_blocks),
            tuple(sorted(alloc.ref_counts.items())),
            tuple(sorted(alloc.pin_counts.items())),
        )
        for alloc in mgr.allocators
    )
    seqs = tuple(sorted((sid, tuple(info.block_table), info.num_tokens) for sid, info in mgr.sequences.items()))
    return layers, seqs


def _assert_manager_invariants(mgr: BlockManager, expected_pins: dict[int, int]) -> None:
    # BM-1: all layers hold the same logical state (free order, refs, pins).
    layer_states = [
        (
            tuple(alloc.free_blocks),
            tuple(sorted(alloc.ref_counts.items())),
            tuple(sorted(alloc.pin_counts.items())),
        )
        for alloc in mgr.allocators
    ]
    assert all(state == layer_states[0] for state in layer_states), f"layer allocators diverged: {layer_states}"
    assert dict(mgr.allocators[0].pin_counts) == expected_pins, "pin counts diverged from the reference model"

    # BA-1/BM-2: partition into free / referenced / pinned; ref-count == table
    # entries plus COW results the caller has not attached yet.
    occurrences: Counter[int] = Counter()
    for info in mgr.sequences.values():
        occurrences.update(info.block_table)
        assert len(info.block_table) == len(set(info.block_table)), "duplicate block in one table"
        assert all(0 <= block < mgr.allocators[0].num_blocks for block in info.block_table), "block id out of range"
    for alloc in mgr.allocators:
        free = list(alloc.free_blocks)
        assert len(free) == len(set(free)), "free list holds a duplicate"
        assert set(free).isdisjoint(alloc.ref_counts), "block both free and referenced"
        assert set(free).isdisjoint(alloc.pin_counts), "block both free and pinned"
        assert set(free) | set(alloc.ref_counts) | set(alloc.pin_counts) == set(range(alloc.num_blocks)), (
            "blocks are not partitioned into free / referenced / pinned"
        )
        assert set(alloc.ref_counts) == set(occurrences), "ref-count keys != referenced blocks"
        assert sum(alloc.ref_counts.values()) == sum(occurrences.values()), "total ref count != number of table entries"
        for block, count in occurrences.items():
            assert alloc.ref_counts[block] == count, f"ref_count[{block}]={alloc.ref_counts[block]} != {count}"
        assert all(count >= 1 for count in alloc.pin_counts.values()), "pin_count below 1 while pinned"

    # BM-3: table capacity bounds every live sequence's token count.
    for sid, info in mgr.sequences.items():
        assert info.num_tokens <= len(info.block_table) * mgr.block_size, f"seq {sid} overflows its blocks"
        assert len(info.block_table) >= _blocks_needed(info.num_tokens, mgr.block_size), (
            f"seq {sid} has fewer blocks than its token count requires"
        )


def _first_table_block(mgr: BlockManager) -> int | None:
    position = _first_table_position(mgr)
    if position is None:
        return None
    seq_id, index = position
    return mgr.sequences[seq_id].block_table[index]


def _first_table_position(mgr: BlockManager) -> tuple[int, int] | None:
    """First (sequence, index) entry in sorted sequence order, matching the scan's choice."""
    for seq_id in sorted(mgr.sequences):
        table = mgr.sequences[seq_id].block_table
        if table:
            return seq_id, 0
    return None


def _first_block_from_canonical(canonical: tuple) -> int | None:
    _layers, seqs = canonical
    for _sid, table, _num_tokens in seqs:
        if table:
            return table[0]
    return None


def _first_position_from_canonical(canonical: tuple) -> tuple[int, int] | None:
    _layers, seqs = canonical
    for sid, table, _num_tokens in seqs:
        if table:
            return sid, 0
    return None


_MANAGER_OPS = (
    "alloc0_1",
    "alloc0_2",
    "alloc1_3",
    "alloc2_0",
    "extend0_1",
    "extend0_3",
    "extend1_2",
    "free0",
    "free1",
    "fork0to1",
    "fork1to2",
    "cow_first",
    "stage2_from0",
    "pin0_table",
    "unpin0_table",
    "reset",
)

_MANAGER_IMPLS: dict[str, Callable[[BlockManager], object]] = {
    "alloc0_1": lambda mgr: mgr.allocate_sequence(0, 1),
    "alloc0_2": lambda mgr: mgr.allocate_sequence(0, 2),
    "alloc1_3": lambda mgr: mgr.allocate_sequence(1, 3),
    "alloc2_0": lambda mgr: mgr.allocate_sequence(2, 0),
    "extend0_1": lambda mgr: mgr.extend_sequence(0, 1),
    "extend0_3": lambda mgr: mgr.extend_sequence(0, 3),
    "extend1_2": lambda mgr: mgr.extend_sequence(1, 2),
    "free0": lambda mgr: mgr.free_sequence(0),
    "free1": lambda mgr: mgr.free_sequence(1),
    "fork0to1": lambda mgr: mgr.fork_sequence(0, 1),
    "fork1to2": lambda mgr: mgr.fork_sequence(1, 2),
    "pin0_table": lambda mgr: mgr.pin_blocks(list(mgr.get_block_table(0))) if 0 in mgr.sequences else None,
    "unpin0_table": lambda mgr: mgr.unpin_blocks(list(mgr.get_block_table(0))) if 0 in mgr.sequences else None,
    "reset": lambda mgr: mgr.reset(),
}


def _expected_manager_op(ref: _RefManager, op: str) -> tuple[str, object]:
    """Apply ``op`` to the reference manager, returning outcome and result."""
    try:
        match op:
            case "alloc0_1" | "alloc0_2" | "alloc1_3" | "alloc2_0":
                seq_id, num_tokens = {
                    "alloc0_1": (0, 1),
                    "alloc0_2": (0, 2),
                    "alloc1_3": (1, 3),
                    "alloc2_0": (2, 0),
                }[op]
                return "ok", ref.allocate(seq_id, num_tokens)
            case "extend0_1" | "extend0_3" | "extend1_2":
                seq_id, extra = {"extend0_1": (0, 1), "extend0_3": (0, 3), "extend1_2": (1, 2)}[op]
                return "ok", ref.extend(seq_id, extra)
            case "free0" | "free1":
                ref.free_sequence(int(op[-1]))
                return "ok", None
            case "fork0to1" | "fork1to2":
                return "ok", ref.fork_sequence(int(op[4]), int(op[-1]))
            case "cow_first":
                position = _first_position_from_canonical(ref.canonical())
                if position is None:
                    return "ok", None
                seq_id, index = position
                block = ref.seqs[seq_id][0][index]
                new_block = ref.cow_block(block)
                if new_block != block:
                    # The caller (``PagedKVCache._copy_on_write_if_shared``)
                    # remaps its table entry to the fresh block after COW.
                    ref.seqs[seq_id][0][index] = new_block
                return "ok", new_block
            case "stage2_from0":
                if 0 not in ref.seqs:
                    raise ValueError("source sequence missing")
                table, num_tokens = ref.seqs[0]
                return "ok", ref.stage_prefix(2, list(table), num_tokens)
            case "pin0_table":
                if 0 in ref.seqs:
                    ref.pin_blocks(list(ref.seqs[0][0]))
                return "ok", None
            case "unpin0_table":
                if 0 in ref.seqs:
                    ref.unpin_blocks(list(ref.seqs[0][0]))
                return "ok", None
            case "reset":
                ref.__init__(ref.num_blocks, ref.block_size, ref.num_layers)
                return "ok", None
            case _:  # pragma: no cover
                raise AssertionError(op)
    except (ValueError, RuntimeError) as exc:
        return "err", type(exc)


def _apply_manager_op(mgr: BlockManager, op: str) -> tuple[str, object]:
    try:
        if op in ("cow_first", "stage2_from0"):
            if op == "cow_first":
                position = _first_table_position(mgr)
                if position is None:
                    return "ok", None
                seq_id, index = position
                block = mgr.sequences[seq_id].block_table[index]
                new_block = mgr.cow_block(block)
                if new_block != block:
                    # Mirror the real caller: remap the table entry to the new
                    # private block, as ``_copy_on_write_if_shared`` does.
                    mgr.get_block_table(seq_id)[index] = new_block
                return "ok", new_block
            prefix_table = list(mgr.get_block_table(0)) if 0 in mgr.sequences else []
            num_tokens = mgr.get_num_tokens(0) if 0 in mgr.sequences else 0
            return "ok", mgr.allocate_sequence_shared_prefix(2, prefix_table, num_tokens)
        return "ok", _MANAGER_IMPLS[op](mgr)
    except (ValueError, RuntimeError) as exc:
        return "err", type(exc)


def _scan_manager(alphabet: tuple[str, ...], depth: int) -> int:
    checked = 0
    for seq in itertools.product(alphabet, repeat=depth):
        mgr = BlockManager(num_blocks=MANAGER_BLOCKS, block_size=MANAGER_BLOCK_SIZE, num_layers=MANAGER_LAYERS)
        ref = _RefManager(MANAGER_BLOCKS, MANAGER_BLOCK_SIZE, MANAGER_LAYERS)
        for op in seq:
            before = _canonical_manager(mgr)
            outcome, result = _apply_manager_op(mgr, op)
            expected_outcome, expected_result = _expected_manager_op(ref, op)
            assert outcome == expected_outcome, f"outcome mismatch for {op!r}: {outcome} vs {expected_outcome}"
            if outcome == "err":
                assert result is expected_result, f"wrong exception type for {op!r}: {result}"
                assert _canonical_manager(mgr) == before, f"failed {op!r} mutated the manager"
            else:
                assert result == expected_result, f"return value mismatch for {op!r}: {result!r} != {expected_result!r}"
                assert _canonical_manager(mgr) == ref.canonical(), f"state mismatch after {op!r}"
            _assert_manager_invariants(mgr, dict(ref.pins[0]))
            checked += 1
    return checked


def test_block_manager_matches_the_reference_over_every_operation_sequence():
    """Exhaustive: every op sequence up to ``MANAGER_DEPTH`` from the initial state.

    Covers BM-1..BM-6 and the manager-side half of BA-1..BA-4: allocation,
    extension across block boundaries, free/reuse, fork ref-counting, COW,
    shared-prefix staging, pin/unpin accounting, duplicate/OOM rejection
    (all-or-nothing), and reset.
    """
    checked = _scan_manager(_MANAGER_OPS, MANAGER_DEPTH)
    assert checked == len(_MANAGER_OPS) ** MANAGER_DEPTH * MANAGER_DEPTH


#: Smaller alphabet that keeps pin/free/COW/stage/extend chained across four
#: operations; the full alphabet at depth 4 explores far too many sequences for
#: the 5s budget, this one reaches the lifecycle states the full depth-3 scan
#: cannot (a block pinned before its last reference is freed and unpinned
#: afterwards).
_LIFECYCLE_OPS = (
    "alloc0_1",
    "alloc1_3",
    "extend0_1",
    "free0",
    "fork0to1",
    "cow_first",
    "pin0_table",
    "unpin0_table",
    "stage2_from0",
    "reset",
)


def test_block_manager_lifecycle_scan_depth_four():
    """Exhaustive: all 10^4 lifecycle sequences, including free/reuse chains."""
    checked = _scan_manager(_LIFECYCLE_OPS, 4)
    assert checked == len(_LIFECYCLE_OPS) ** 4 * 4


def test_block_manager_oom_duplicate_and_bad_prefix_paths_are_atomic():
    """Directed OOM / duplicate-id / bad-prefix cases, asserted all-or-nothing.

    The bounded scans reach OOM states, but this keeps the failure contract
    explicit (the report's BA-3/BM-4 evidence) and covers the multi-layer
    rollback in ``allocate_sequence`` with a full three-block pool.
    """
    mgr = BlockManager(num_blocks=3, block_size=2, num_layers=2)
    mgr.allocate_sequence(0, 3)  # needs 2 blocks per layer
    mgr.allocate_sequence(1, 1)  # needs 1 block per layer -> pool exhausted
    before = _canonical_manager(mgr)

    with pytest.raises(ValueError, match="already exists"):
        mgr.allocate_sequence(0, 1)
    assert _canonical_manager(mgr) == before

    with pytest.raises(RuntimeError):
        mgr.allocate_sequence(2, 1)
    assert _canonical_manager(mgr) == before, "an OOM allocation must roll back every layer"

    with pytest.raises(RuntimeError):
        mgr.extend_sequence(0, 2)  # 5 tokens -> 3 blocks -> OOM
    assert _canonical_manager(mgr) == before, "an OOM extension must leave the table and token count unchanged"

    with pytest.raises(ValueError, match="does not exist"):
        mgr.extend_sequence(9, 1)
    with pytest.raises(ValueError, match="does not exist"):
        mgr.fork_sequence(9, 3)
    with pytest.raises(ValueError, match="non-empty"):
        mgr.allocate_sequence_shared_prefix(3, [], 0)
    with pytest.raises(ValueError, match="duplicates"):
        mgr.allocate_sequence_shared_prefix(3, [0, 0], 1)  # duplicate ids rejected before any fork
    assert _canonical_manager(mgr) == before, "a failed shared-prefix stage must not fork any block"
    _assert_manager_invariants(mgr, expected_pins={})

    # A dangling id in the prefix must be rejected BEFORE the earlier blocks are
    # forked: block 1 is free, block 0 belongs to seq 0.
    mgr = BlockManager(num_blocks=4, block_size=2, num_layers=2)
    mgr.allocate_sequence(0, 1)  # block 0 only; blocks 1..3 stay free
    before = _canonical_manager(mgr)
    with pytest.raises(ValueError, match="not allocated"):
        mgr.allocate_sequence_shared_prefix(1, [0, 1], 1)
    assert _canonical_manager(mgr) == before, (
        "a dangling prefix block must leave every refcount untouched (all-or-nothing fork)"
    )
    _assert_manager_invariants(mgr, expected_pins={})


def test_block_manager_pin_blocks_survive_sequence_free():
    """Freeing the last sequence reference to a pinned block must not recycle it."""
    mgr = BlockManager(num_blocks=2, block_size=2, num_layers=2)
    mgr.allocate_sequence(0, 1)
    table = list(mgr.get_block_table(0))
    mgr.pin_blocks(table)
    assert mgr.allocators[0].get_pin_count(table[0]) == 1
    mgr.free_sequence(0)
    for alloc in mgr.allocators:
        assert alloc.get_ref_count(table[0]) == 0
        assert alloc.get_pin_count(table[0]) == 1
        assert table[0] not in alloc.free_blocks, "a pinned block was recycled while the prefix cache holds it"
    # A replay can still fork it, and releasing the pin frees it afterwards.
    mgr.allocate_sequence_shared_prefix(1, table, 1)
    assert mgr.allocators[0].get_ref_count(table[0]) == 1
    mgr.free_sequence(1)
    mgr.unpin_blocks(table)
    for alloc in mgr.allocators:
        assert table[0] in alloc.free_blocks
    _assert_manager_invariants(mgr, expected_pins={})
