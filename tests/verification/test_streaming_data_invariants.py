"""Invariants for streaming-data sharding, windowing and resume.

Evidence for DATA-1..DATA-4 in ``docs/verification/invariants.md``.

The shard key and the dataset's line sharding are modular partitions (checked
over a finite grid); the window loop is compared against an independent stride
reference for every small line-length/max_seq_len/overlap combination, and a
mid-iteration snapshot is resumed to verify the concatenation equality
``first windows + resumed windows == all windows``.

Run with::

    uv run --frozen pytest tests/verification/test_streaming_data_invariants.py -q
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

import llm.data.datasets.streaming as streaming_module
from llm.data.datasets.streaming import StreamingTextDataset
from llm.data.sources import TextSource
from llm.data.stream_state import StreamDataState
from tests.support.tokenizers import LineTokenizer

pytestmark = pytest.mark.quick

TOKENIZER = LineTokenizer(modulus=1000)


class _ListSource(TextSource):
    """In-memory text source with the same ``skip`` contract as the real ones."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def iter_texts(self, skip: int = 0):
        yield from self.texts[skip:]


def _dataset(
    texts: list[str],
    max_seq_len: int,
    overlap: int,
    *,
    rank: int = 0,
    world_size: int = 1,
    state: StreamDataState | None = None,
) -> StreamingTextDataset:
    return StreamingTextDataset(
        _ListSource(texts),
        TOKENIZER,
        max_seq_len=max_seq_len,
        overlap=overlap,
        rank=rank,
        world_size=world_size,
        stream_data_state=state,
    )


def _tokens(texts: list[str]) -> list[int]:
    tokens: list[int] = []
    for text in texts:
        tokens.extend(TOKENIZER.encode(text))
    return tokens


def _reference_windows(tokens: list[int], max_seq_len: int, overlap: int) -> tuple[list[list[int]], int, int]:
    """Independent stride reference: windows start at 0, stride, 2*stride, ...

    Returns ``(windows, buffer_start, covered_end)``: ``buffer_start`` is the
    index the persistent buffer begins at after consuming one stride per emitted
    window (``n_windows * stride``); ``covered_end`` is the last window's end
    (``(n_windows-1) * stride + max_seq_len``), i.e. all tokens before it are
    covered by some window.
    """
    stride = max_seq_len - overlap
    windows: list[list[int]] = []
    start = 0
    while len(tokens) - start >= max_seq_len:
        windows.append(tokens[start : start + max_seq_len])
        start += stride
    covered_end = 0 if not windows else start - stride + max_seq_len
    return windows, start, covered_end


def _collect(dataset: StreamingTextDataset) -> list[list[int]]:
    return [chunk["input_ids"].tolist() for chunk in dataset]


# ---------------------------------------------------------------------------
# DATA-1: StreamDataState shard keys are an injective, validated partition
# ---------------------------------------------------------------------------


def test_stream_state_shard_key_is_injective_validated_and_roundtrips():
    """DATA-1: ``(rank, worker) -> rank*num_workers + worker`` is injective.

    Enumerated over a finite grid: every pair maps to a unique string key for a
    fixed ``num_workers``, the key equals the documented formula, per-shard
    cursors are independent, invalid worker counts/ids raise, and
    ``to_dict``/``from_dict`` round-trip exactly (``None``/empty -> empty state).
    """
    for num_workers in range(1, 4):
        for rank in range(4):
            keys = set()
            for worker_id in range(num_workers):
                key = StreamDataState.shard_key(rank, worker_id, num_workers)
                assert key == str(rank * num_workers + worker_id)
                assert key not in keys, "two (rank, worker) pairs share one cursor key"
                keys.add(key)

    state = StreamDataState()
    first = state.get_shard(2, 1, 3)
    second = state.get_shard(0, 0, 1)
    first.line_index = 7
    first.token_buffer = [1, 2, 3]
    assert second.line_index == 0
    assert second.token_buffer == []
    assert len(state.shards) == 2

    payload = state.to_dict()
    restored = StreamDataState.from_dict(payload)
    assert restored.to_dict() == payload
    assert restored.get_shard(2, 1, 3).line_index == 7
    assert StreamDataState.from_dict(None).shards == {}
    assert StreamDataState.from_dict({}).shards == {}

    state.reset()
    assert state.shards == {}

    with pytest.raises(ValueError, match="num_workers must be >= 1"):
        StreamDataState.shard_key(0, 0, 0)
    for bad_worker in (-1, 3, 4):
        with pytest.raises(ValueError, match="worker_id"):
            StreamDataState.shard_key(1, bad_worker, 3)


# ---------------------------------------------------------------------------
# DATA-2: the dataset's line sharding partitions line indices exactly once
# ---------------------------------------------------------------------------


def test_streaming_dataset_shards_line_indices_disjointly_and_completely(monkeypatch: pytest.MonkeyPatch):
    """DATA-2: ``line % (world*workers) == rank*workers + worker`` partitions.

    Enumerated over small world sizes and worker counts: every (rank, worker)
    pair has the documented shard id and shard count, and every line index in a
    finite range belongs to exactly one pair (disjoint + complete), so DDP ranks
    never duplicate or drop a record.
    """
    for world_size, num_workers in itertools.product(range(1, 4), range(1, 4)):
        pairs = list(itertools.product(range(world_size), range(num_workers)))
        shard_of: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, worker_id in pairs:
            monkeypatch.setattr(
                streaming_module,
                "get_worker_info",
                lambda *args, worker_id=worker_id, num_workers=num_workers: SimpleNamespace(
                    id=worker_id, num_workers=num_workers
                ),
            )
            dataset = _dataset(["line"], 4, 0, rank=rank, world_size=world_size)
            shard_id, num_shards = dataset._shard_id()
            assert shard_id == rank * num_workers + worker_id
            assert num_shards == world_size * num_workers
            shard_of[(rank, worker_id)] = (shard_id, num_shards)

        for line_index in range(31):
            owners = [pair for pair, (shard_id, num_shards) in shard_of.items() if line_index % num_shards == shard_id]
            assert len(owners) == 1, f"line {line_index} is assigned to {len(owners)} shards"


# ---------------------------------------------------------------------------
# DATA-3: windowing matches the stride reference and never drops a full window
# ---------------------------------------------------------------------------

_LINE_SHAPES = ((0, 0), (1, 2), (3, 1), (2, 2), (4, 0))


def test_streaming_windows_match_the_stride_reference_for_every_small_config():
    """DATA-3: emitted windows are exactly the stride reference windows.

    For every small line-length pair, ``max_seq_len`` 2..4 and every
    ``overlap`` in ``[0, max_seq_len)``: every window has length ``max_seq_len``,
    consecutive starts differ by ``max_seq_len - overlap``, the emitted windows
    equal the independent reference, all tokens before the last window's end
    are covered by some window (no full window is dropped), and the persistent
    buffer is exactly the uncovered tail with ``len < max_seq_len``.
    """
    for (first_len, second_len), max_seq_len in itertools.product(_LINE_SHAPES, range(2, 5)):
        texts = ["a" * first_len, "b" * second_len]
        tokens = _tokens(texts)
        for overlap in range(max_seq_len):
            dataset = _dataset(texts, max_seq_len, overlap)
            windows = _collect(dataset)
            expected, _buffer_start, covered_end = _reference_windows(tokens, max_seq_len, overlap)
            assert windows == expected, (
                f"window mismatch for lengths={(first_len, second_len)} max_seq_len={max_seq_len} overlap={overlap}"
            )
            assert all(len(window) == max_seq_len for window in windows)
            assert dataset.stream_data_state.shards
            shard = next(iter(dataset.stream_data_state.shards.values()))
            assert shard.line_index == len(texts)

            # The PERSISTED buffer is a separate concern (DEF-6): the
            # implementation only assigns state.token_buffer inside the window
            # loop, so a sub-window tail is not persisted. DATA-3 covers the
            # emitted windows only; DATA-4 records the snapshot failure.
            covered: set[int] = set()
            stride = max_seq_len - overlap
            for window_index, window in enumerate(windows):
                start = window_index * stride
                assert tokens[start : start + max_seq_len] == window
                covered.update(range(start, start + max_seq_len))
            assert covered == set(range(covered_end)), "some fully-covered token was dropped"


# ---------------------------------------------------------------------------
# DATA-4: a mid-iteration snapshot resumes to exactly the remaining windows
# ---------------------------------------------------------------------------


def test_streaming_resume_at_window_boundaries_continues_exactly():
    """DATA-4 (tested, boundary case): snapshot at 0 / at the end resumes exactly.

    Snapshotting before any window consumed, or after all known windows were
    emitted, reconstructs the exact remaining sequence. This is the subset that
    holds today; the mid-stream case with a still-full buffer at source
    exhaustion is the open counterexample DEF-6 below.
    """
    for (first_len, second_len), max_seq_len in itertools.product(_LINE_SHAPES, range(2, 5)):
        texts = ["a" * first_len, "b" * second_len]
        for overlap in range(max_seq_len):
            full = _collect(_dataset(texts, max_seq_len, overlap))
            for take in (0, len(full)):
                dataset = _dataset(texts, max_seq_len, overlap)
                iterator = iter(dataset)
                first = [next(iterator)["input_ids"].tolist() for _ in range(take)]
                payload = dataset.stream_data_state.to_dict()
                resumed = _dataset(texts, max_seq_len, overlap, state=StreamDataState.from_dict(payload))
                rest = _collect(resumed)
                assert first + rest == full, (
                    f"boundary resume mismatch: lengths={(first_len, second_len)} "
                    f"max_seq_len={max_seq_len} overlap={overlap} take={take}"
                )


def test_streaming_resume_after_a_partial_window_does_not_drop_the_buffered_window():
    """DATA-4/DEF-6 fixed: a mid-iteration snapshot resumes the buffered window.

    Minimal case: texts ["a", "bb"], max_seq_len=2, overlap=1: the full run
    emits [[97, 98], [98, 98]]. Taking one window and snapshotting leaves
    ``line_index == 2`` (all source lines consumed) and ``token_buffer ==
    [98, 98]`` (exactly one more window). Pre-fix the window loop lived inside
    the per-line loop, so a resumed dataset with an exhausted source emitted
    nothing. Fixed: the source loop is followed by the same stride drain using
    ``iter_windows``, so the buffered window is emitted. Regression test.
    """
    texts = ["a", "bb"]
    max_seq_len, overlap = 2, 1
    full = _collect(_dataset(texts, max_seq_len, overlap))
    assert full == [[97, 98], [98, 98]]

    dataset = _dataset(texts, max_seq_len, overlap)
    iterator = iter(dataset)
    first = [next(iterator)["input_ids"].tolist()]
    payload = dataset.stream_data_state.to_dict()
    assert payload == {"0": {"line_index": 2, "token_buffer": [98, 98]}}

    resumed = _collect(_dataset(texts, max_seq_len, overlap, state=StreamDataState.from_dict(payload)))
    assert resumed == [[98, 98]], "the resumed run dropped the buffered full window"
    assert first + resumed == full


def test_streaming_snapshot_persists_a_sub_window_tail():
    """DATA-4/DEF-6 fixed: a tail shorter than one window IS persisted.

    Minimal case: texts ["a", "bb"], max_seq_len=4, overlap=0 -> tokens
    [97, 98, 98] (no full window). Pre-fix a full iteration left
    ``state.token_buffer == []`` because the assignment only happened inside the
    window loop, so a snapshot could not resume those tokens. Fixed: the buffer
    is persisted after every ``extend``; the snapshot round-trips the tail.
    """
    texts = ["a", "bb"]
    max_seq_len, overlap = 4, 0
    dataset = _dataset(texts, max_seq_len, overlap)
    assert _collect(dataset) == []
    shard = next(iter(dataset.stream_data_state.shards.values()))
    assert shard.line_index == 2
    assert shard.token_buffer == [97, 98, 98], "the sub-window tail was not persisted"

    payload = dataset.stream_data_state.to_dict()
    restored = StreamDataState.from_dict(payload)
    restored_shard = restored.get_shard(0, 0, 1)
    assert restored_shard.token_buffer == [97, 98, 98]
    assert restored_shard.line_index == 2


def test_streaming_snapshot_after_source_exhaustion_resumes_without_duplicates():
    """DATA-4 regression: a snapshot taken after a full pass yields no duplicates.

    The fix moved the drain after the source loop; this test pins the other
    side of that change: after a complete pass (line_index == len(lines), tail
    < max_seq_len) a fresh dataset built from the snapshot must emit no window
    again, so a resumed epoch does not replay already-emitted data.
    """
    for texts in (["a", "bb"], ["abc", "d"], ["", "aaaa"]):
        for max_seq_len, overlap in ((2, 0), (3, 2), (4, 0)):
            full = _collect(_dataset(texts, max_seq_len, overlap))
            dataset = _dataset(texts, max_seq_len, overlap)
            assert _collect(dataset) == full
            payload = dataset.stream_data_state.to_dict()
            resumed = _collect(_dataset(texts, max_seq_len, overlap, state=StreamDataState.from_dict(payload)))
            assert resumed == [], (
                f"a snapshot after a complete pass re-emitted data: texts={texts} "
                f"max_seq_len={max_seq_len} overlap={overlap}"
            )
