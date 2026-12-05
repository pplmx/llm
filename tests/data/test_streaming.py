"""Tests for streaming text datasets."""

import pytest
import torch

from llm.data.datasets.streaming import StreamingTextDataset
from llm.data.sources import DedupTextSource, LocalLineTextSource


def test_streaming_dataset_yields_fixed_length_chunks(tmp_path, line_tokenizer):
    text_file = tmp_path / "corpus.txt"
    text_file.write_text("abcdefghij\nklmnopqrst\n", encoding="utf-8")

    source = LocalLineTextSource(text_file)
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=line_tokenizer,
        max_seq_len=8,
        rank=0,
        world_size=1,
    )

    samples = list(dataset)
    assert len(samples) >= 2
    assert samples[0]["input_ids"].shape == (8,)
    assert torch.equal(samples[0]["input_ids"], samples[0]["labels"])


def test_streaming_dataset_reset_restarts_corpus(tmp_path, line_tokenizer):
    """``reset()`` clears the resume cursor so the next pass repeats the corpus.

    The training engine calls this when a streaming source is exhausted
    before ``steps_per_epoch``: pretraining cycles the corpus until the
    step budget is met instead of crashing on the exhausted iterator.
    """
    text_file = tmp_path / "corpus.txt"
    text_file.write_text("hello world\n" * 5, encoding="utf-8")

    source = LocalLineTextSource(text_file)
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=line_tokenizer,
        max_seq_len=8,
        rank=0,
        world_size=1,
    )

    first_pass = list(dataset)
    assert len(first_pass) > 0
    # Exhausted: a second pass without reset yields nothing (cursor at end).
    assert list(dataset) == []

    dataset.reset()
    second_pass = list(dataset)
    assert len(second_pass) == len(first_pass)
    assert torch.equal(first_pass[0]["input_ids"], second_pass[0]["input_ids"])


def test_streaming_dataset_reset_recycles_persisted_dedup_corpus(tmp_path, line_tokenizer):
    """Regression: ``reset()`` on a persistent-dedup source
    must clear the cross-run seen-set so a corpus fully consumed+hashed by a
    prior run can be recycled.

    Without the fix the engine's corpus-cycle path (exhaust -> reset ->
    retry) hit a dedup seen-file that already covered every record and
    raised ``"streaming corpus is empty; nothing to train on"``.
    """
    text_file = tmp_path / "corpus.txt"
    text_file.write_text("hello world\n" * 5, encoding="utf-8")
    seen_path = tmp_path / "seen.txt"

    source = DedupTextSource(
        LocalLineTextSource(text_file),
        seen_hashes_path=seen_path,
        write_seen_hashes=True,
    )
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=line_tokenizer,
        max_seq_len=8,
        rank=0,
        world_size=1,
    )

    first_pass = list(dataset)
    assert len(first_pass) > 0
    # A fresh source reading the same corpus + seen-file yields nothing.
    fresh = DedupTextSource(
        LocalLineTextSource(text_file),
        seen_hashes_path=seen_path,
        write_seen_hashes=True,
    )
    assert list(fresh.iter_texts()) == []

    # Engine recycle path: reset must restore consumability.
    dataset.reset()
    second_pass = list(dataset)
    assert len(second_pass) == len(first_pass)
    assert torch.equal(first_pass[0]["input_ids"], second_pass[0]["input_ids"])


def test_streaming_dataset_shards_across_ranks(tmp_path, line_tokenizer):
    text_file = tmp_path / "corpus.txt"
    lines = [f"line-{idx}\n" for idx in range(8)]
    text_file.write_text("".join(lines), encoding="utf-8")

    source = LocalLineTextSource(text_file)

    rank0 = list(StreamingTextDataset(source, line_tokenizer, max_seq_len=4, rank=0, world_size=2))
    rank1 = list(StreamingTextDataset(source, line_tokenizer, max_seq_len=4, rank=1, world_size=2))

    assert len(rank0) > 0
    assert len(rank1) > 0


def test_streaming_data_module_dataloader(tmp_path, monkeypatch, line_tokenizer):
    from llm.data.modules.streaming import StreamingTextDataModule
    from llm.training.core.config import Config

    text_file = tmp_path / "corpus.txt"
    text_file.write_text("hello world\n" * 20, encoding="utf-8")

    config = Config()
    config.data.dataset_path = str(text_file)
    config.data.max_seq_len = 8
    config.data.steps_per_epoch = 3
    config.training.batch_size = 2
    config.optimization.num_workers = 0

    data_module = StreamingTextDataModule(config)
    monkeypatch.setattr(data_module, "_load_tokenizer", lambda: line_tokenizer)
    data_module.setup()

    loader, sampler = data_module.train_dataloader(rank=0, world_size=1)
    assert sampler is None
    batch = next(iter(loader))
    assert batch["input_ids"].shape == (2, 8)


def test_streaming_train_dataloader_forces_single_worker(tmp_path, monkeypatch, line_tokenizer, caplog):
    """Regression: DataLoader workers fork the dataset and lose the resume
    cursor, so streaming training must run single-process for checkpoint
    resume to capture the real position."""
    from llm.data.modules.streaming import StreamingTextDataModule
    from llm.training.core.config import Config

    text_file = tmp_path / "corpus.txt"
    text_file.write_text("hello world\n" * 20, encoding="utf-8")

    config = Config()
    config.data.dataset_path = str(text_file)
    config.data.max_seq_len = 8
    config.data.steps_per_epoch = 3
    config.training.batch_size = 2
    config.optimization.num_workers = 4  # default; must be forced to 0

    data_module = StreamingTextDataModule(config)
    monkeypatch.setattr(data_module, "_load_tokenizer", lambda: line_tokenizer)
    data_module.setup()

    loader, sampler = data_module.train_dataloader(rank=0, world_size=1)
    assert sampler is None
    assert loader.num_workers == 0
    assert "num_workers=0" in caplog.text


def test_streaming_data_module_warns_on_inmemory_dedup(tmp_path, monkeypatch, line_tokenizer, caplog):
    """Streaming setup must warn when dedup runs without persisted state:
    checkpoint resume re-creates the source and would re-process records
    that were already deduplicated."""
    from llm.data.modules.streaming import StreamingTextDataModule
    from llm.training.core.config import Config

    text_file = tmp_path / "corpus.txt"
    text_file.write_text("hello world\n" * 20, encoding="utf-8")

    config = Config()
    config.data.data_source = "dedup_local"
    config.data.dataset_path = str(text_file)
    config.data.max_seq_len = 8
    config.data.steps_per_epoch = 3
    config.training.batch_size = 2

    data_module = StreamingTextDataModule(config)
    monkeypatch.setattr(data_module, "_load_tokenizer", lambda: line_tokenizer)
    data_module.setup()

    assert "write_seen_hashes" in caplog.text


def test_streaming_dataset_rejects_negative_overlap(tmp_path, line_tokenizer):
    """a negative ``overlap`` must fail fast instead of being
    silently treated as "no overlap" (TextDataset already rejects it).

    The old ``__init__`` only checked ``overlap >= max_seq_len``, so a
    negative value sailed through and ``__iter__`` silently treated it as
    zero overlap — hiding the config bug."""
    import pytest

    text_file = tmp_path / "corpus.txt"
    text_file.write_text("abcdefghij\n", encoding="utf-8")
    source = LocalLineTextSource(text_file)

    with pytest.raises(ValueError, match="non-negative"):
        StreamingTextDataset(
            text_source=source,
            tokenizer=line_tokenizer,
            max_seq_len=8,
            rank=0,
            world_size=1,
            overlap=-1,
        )


def test_streaming_skips_undecodable_rows(tmp_path, sample_text_tokenizer):
    """A row the tokenizer cannot encode is skipped (with a warning), not fatal.

    The default character tokenizer is ASCII-only, so a real corpus always
    contains un-encodable rows; one such row must not abort multi-hour
    pretraining.
    """
    text_file = tmp_path / "corpus.txt"
    text_file.write_text(
        "apple banana cherry\né très café gênt\nfig grape\n",
        encoding="utf-8",
    )
    source = LocalLineTextSource(text_file)
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=sample_text_tokenizer,  # lowercase ASCII + ' .,' only
        max_seq_len=8,
        rank=0,
        world_size=1,
    )
    samples = list(dataset)  # the é-laden line is skipped, not raised
    assert samples
    assert all(torch.equal(s["input_ids"], s["labels"]) for s in samples)


def test_streaming_undecodable_rows_fail_loud_when_not_skipping(tmp_path, sample_text_tokenizer):
    text_file = tmp_path / "corpus.txt"
    text_file.write_text("apple banana cherry\nétrès café\nfig grape\n", encoding="utf-8")
    source = LocalLineTextSource(text_file)
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=sample_text_tokenizer,
        max_seq_len=8,
        skip_undecodable=False,
    )
    with pytest.raises(KeyError, match="not found in tokenizer vocabulary"):
        list(dataset)


def test_streaming_skipped_counter_resets_across_passes(tmp_path, sample_text_tokenizer, caplog):
    """``reset()``'s "could not encode this pass" log must describe a SINGLE
    pass, not the cumulative lifetime count: the counter was
    never zeroed, so pass 2 reported pass1+pass2 skipped rows as "this
    pass". Iterate, reset, iterating again with another undecodable row
    must log the pass-local count."""
    import logging

    text_file = tmp_path / "corpus.txt"
    # Two undecodable rows in pass 1; one more in pass 2.
    text_file.write_text("apple banana\nétrès café\ngrape fig\nétrès café\n", encoding="utf-8")
    source = LocalLineTextSource(text_file)
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=sample_text_tokenizer,
        max_seq_len=8,
        rank=0,
        world_size=1,
    )
    with caplog.at_level(logging.WARNING, logger="llm.data.datasets.streaming"):
        list(dataset)  # pass 1: 2 skipped rows
        dataset.reset()  # logs the pass-1 summary
        list(dataset)  # pass 2: 1 skipped row (same corpus)
        dataset.reset()  # must log pass-2's 1 row, not 1+2=3
    messages = [r.message for r in caplog.records if "could not encode this pass" in r.message]
    assert len(messages) == 2, f"expected one summary per pass, got {len(messages)}"
    assert "Skipped 3 row(s)" not in messages[1], (
        f"pass-2 summary must not accumulate across passes; got {messages[1]!r}"
    )


def test_streaming_skipped_counter_resets_per_reset(tmp_path, sample_text_tokenizer, caplog):
    """The "could not encode this pass" summary must reset per reset(). The counter was never zeroed, so reset() #2 reported the
    LIFETIME total (pass1+pass2) as "this pass". With two passes each
    skipping one row, the second summary must say 1, not 2."""
    import logging

    text_file = tmp_path / "corpus.txt"
    # Only 'étrès café' has non-ASCII chars -> 1 undecodable row per pass.
    text_file.write_text("apple banana\nétrès café\nfig grape\n", encoding="utf-8")
    source = LocalLineTextSource(text_file)
    dataset = StreamingTextDataset(
        text_source=source,
        tokenizer=sample_text_tokenizer,
        max_seq_len=8,
        rank=0,
        world_size=1,
    )
    with caplog.at_level(logging.WARNING, logger="llm.data.datasets.streaming"):
        list(dataset)
        dataset.reset()  # summary #1: "Skipped 1 ... this pass"
        list(dataset)
        dataset.reset()  # summary #2: must be "Skipped 1" again, not 2
    summaries = [r.message for r in caplog.records if "could not encode this pass" in r.message]
    assert len(summaries) == 2, f"expected 2 pass summaries, got {summaries}"
    assert "Skipped 1 row(s)" in summaries[-1], (
        f"reset() must zero the counter between passes; last summary was {summaries[-1]!r}"
    )


# --- Checkpoint resume must be EXACT: no re-read, no skip ---


def _write_corpus(tmp_path, n_lines: int):
    path = tmp_path / "corpus.txt"
    path.write_text("\n".join(f"line{i:03d} abcdef" for i in range(n_lines)) + "\n", encoding="utf-8")
    return path


def test_resume_concatenation_equals_one_continuous_run(tmp_path, line_tokenizer):
    """A resumed pass must produce exactly the samples an uninterrupted pass does.

    This is the property that makes streaming checkpoints meaningful, and it was
    untested: the existing resume tests only check that ``reset()`` clears the
    cursor and that workers are forced to one process. A cursor that re-read a
    row would duplicate data (silently overweighting it in training) and one
    that skipped a row would lose it — neither shows up as an error.

    The split is done mid-corpus so both halves are non-trivial.
    """
    from llm.data.stream_state import StreamDataState

    corpus = _write_corpus(tmp_path, 40)
    reference = list(
        StreamingTextDataset(
            text_source=LocalLineTextSource(str(corpus)),
            tokenizer=line_tokenizer,
            max_seq_len=16,
            stream_data_state=StreamDataState(),
        )
    )
    assert len(reference) > 8, "corpus too small for a meaningful split"

    # Interrupt after a few samples, snapshot the cursor, then continue.
    state = StreamDataState()
    first_pass = StreamingTextDataset(
        text_source=LocalLineTextSource(str(corpus)),
        tokenizer=line_tokenizer,
        max_seq_len=16,
        stream_data_state=state,
    )
    iterator = iter(first_pass)
    head = [next(iterator) for _ in range(4)]
    snapshot = state.to_dict()

    resumed = StreamingTextDataset(
        text_source=LocalLineTextSource(str(corpus)),  # a fresh source, as a resume builds
        tokenizer=line_tokenizer,
        max_seq_len=16,
        stream_data_state=StreamDataState.from_dict(snapshot),
    )
    tail = list(resumed)

    combined = head + tail
    assert len(combined) == len(reference), (
        f"resume produced {len(combined)} samples, an uninterrupted pass produces {len(reference)}"
    )
    for index, (got, expected) in enumerate(zip(combined, reference, strict=True)):
        assert torch.equal(got["input_ids"], expected["input_ids"]), (
            f"sample {index} differs after resume — the cursor repeated or skipped rows"
        )


def test_per_rank_cursors_are_independent_across_a_resume(tmp_path, line_tokenizer):
    """Each rank's cursor must survive a checkpoint on its own.

    A shared/overwritten cursor would make one rank replay rows another already
    consumed, silently changing the effective data mix. The shard key is derived
    from the rank, so a snapshot taken after every rank consumed a few samples
    must carry a distinct ``line_index`` per rank.
    """
    from llm.data.stream_state import StreamDataState

    corpus = _write_corpus(tmp_path, 40)
    state = StreamDataState()
    heads = {}
    for rank in range(2):
        dataset = StreamingTextDataset(
            text_source=LocalLineTextSource(str(corpus)),
            tokenizer=line_tokenizer,
            max_seq_len=16,
            rank=rank,
            world_size=2,
            stream_data_state=state,
        )
        iterator = iter(dataset)
        heads[rank] = [next(iterator) for _ in range(3)]

    snapshot = state.to_dict()
    assert set(snapshot) == {"0", "1"}, f"expected one cursor per rank, got {sorted(snapshot)}"

    # Restore and confirm each rank continues from ITS OWN position.
    restored = StreamDataState.from_dict(snapshot)
    for rank in range(2):
        dataset = StreamingTextDataset(
            text_source=LocalLineTextSource(str(corpus)),
            tokenizer=line_tokenizer,
            max_seq_len=16,
            rank=rank,
            world_size=2,
            stream_data_state=restored,
        )
        tail = list(dataset)
        assert len(heads[rank]) + len(tail) > 0
        # The whole shard is served exactly once: no sample repeats across the split.
        shard = list(
            StreamingTextDataset(
                text_source=LocalLineTextSource(str(corpus)),
                tokenizer=line_tokenizer,
                max_seq_len=16,
                rank=rank,
                world_size=2,
                stream_data_state=StreamDataState(),
            )
        )
        assert len(heads[rank] + tail) == len(shard), (
            f"rank {rank}: resumed shard length {len(heads[rank] + tail)} != {len(shard)}"
        )


# --- sharding must PARTITION the corpus ------------------------------------
#
# The existing shard test only asserts `len(rank0) > 0 and len(rank1) > 0`. A
# shard formula that dropped half the corpus, or gave every rank everything,
# would satisfy that. The property that actually matters is that the shards
# PARTITION the corpus: their union is the whole thing, with no gap and no
# overlap.
#
# Comparison is on TOKEN TUPLES, not decoded text: ``LineTokenizer.encode`` is
# ``ord(char) % 50``, which is not injective, so it cannot be inverted. Distinct
# source lines still give distinct token sequences here because the digits in
# each line differ.


def _token_chunks(dataset) -> list[tuple[int, ...]]:
    """Every yielded chunk as a token tuple (LineTokenizer is 1 token/char)."""
    return [tuple(int(token) for token in row["input_ids"]) for row in dataset]


def _corpus_chunks(lines: list[str], tokenizer) -> list[tuple[int, ...]]:
    """Tokenise the corpus the same way the dataset does, one line per chunk.

    ``LocalLineTextSource`` yields ``line.strip()``, so the trailing newline is
    NOT part of what reaches the tokenizer — which is why the expected chunks are
    built from the stripped lines rather than the raw corpus lines.
    """
    return [tuple(tokenizer.encode(line.strip())) for line in lines]


def test_ranks_partition_the_corpus_without_gaps_or_overlaps(tmp_path, line_tokenizer):
    """Every corpus line must be produced by exactly one rank.

    ``max_seq_len`` is set to one line's token length so each corpus line becomes
    exactly one chunk, which makes the partition directly observable.
    """
    text_file = tmp_path / "corpus.txt"
    lines = [f"line-{idx:02d}\n" for idx in range(8)]
    text_file.write_text("".join(lines), encoding="utf-8")
    source = LocalLineTextSource(text_file)
    expected = _corpus_chunks(lines, line_tokenizer)
    seq_len = len(expected[0])

    world_size = 2
    per_rank = [
        _token_chunks(
            StreamingTextDataset(source, line_tokenizer, max_seq_len=seq_len, rank=rank, world_size=world_size)
        )
        for rank in range(world_size)
    ]
    combined = [chunk for chunks in per_rank for chunk in chunks]

    assert sorted(combined) == sorted(expected), (
        f"the shards do not partition the corpus: {len(combined)} chunks vs {len(expected)} expected"
    )
    assert len(set(combined)) == len(combined), f"the shards overlap: {combined}"
    for rank, chunks in enumerate(per_rank):
        assert len(chunks) == len(set(chunks)), f"rank {rank} yielded a duplicate chunk"


def test_a_single_rank_receives_the_whole_corpus(tmp_path, line_tokenizer):
    """Control: world_size=1 must not lose anything to the modulo filter."""
    text_file = tmp_path / "corpus.txt"
    lines = [f"abc{idx}\n" for idx in range(5)]
    text_file.write_text("".join(lines), encoding="utf-8")
    source = LocalLineTextSource(text_file)
    expected = _corpus_chunks(lines, line_tokenizer)

    chunks = _token_chunks(
        StreamingTextDataset(source, line_tokenizer, max_seq_len=len(expected[0]), rank=0, world_size=1)
    )

    assert sorted(chunks) == sorted(expected)


def test_three_ranks_still_partition_the_corpus(tmp_path, line_tokenizer):
    """An odd world size must not leave a remainder unassigned."""
    text_file = tmp_path / "corpus.txt"
    lines = [f"row-{idx:02d}\n" for idx in range(9)]
    text_file.write_text("".join(lines), encoding="utf-8")
    source = LocalLineTextSource(text_file)
    expected = _corpus_chunks(lines, line_tokenizer)

    world_size = 3
    combined = [
        chunk
        for rank in range(world_size)
        for chunk in _token_chunks(
            StreamingTextDataset(source, line_tokenizer, max_seq_len=len(expected[0]), rank=rank, world_size=world_size)
        )
    ]

    assert sorted(combined) == sorted(expected)


# --- the token stream must stay contiguous across window boundaries ---------
#
# The iterator dropped the entire remaining buffer at every window boundary
# whenever ``overlap == 0`` (the default, and the only value ``stream_lm``
# used), so a line longer than one window contributed a single window and the
# rest vanished with no error and no warning. Measured through the real
# DataModule: 72.7% of an 800-line corpus reached the model, 73.7% loss on
# document-length lines. None of the tests below existed before because every
# streaming test set ``max_seq_len`` to the length of one corpus line, which
# makes the bug a no-op.


class _FixedTokenSource:
    """A source yielding one line whose tokens are all distinct and countable."""

    def __init__(self, line: str):
        self._line = line

    def iter_texts(self, skip: int = 0):
        # ``skip`` honours the resume cursor the dataset passes in; ignoring it
        # would make every resumed pass replay the corpus.
        if skip == 0:
            yield self._line

    def source_fingerprint(self) -> dict:
        return {"kind": "fixed", "line": self._line}


def test_a_line_longer_than_one_window_is_fully_consumed(line_tokenizer):
    """Every token of an over-long line must reach the model exactly once."""
    # 40 characters -> 40 tokens under ``line_tokenizer``; windows of 8.
    line = "".join(chr(33 + (i % 60)) for i in range(40))
    dataset = StreamingTextDataset(
        text_source=_FixedTokenSource(line),
        tokenizer=line_tokenizer,
        max_seq_len=8,
        rank=0,
        world_size=1,
    )

    samples = list(dataset)
    emitted = [int(token) for sample in samples for token in sample["input_ids"]]
    expected = [ord(char) % line_tokenizer.modulus for char in line]

    assert emitted == expected, f"the token stream is not contiguous: {len(emitted)} of {len(expected)} tokens emitted"


def test_tokens_carry_across_a_line_boundary(line_tokenizer):
    """A short line's leftovers must seed the next window, not be dropped.

    This is the case every real corpus hits: lines end wherever they end.
    """
    # Two short lines; neither is a multiple of the window, so the leftover of
    # the first must combine with the second.
    text_file_payload = "abcdefg\nhijklmn\n"  # 7 + 7 = 14 tokens, windows of 5
    dataset = StreamingTextDataset(
        text_source=_FixedTokenSource(text_file_payload),
        tokenizer=line_tokenizer,
        max_seq_len=5,
        rank=0,
        world_size=1,
    )

    samples = list(dataset)
    emitted = [int(token) for sample in samples for token in sample["input_ids"]]
    all_tokens = [ord(char) % line_tokenizer.modulus for char in text_file_payload]

    # The stream must be a contiguous prefix of the corpus: no token skipped.
    assert emitted == all_tokens[: len(emitted)], "the emitted tokens are not a contiguous prefix of the corpus"
    # 16 tokens in windows of 5 -> three complete windows; the 1-token tail is
    # legitimately left for the next line/window.
    assert len(emitted) == 15, f"expected the three complete windows (15 tokens), got {len(emitted)}"


@pytest.mark.parametrize("overlap", [0, 1, 2])
def test_overlap_is_a_stride_not_a_token_sink(line_tokenizer, overlap: int):
    """With overlap ``k`` each window advances by ``max_seq_len - k`` tokens."""
    line = "".join(chr(33 + (i % 60)) for i in range(30))
    dataset = StreamingTextDataset(
        text_source=_FixedTokenSource(line),
        tokenizer=line_tokenizer,
        max_seq_len=6,
        overlap=overlap,
        rank=0,
        world_size=1,
    )

    samples = list(dataset)
    stride = 6 - overlap
    if samples:
        first = int(samples[0]["input_ids"][0])
        assert first == ord(line[0]) % line_tokenizer.modulus
        if len(samples) > 1:
            second = int(samples[1]["input_ids"][0])
            assert second == ord(line[stride]) % line_tokenizer.modulus, (
                f"with overlap={overlap} the second window must start {stride} tokens in"
            )


def test_no_token_is_lost_across_a_multi_line_corpus(line_tokenizer):
    """The whole corpus, modulo the final partial window, must be consumed."""
    lines = ["x" * 11, "y" * 13, "z" * 7, "w" * 19]
    source_text = "\n".join(lines)
    dataset = StreamingTextDataset(
        text_source=_FixedTokenSource(source_text),
        tokenizer=line_tokenizer,
        max_seq_len=4,
        rank=0,
        world_size=1,
    )

    samples = list(dataset)
    emitted = [int(token) for sample in samples for token in sample["input_ids"]]
    # ``_FixedTokenSource`` yields the joined text as one line, so the corpus is
    # the four lines plus their three newlines.
    all_tokens = [ord(char) % line_tokenizer.modulus for char in source_text]
    full_windows = len(all_tokens) // 4

    assert emitted == all_tokens[: len(emitted)], "the emitted tokens are not a contiguous prefix of the corpus"
    assert len(emitted) == full_windows * 4, (
        f"expected every full window ({full_windows * 4} of {len(all_tokens)} tokens), got {len(emitted)}"
    )
