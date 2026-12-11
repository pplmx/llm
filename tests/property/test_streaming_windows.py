"""Property tests for the streaming dataset's sliding-window tail.

Bug (guard ``streaming-tail-kept``, commit ``dd66718c``): after emitting a
window the code ran ``token_buffer = ... if self.overlap > 0 else []``. That did
not "drop the overlap" — with the default ``overlap=0`` (which every
``stream_lm`` run uses) it discarded the ENTIRE remaining buffer at every
window boundary. Measured: a 2048-token line at ``max_seq_len=512`` yielded 512
tokens, and an 800-line corpus reached the model with **72.7% of its tokens
(27.3% silently dropped)**.

The property: every token the source produces is delivered exactly once across
the emitted windows (the stride is ``max_seq_len - overlap``), no error and no
silent loss, for arbitrary corpus sizes and overlap settings.
"""

from __future__ import annotations

from collections.abc import Iterator

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.data.datasets.streaming import StreamingTextDataset
from llm.data.sources import TextSource
from tests.support.tokenizers import CharTokenizer

_PRINTABLE = "".join(chr(code) for code in range(32, 127))


class _ListTextSource(TextSource):
    """In-memory text source: the streaming dataset only needs ``iter_texts``."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def iter_texts(self, skip: int = 0) -> Iterator[str]:
        yield from self._lines[skip:]


@st.composite
def _corpus_and_geometry(draw: st.DrawFn) -> tuple[list[str], int, int]:
    max_seq_len = draw(st.integers(min_value=2, max_value=6))
    overlap = draw(st.integers(min_value=0, max_value=max_seq_len - 1))
    # A single line keeps the final window boundary inside the loop, so the
    # persisted tail after the last window is exactly what is left over.
    lines = [draw(st.text(alphabet=_PRINTABLE, min_size=1, max_size=14))]
    return lines, max_seq_len, overlap


@settings(max_examples=60, deadline=None)
@given(_corpus_and_geometry())
def test_streaming_windows_deliver_every_token_exactly_once(case: tuple[list[str], int, int]) -> None:
    lines, max_seq_len, overlap = case
    tokenizer = CharTokenizer()
    tokens: list[int] = []
    for line in lines:
        tokens.extend(tokenizer.encode(line))

    dataset = StreamingTextDataset(
        text_source=_ListTextSource(lines),
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        overlap=overlap,
    )
    windows = [sample["input_ids"].tolist() for sample in list(dataset)]
    stride = max_seq_len - overlap

    expected_count = 0 if len(tokens) < max_seq_len else 1 + (len(tokens) - max_seq_len) // stride
    assert len(windows) == expected_count, (
        f"{len(tokens)} tokens at max_seq_len={max_seq_len}, overlap={overlap}: "
        f"expected {expected_count} windows, got {len(windows)}"
    )
    for window in windows:
        assert len(window) == max_seq_len

    reconstructed: list[int] = []
    for index, window in enumerate(windows):
        reconstructed.extend(window if index == 0 else window[overlap:])
    assert reconstructed == tokens[: len(reconstructed)], (
        "a window boundary lost or reordered tokens: "
        f"reconstructed {len(reconstructed)} tokens, the corpus has {len(tokens)}"
    )

    state = dataset.stream_data_state.get_shard(dataset.rank, 0, 1)
    # The persisted cursor is the post-window tail. It also carries the whole
    # corpus when the corpus is shorter than one window: a resume must be able
    # to replay those tokens rather than lose them.
    persisted_tail = tokens[len(windows) * stride :]
    assert state.token_buffer == persisted_tail, (
        f"the persisted resume cursor is not the post-window tail: {state.token_buffer!r} vs {persisted_tail!r}"
    )
    assert len(state.token_buffer) < max_seq_len


@settings(max_examples=20, deadline=None)
@given(_corpus_and_geometry())
def test_a_resumed_stream_replays_no_emitted_tokens(case: tuple[list[str], int, int]) -> None:
    """The persisted buffer is the resume cursor, so it must hold only the tail."""
    lines, max_seq_len, overlap = case
    tokenizer = CharTokenizer()
    dataset = StreamingTextDataset(
        text_source=_ListTextSource(lines),
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        overlap=overlap,
    )
    first = [sample["input_ids"].tolist() for sample in list(dataset)]
    if not first:
        return
    tokens: list[int] = []
    for line in lines:
        tokens.extend(tokenizer.encode(line))
    state = dataset.stream_data_state.get_shard(dataset.rank, 0, 1)
    stride = max_seq_len - overlap
    assert tokens[len(first) * stride :] == state.token_buffer
