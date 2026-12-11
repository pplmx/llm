"""Property tests for sinusoidal PE construction and the streaming shard key.

Bugs:

* ``2b4822ab`` — sinusoidal ``PositionalEncoding`` crashed for an odd
  ``hidden_size``: ``1::2`` selects ``floor(h/2)`` columns but the full
  ``div_term`` has ``ceil(h/2)`` entries, so the cos assignment broadcast-failed
  during construction.
* ``0fb5b35e`` — the deterministic sine-PE buffer was registered *persistent*,
  so every checkpoint and exported artifact embedded a constant table they could
  rebuild from config (the GGUF exporter even quantized it under a name
  llama.cpp does not recognize).
* ``39888150`` — ``StreamDataState.shard_key`` was ``rank * num_workers +
  worker_id``; with ``num_workers == 0`` every rank mapped to the key ``"0"``,
  sharing one resume cursor (rank 0's), so a resumed run skipped or replayed
  each other's data.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.positional_encoding import PositionalEncoding
from llm.data.stream_state import StreamDataState


@settings(max_examples=25, deadline=None)
@given(
    hidden_size=st.sampled_from([3, 5, 7, 9]),
    max_seq_len=st.integers(min_value=2, max_value=8),
)
def test_sinusoidal_pe_handles_odd_hidden_sizes(hidden_size: int, max_seq_len: int) -> None:
    encoding = PositionalEncoding(hidden_size, max_seq_len=max_seq_len, dropout_p=0.0)
    table = encoding.pe[0]  # [max_seq_len, hidden_size]
    assert tuple(table.shape) == (max_seq_len, hidden_size)
    assert torch.isfinite(table).all()

    inv_freq = torch.exp(torch.arange(0, hidden_size, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden_size))
    positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    even_angles = positions * inv_freq  # ceil(h/2) columns
    odd_angles = positions * inv_freq[: hidden_size // 2]  # floor(h/2) columns
    torch.testing.assert_close(table[:, 0::2], torch.sin(even_angles), atol=1e-6, rtol=0)
    torch.testing.assert_close(table[:, 1::2], torch.cos(odd_angles), atol=1e-6, rtol=0)


@settings(max_examples=20, deadline=None)
@given(
    hidden_size=st.sampled_from([4, 6, 8]),
    max_seq_len=st.integers(min_value=2, max_value=6),
)
def test_the_sine_table_is_not_persisted(hidden_size: int, max_seq_len: int) -> None:
    """The table is a pure function of (max_seq_len, hidden_size); it must not bloat artifacts."""
    encoding = PositionalEncoding(hidden_size, max_seq_len=max_seq_len, dropout_p=0.0)
    assert "pe" not in encoding.state_dict(), "the deterministic sine table must be a non-persistent buffer"
    clone = PositionalEncoding(hidden_size, max_seq_len=max_seq_len, dropout_p=0.0)
    assert torch.equal(encoding.pe, clone.pe), "the table must be deterministic across constructions"


@settings(max_examples=30, deadline=None)
@given(
    num_workers=st.integers(min_value=1, max_value=4),
    ranks=st.lists(st.integers(min_value=0, max_value=3), min_size=1, max_size=4, unique=True),
    worker=st.integers(min_value=0, max_value=3),
)
def test_shard_keys_are_unique_per_rank_and_worker(num_workers: int, ranks: list[int], worker: int) -> None:
    if worker >= num_workers:
        with pytest.raises(ValueError, match="worker_id"):
            StreamDataState.shard_key(ranks[0], worker, num_workers)
        return
    keys = {StreamDataState.shard_key(rank, worker, num_workers) for rank in ranks}
    assert len(keys) == len(ranks), f"ranks {ranks} shared a cursor for num_workers={num_workers}"


@settings(max_examples=10, deadline=None)
@given(num_workers=st.integers(min_value=-3, max_value=0))
def test_a_zero_worker_count_cannot_form_a_shard_key(num_workers: int) -> None:
    """`num_workers=0` would collapse every rank onto key "0"."""
    with pytest.raises(ValueError, match="num_workers"):
        StreamDataState.shard_key(0, 0, num_workers)
