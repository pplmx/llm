"""Property tests for mixed-batch KV writes, MLA mask collapse, GGUF fsync, K-quant positivity and EarlyStopping resume.

Bugs (all ``example-guard`` records converted in round 57):

* ``157ecdf6`` — ``KVCache.update_at_indices`` broadcast the unflattened
  ``[B, 1]`` decode ``start_pos`` into a [B, B] index grid (every slot's K/V
  written at every batch position), and the mixed-prefill path wrote padded
  position-0 columns over a short row's real position-0 K/V. The decode path
  flattens ``start_pos`` and the prefill path keeps only each row's real
  positional run.
* ``1d6d7bfe`` — ``MLA._latent_attention`` collapsed the engine mask to
  ``attn_mask[:, :, -1:, :]`` (the batch-max last query row), so shorter rows
  right-padded by all-masked rows produced zero latent attention. It now
  selects each row's last real query row and filters padded tokens in the
  paged write.
* ``10ddd93e`` — the GGUF writer wrote a temp file and renamed with no fsync,
  so a crash could leave a torn file under the final name. It now fsyncs the
  temp file (and the parent dir on POSIX) before the rename.
* ``20b4fbfd`` — K-quant block scales collapsed all-positive blocks to the
  span fraction (leaving ``dmin`` zero cannot express a positive minimum).
  Positive minima are now encoded via a signed dmin so constant/positive
  blocks round-trip.
* ``09aacd08`` — ``EarlyStopping`` persisted neither its patience counter nor
  its best value, so a resumed run restarted patience from zero.
  ``on_train_start`` also must not clobber restored state.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=4, deadline=None)
@given(
    slots=st.lists(
        st.tuples(st.integers(min_value=0, max_value=3), st.integers(min_value=0, max_value=15)),
        min_size=2,
        max_size=4,
        unique_by=lambda pair: pair[0],
    )
)
def test_kv_cache_decode_writes_only_each_slots_own_position(slots) -> None:
    """Decode writes with [B, 1] start_pos must land only on each slot's own position."""
    from llm.core.kv_cache import KVCache

    batch_indices = torch.tensor([s for s, _ in slots], dtype=torch.long)
    start_pos = torch.tensor([[p] for _, p in slots], dtype=torch.long)  # [B, 1]
    k_new = torch.randn(len(slots), 1, 1, 8)
    v_new = torch.randn(len(slots), 1, 1, 8)

    cache = KVCache(4, 32, 1, 8, device=torch.device("cpu"), dtype=torch.float32)
    cache.update_at_indices(batch_indices, k_new, v_new, start_pos)

    for row, (slot, pos) in enumerate(slots):
        assert torch.allclose(cache.k_cache[slot, 0, pos], k_new[row, 0, 0])
        assert torch.allclose(cache.v_cache[slot, 0, pos], v_new[row, 0, 0])
    written = {(slot, pos) for slot, pos in slots}
    for slot in range(4):
        for pos in range(32):
            if (slot, pos) not in written:
                assert torch.all(cache.k_cache[slot, 0, pos] == 0), f"unexpected write at slot={slot}, pos={pos}"


@settings(max_examples=3, deadline=None)
@given(hidden=st.sampled_from([32, 64]))
def test_mla_latent_attention_uses_real_last_query_row(hidden: int) -> None:
    """A heterogeneous batch's padded decode row must not collapse to zeros."""
    from llm.core.attn.mla import MultiLatentAttention

    mla = MultiLatentAttention(hidden_size=hidden, num_heads=4, num_latents=8).eval()
    batch, q_len, k_len = 2, 4, 8
    k = torch.randn(batch, 4, k_len, hidden // 4)
    v = torch.randn(batch, 4, k_len, hidden // 4)
    col = torch.arange(k_len).view(1, 1, 1, -1)
    qpos = torch.arange(q_len).view(1, 1, -1, 1)
    mask = torch.ones(batch, 1, q_len, k_len, dtype=torch.bool)
    mask[0, 0] = col > qpos
    mask[1, 0, 0, :] = col[0, 0, 0, :] > 6

    out = mla._latent_attention(k, v, batch, mask, is_causal=False)
    assert not torch.allclose(out[1], torch.zeros_like(out[1]), atol=1e-6), (
        "padded decode row's latent attention collapsed to zeros"
    )
    iso = mla._latent_attention(k[1:2], v[1:2], 1, mask[1:2], is_causal=False)
    assert torch.allclose(out[1], iso[0], atol=1e-5)


@settings(max_examples=3, deadline=None)
@given(tensor_elems=st.sampled_from([4, 16]))
def test_gguf_writer_fsyncs_before_rename(tensor_elems: int, tmp_path_factory) -> None:
    """GGUFWriter.write must fsync the temp FILE before renaming it into place."""
    import os
    import sys
    from pathlib import Path as _Path

    import numpy as np

    from llm.export.gguf.writer import GGUFWriter

    tmp_path = tmp_path_factory.mktemp("gguf")
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = _Path.replace

    def _fsync_spy(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def _replace_spy(self_path, target):
        events.append("replace")
        return real_replace(self_path, target)

    writer = GGUFWriter(tmp_path / "out.gguf")
    writer.add_tensor("w", np.ones((4, tensor_elems), dtype=np.float32), ggml_type="f32")
    os.fsync = _fsync_spy  # type: ignore[assignment]
    _Path.replace = _replace_spy  # type: ignore[assignment]
    try:
        path = writer.write()
    finally:
        os.fsync = real_fsync
        _Path.replace = real_replace
    assert path.exists()
    assert events, "writer must call fsync and replace"
    first_fsync = events.index("fsync")
    first_replace = events.index("replace") if "replace" in events else len(events)
    assert first_fsync < first_replace, f"fsync must precede rename, got events={events}"
    if sys.platform != "win32":
        assert events.count("fsync") >= 2, f"expected temp-file and directory fsync, got {events}"


@settings(max_examples=4, deadline=None)
@given(value=st.sampled_from([0.5, 1.0, 3.5, 100.0]))
def test_k_quant_positive_block_roundtrips(value: float) -> None:
    """An all-positive constant K-quant block must decode back to the value, not zero."""
    import numpy as np

    from llm.export.gguf.quant import dequantize_q4_k, quantize_q4_k

    data = np.full(256, value, dtype=np.float32)
    encoded = np.frombuffer(bytes(quantize_q4_k(data)), dtype=np.uint8)
    decoded = dequantize_q4_k(encoded, 256)
    assert np.allclose(decoded, value, rtol=1e-3, atol=1e-3), (
        f"positive constant block {value} decoded to {decoded[0]} (collapsed to zero/span fraction)"
    )


@settings(max_examples=3, deadline=None)
@given(patience=st.integers(min_value=1, max_value=3), waited=st.integers(min_value=1, max_value=2))
def test_early_stopping_persists_patience_across_resume(patience: int, waited: int) -> None:
    """EarlyStopping must persist wait/best in checkpoint state and restore them on resume."""
    from unittest.mock import MagicMock

    from llm.training.core.callbacks import EarlyStopping

    waited = min(waited, patience - 1) if patience > 1 else 0
    if waited == 0:
        return
    engine = MagicMock()
    engine.rank = 0
    engine.should_stop_training = False
    cb = EarlyStopping(monitor="val_loss", patience=patience, mode="min")
    cb.set_engine(engine)
    cb.on_train_start()
    cb.on_epoch_end(0, {"val_loss": 1.0})
    for i in range(waited):
        cb.on_epoch_end(i + 1, {"val_loss": 1.5})
    state = cb.get_checkpoint_state()
    assert state is not None
    assert state["early_stopping"]["wait"] == waited
    assert state["early_stopping"]["best_value"] == 1.0

    fresh = EarlyStopping(monitor="val_loss", patience=patience, mode="min")
    fresh.set_engine(engine)
    fresh.load_checkpoint_state(state)
    fresh.on_train_start()
    assert fresh.wait == waited, "patience counter must survive resume"
    assert fresh.best_value == 1.0
