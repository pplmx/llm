"""Input-contract guards for the two KV cache implementations.

These are the reported caller-precondition counterexamples:

* dense ``KVCache.update_at_indices`` accepted a negative ``start_pos``; the
  scalar branch slices from the end (writing at the wrong position or silently
  no-oping) and the tensor branch relies on advanced indexing with negative ids
  (wrong row or broadcast error after partial writes);
* paged ``PagedKVCache.update`` accepted a multi-row ``k_new``/``v_new``; the
  cache write broadcast and raised only after the block table/token counter had
  already advanced, and later layers could write a different ``S`` at a
  derived offset, silently corrupting K/V.

The tests assert the guard fires BEFORE mutation, which is the property that
matters: a rejected call must leave the cache byte-identical.
"""

from __future__ import annotations

import pytest
import torch

from llm.core.kv_cache import KVCache
from llm.core.paged_attention.paged_kv_cache import PagedKVCache


def test_dense_negative_scalar_start_pos_is_rejected_before_write() -> None:
    cache = KVCache(max_batch_size=2, max_seq_len=8, num_kv_heads=1, head_dim=4, device="cpu", dtype=torch.float32)
    k = torch.ones(1, 1, 2, 4)
    v = torch.full((1, 1, 2, 4), 2.0)

    with pytest.raises(ValueError, match="start_pos"):
        cache.update_at_indices(torch.tensor([0]), k, v, -2)

    assert torch.equal(cache.k_cache, torch.zeros_like(cache.k_cache))
    assert torch.equal(cache.v_cache, torch.zeros_like(cache.v_cache))


@pytest.mark.parametrize(
    "start_pos",
    [
        torch.tensor([[-1]]),  # decode path: [B, 1]
        torch.tensor([[-1, 0]]),  # mixed path: [B, S]
    ],
)
def test_dense_negative_tensor_start_pos_is_rejected_before_write(start_pos: torch.Tensor) -> None:
    cache = KVCache(max_batch_size=2, max_seq_len=8, num_kv_heads=1, head_dim=4, device="cpu", dtype=torch.float32)
    seq = start_pos.shape[1]
    k = torch.ones(1, 1, seq, 4)
    v = torch.ones(1, 1, seq, 4)

    with pytest.raises(ValueError, match="start_pos"):
        cache.update_at_indices(torch.tensor([0]), k, v, start_pos)

    assert torch.equal(cache.k_cache, torch.zeros_like(cache.k_cache))


def test_paged_multi_row_update_is_rejected_before_any_state_change() -> None:
    cache = PagedKVCache(
        num_layers=1, num_kv_heads=1, head_dim=2, num_blocks=8, block_size=2, device="cpu", dtype=torch.float32
    )
    free_before = cache.block_manager.num_free_blocks
    k = torch.zeros(2, 2, 1, 2)
    v = torch.zeros(2, 2, 1, 2)

    with pytest.raises(ValueError, match="one row per seq_id"):
        cache.update(0, k, v)

    assert cache.block_manager.sequences == {}
    assert cache.block_manager.num_free_blocks == free_before
    assert cache._layer_step_tokens == {}


def test_paged_mismatched_k_and_v_shapes_are_rejected_before_any_state_change() -> None:
    cache = PagedKVCache(
        num_layers=1, num_kv_heads=1, head_dim=2, num_blocks=8, block_size=2, device="cpu", dtype=torch.float32
    )
    free_before = cache.block_manager.num_free_blocks

    with pytest.raises(ValueError, match="same shape"):
        cache.update(0, torch.zeros(1, 1, 1, 2), torch.zeros(1, 2, 1, 2))

    assert cache.block_manager.sequences == {}
    assert cache.block_manager.num_free_blocks == free_before


def test_paged_later_layer_with_a_different_token_count_is_rejected() -> None:
    cache = PagedKVCache(
        num_layers=2, num_kv_heads=1, head_dim=2, num_blocks=8, block_size=2, device="cpu", dtype=torch.float32
    )
    first = torch.tensor([[[10.0, 11.0]], [[12.0, 13.0]]]).unsqueeze(0)  # [1, 2 tokens, 1 head, 2 dims]
    cache.update(0, first, first, layer_idx=0)
    table_after_layer0 = list(cache.get_block_table(0))
    tokens_after_layer0 = cache.block_manager.get_num_tokens(0)

    with pytest.raises(ValueError, match="layer 1 writes"):
        cache.update(0, first[:, :1], first[:, :1], layer_idx=1)

    assert cache.get_block_table(0) == table_after_layer0
    assert cache.block_manager.get_num_tokens(0) == tokens_after_layer0
    # The layer-1 slot was never written; a correct retry is still accepted.
    cache.update(0, first, first, layer_idx=1)
    layer1, _ = cache.get(0, 0, 2, layer_idx=1)
    assert torch.equal(layer1.transpose(0, 1), first[0])

    cache.free(0)
    assert cache._layer_step_tokens == {}


def test_dense_negative_tensor_start_pos_rejected_in_compiled_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """The compile path cannot use ``.item()``; the tensor assertion must still fire."""
    cache = KVCache(max_batch_size=1, max_seq_len=8, num_kv_heads=1, head_dim=4, device="cpu", dtype=torch.float32)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    with pytest.raises(RuntimeError, match="start_pos"):
        cache.update_at_indices(
            torch.tensor([0]),
            torch.ones(1, 1, 1, 4),
            torch.ones(1, 1, 1, 4),
            torch.tensor([[-1]]),
        )
    assert torch.equal(cache.k_cache, torch.zeros_like(cache.k_cache))


def test_dense_negative_tensor_start_pos_rejected_through_torch_compile() -> None:
    """A real compiled graph must raise instead of silently wrapping the position."""
    cache = KVCache(max_batch_size=1, max_seq_len=8, num_kv_heads=1, head_dim=4, device="cpu", dtype=torch.float32)
    k = torch.ones(1, 1, 1, 4)
    v = torch.ones(1, 1, 1, 4)

    def step(start_pos: torch.Tensor) -> torch.Tensor:
        cache.update_at_indices(torch.tensor([0]), k, v, start_pos)
        return cache.k_cache.sum()

    compiled = torch.compile(step, backend="eager", fullgraph=True)
    assert float(compiled(torch.tensor([0]))) == 4.0
    with pytest.raises(RuntimeError, match=r"assertion|start_pos"):
        compiled(torch.tensor([-1]))
