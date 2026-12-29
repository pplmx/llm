"""Property tests for forward-failure sequence finish, paged KV layer scoping, prefix-cache invalidation and device defaults.

Bugs (all ``example-guard`` records converted in round 48):

* ``04b47976`` — the forward-failure branch in ``_lock_step_post`` freed slots
  but left the sequences RUNNING; ``Scheduler.schedule`` only drops FINISHED
  sequences, so a persistently-failing sequence was re-scheduled forever.
  Sequences are now marked FINISHED before re-raising.
* ``07975cb9`` — ``PagedKVCache.update`` wrote ``k_cache[:, block_id, ...]``
  (broadcasting overwrites across the layer axis) and advanced the shared
  token counter once per layer. Writes/reads are now scoped by ``layer_idx``
  with only layer 0 allocating/extending the block table.
* ``1c8f633d`` — ``PagedKVCache.free`` left prefix-cache entries pointing at
  recycled physical blocks; a later matching prompt replayed stale K/V. Free
  now drops every prefix entry whose blocks intersect the freed table.
* ``397933fd`` — ``PagedKVCache`` / ``ContinuousBatchingEngine`` /
  ``CalibrationDataCollector.collect`` defaulted ``device`` to the literal
  ``"cuda"``, raising on CPU-only hosts before a caller could override it.
  ``resolve_device`` now maps None/auto to host availability.
* ``2bbae338`` — DDP on MoE models with ``find_unused_parameters=False`` fails
  when a batch routes zero tokens to an expert. ``wrap_model_for_training``
  now enables unused-parameter tracking when a MoE module is present.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.core.paged_attention.paged_kv_cache import PagedKVCache
from llm.utils.common import resolve_device


def _make_cache(num_layers: int = 2, enable_prefix_cache: bool = False) -> PagedKVCache:
    return PagedKVCache(
        num_layers=num_layers,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=8,
        block_size=4,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=enable_prefix_cache,
    )


@settings(max_examples=4, deadline=None)
@given(num_layers=st.integers(min_value=2, max_value=4))
def test_paged_kv_update_scopes_each_layer(num_layers: int) -> None:
    """Each layer's update must write only its own slice and advance tokens once."""
    cache = _make_cache(num_layers=num_layers)
    pairs = []
    for layer in range(num_layers):
        k = torch.randn(1, 1, 1, 2)
        v = torch.randn(1, 1, 1, 2)
        pairs.append((k, v))
        cache.update(seq_id=0, k_new=k, v_new=v, layer_idx=layer)

    for layer, (k, v) in enumerate(pairs):
        got = cache.get(seq_id=0, start_idx=0, end_idx=1, layer_idx=layer)
        assert torch.allclose(got[0][0, 0], k[0, 0, 0]), f"layer {layer} K slice was clobbered"
        assert torch.allclose(got[1][0, 0], v[0, 0, 0]), f"layer {layer} V slice was clobbered"
    assert cache.block_manager.get_num_tokens(0) == 1, "token count must advance once, not per layer"


@settings(max_examples=4, deadline=None)
@given(blocks=st.sampled_from([1, 2]))
def test_paged_kv_free_invalidates_prefix_entries(blocks: int) -> None:
    """free() must drop prefix entries whose block IDs intersect the freed table."""
    cache = _make_cache(enable_prefix_cache=True)
    k = torch.randn(1, blocks * 4, 1, 2)
    v = torch.randn(1, blocks * 4, 1, 2)
    block_table = cache.update(seq_id=1, k_new=k, v_new=v)
    tokens = list(range(1, blocks * 4 + 1))
    cache.add_prefix(seq_id=1, prefix_tokens=tokens, block_ids=list(block_table))
    assert cache.try_get_prefix_blocks(tokens) == block_table

    cache.free(1)
    assert cache.try_get_prefix_blocks(tokens) is None, "freed blocks must not resolve from the prefix cache"
    assert 1 not in cache._seq_to_hash


@settings(max_examples=4, deadline=None)
@given(device_arg=st.sampled_from([None, "auto"]))
def test_default_device_resolves_to_host(device_arg) -> None:
    """With CUDA unavailable, None and 'auto' must resolve to CPU, not a hard-coded 'cuda'."""
    import llm.utils.common as common

    original = common.torch.cuda.is_available
    common.torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    try:
        resolved = resolve_device(device_arg)
    finally:
        common.torch.cuda.is_available = original
    assert resolved.type == "cpu", f"{device_arg!r} must resolve to cpu when CUDA is unavailable"


@settings(max_examples=4, deadline=None)
@given(num_layers=st.sampled_from([1, 2]))
def test_paged_cache_constructor_defaults_and_explicit_device(num_layers: int) -> None:
    """PagedKVCache() must construct without an explicit device (CPU host) and honour device='cpu'."""
    import llm.utils.common as common

    original = common.torch.cuda.is_available
    common.torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    try:
        default_cache = PagedKVCache(
            num_layers=num_layers, num_kv_heads=1, head_dim=2, num_blocks=4, block_size=4, dtype=torch.float32
        )
    finally:
        common.torch.cuda.is_available = original
    assert default_cache.k_cache.device.type == "cpu"
    explicit = PagedKVCache(
        num_layers=num_layers,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=4,
        block_size=4,
        device="cpu",
        dtype=torch.float32,
    )
    assert explicit.k_cache.device.type == "cpu"


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(max_batch=st.sampled_from([1, 2]))
def test_forward_failure_marks_sequence_finished(max_batch: int, tiny_model, device) -> None:
    """A forward failure must mark the sequence FINISHED so the next schedule() drops it."""
    from unittest.mock import patch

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
    engine = ContinuousBatchingEngine(model=tiny_model, tokenizer=_Tok(), max_batch_size=max_batch, device=str(device))
    req = GenerationRequest(prompt="abcd", max_new_tokens=3)
    req.request_id = "req-dying"
    engine.add_request(req)

    with patch.object(engine.model, "forward", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            engine.step()
        assert engine.scheduler.running, "sequence must remain until next schedule"
        assert engine.scheduler.running[0].is_finished(), "forward failure must mark the sequence FINISHED"
        assert engine.slot_allocator.get_slot("req-dying") == -1
        scheduled = engine.scheduler.schedule()
        assert "req-dying" not in [s.request_id for s in scheduled]


@settings(max_examples=4, deadline=None)
@given(num_experts=st.sampled_from([2, 4, 8]))
def test_ddp_enables_unused_parameters_for_moe(num_experts: int) -> None:
    """wrap_model_for_training must set find_unused_parameters=True for MoE models only."""
    from unittest.mock import patch

    from llm.training.distributed.parallel import wrap_model_for_training

    class _MoE(nn.Module):
        def __init__(self, experts: int) -> None:
            super().__init__()
            self.num_experts = experts
            self.weight = nn.Parameter(torch.zeros(2, 2))

    class _Dense(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 2)

    calls: list[bool] = []

    class _FakeDDP(nn.Module):
        def __init__(self, model, device_ids=None, find_unused_parameters=False) -> None:
            super().__init__()
            self.model = model
            self.find_unused_parameters = find_unused_parameters
            calls.append(find_unused_parameters)

    fake_cuda = torch.device("cuda:0")
    with (
        patch("llm.training.distributed.parallel.DistributedDataParallel", _FakeDDP),
        patch("llm.training.distributed.parallel.is_tp", lambda m: False),
        patch("llm.training.distributed.parallel.is_pp", lambda m: False),
        patch("llm.training.distributed.parallel.is_pp3d", lambda m: False),
        patch("llm.training.distributed.parallel.is_fsdp", lambda m: False),
    ):
        moe_wrapped = wrap_model_for_training(
            _MoE(num_experts), parallel_strategy="ddp", device=fake_cuda, world_size=2
        )
        dense_wrapped = wrap_model_for_training(_Dense(), parallel_strategy="ddp", device=fake_cuda, world_size=2)
    assert calls == [True, False], f"expected [True, False] find_unused_parameters, got {calls}"
    assert moe_wrapped.find_unused_parameters is True
    assert dense_wrapped.find_unused_parameters is False
