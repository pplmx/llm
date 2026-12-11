"""Executable evidence for the former unproven limits (rounds 2-3).

Round-2 recorded the gaps; the lead's round-3 guards fixed DEF-3 (negative
``start_pos``), DEF-4 (paged multi-row / per-layer token-count contract) and
DEF-5 (non-finite logits), with regression files ``tests/core/test_cache_input_guards.py``
and ``tests/inference/test_sampling_nonfinite_logits.py``. This file asserts the
post-fix behaviour (so the original counterexamples would now fail), plus the
one residual open half: the tensor ``start_pos`` guard is skipped while
``torch.compile`` traces the graph (KV-9).

Covered limit -> test mapping:

* LIMIT-KV-1  -> ``test_def3_*`` (eager int/tensor rejection; compiled graph uses torch._check_tensor_all)
* LIMIT-PKV-1 -> ``test_def4_*`` (batch/shape rejection; per-layer S rejection)
* LIMIT-BM-1  -> ``test_limit_bm1_*`` (lockstep makes missing rollback unreachable)
* KV-7         -> ``test_kv7_*`` (history aliases supplied tensors; batch must stay constant)
* LIMIT-FAC-1 -> ``test_limit_fac1_*`` (from_config routes through the registry)
* LIMIT-SMP-1 -> ``test_def5_*`` (NaN/+inf/all -inf rejected; -inf masks allowed)

Run with::

    uv run --frozen pytest tests/verification/test_unproven_limits.py -q
"""

from __future__ import annotations

import pytest
import torch

from llm.core.kv_cache import FunctionalKVCache, KVCache
from llm.core.paged_attention.block_manager import BlockManager
from llm.core.paged_attention.paged_kv_cache import PagedKVCache
from llm.generation.sampling import mask_undecodable_logits, sample_next_token, sampling_probs
from llm.models.config import ModelConfig
from llm.runtime.model_factory import MODEL_REGISTRY, ModelFactory

pytestmark = pytest.mark.quick

KV_GUARD_MESSAGE = r"start_pos must be >= 0"


def _page_cache(num_layers: int = 2, num_blocks: int = 4, block_size: int = 2) -> PagedKVCache:
    return PagedKVCache(
        num_layers=num_layers,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=num_blocks,
        block_size=block_size,
        device="cpu",
        dtype=torch.float32,
    )


def _page_snapshot(cache: PagedKVCache) -> tuple:
    return (
        cache.block_manager.get_all_sequence_ids(),
        {seq_id: (tuple(info.block_table), info.num_tokens) for seq_id, info in cache.block_manager.sequences.items()},
        tuple(
            (tuple(alloc.free_blocks), dict(alloc.ref_counts), dict(alloc.pin_counts))
            for alloc in cache.block_manager.allocators
        ),
    )


# ---------------------------------------------------------------------------
# LIMIT-KV-1 / DEF-3: negative start_pos is rejected (fixed)
# ---------------------------------------------------------------------------


def test_def3_negative_start_pos_is_rejected_before_any_write():
    """DEF-3 fixed: int and tensor negative ``start_pos`` raise before writing.

    Pre-fix measurements: scalar ``-2, S=1`` wrote position 6; ``-3, S=2``
    wrote 5 and 6; ``-1, S=1`` was a silent no-op; the tensor decode path
    wrapped too. The guard must fire before the overflow check and before any
    cache write, leaving the buffer untouched. Regression counterpart:
    ``tests/core/test_cache_input_guards.py::test_dense_negative_scalar_start_pos_is_rejected_before_write``
    and ``::test_dense_negative_tensor_start_pos_is_rejected_before_write``.
    """
    for start_pos in (-1, -2, -3):
        cache = KVCache(1, 8, 1, 2, device="cpu", dtype=torch.float32)
        with pytest.raises(ValueError, match=KV_GUARD_MESSAGE):
            cache.update_at_indices(torch.tensor([0]), torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2), start_pos)
        assert not bool((cache.k_cache != 0).any()), f"int {start_pos}: a rejected update wrote the buffer"
        assert cache.seq_len == 0

    for positions in (torch.tensor([[-2]]), torch.tensor([[-1]]), torch.tensor([[0, 1, -1, 0]])):
        cache = KVCache(2, 8, 1, 2, device="cpu", dtype=torch.float32)
        seq_len = positions.shape[1]
        k_new = torch.ones(2, 1, seq_len, 2)
        with pytest.raises(ValueError, match=KV_GUARD_MESSAGE):
            cache.update_at_indices(torch.tensor([0, 1]), k_new, k_new, positions)
        assert not bool((cache.k_cache != 0).any()), f"tensor {positions.tolist()}: a rejected update wrote the buffer"

    # Control: a valid scalar/tensor position still writes normally.
    cache = KVCache(1, 8, 1, 2, device="cpu", dtype=torch.float32)
    cache.update_at_indices(torch.tensor([0]), torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 2), 0)
    assert torch.equal(cache.k_cache[0, 0, 0], torch.ones(2))
    cache.update_at_indices(torch.tensor([0]), torch.full((1, 1, 1, 2), 7.0), torch.full((1, 1, 1, 2), 7.0), 2)
    assert torch.equal(cache.k_cache[0, 0, 2], torch.full((2,), 7.0))


def test_def3_compiled_tensor_position_is_rejected(monkeypatch: pytest.MonkeyPatch):
    """KV-9 fixed (1/2): the compile branch raises via ``_check_tensor_all``.

    While ``torch.compiler.is_compiling()`` the guard cannot use ``.item()``
    (it would break graph capture), so it inserts the tensor assertion
    ``torch._check_tensor_all(start_pos >= 0, ...)``. Monkeypatching
    ``is_compiling`` exercises that branch without compiling; the assertion
    still fires eagerly and leaves the buffer untouched.
    """
    cache = KVCache(1, 8, 1, 2, device="cpu", dtype=torch.float32)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="start_pos must be >= 0"):
        cache.update_at_indices(torch.tensor([0]), torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 2), torch.tensor([[-2]]))
    assert not bool((cache.k_cache != 0).any()), "the compiled-branch guard wrote before raising"


def test_def3_real_compiled_graph_rejects_negative_positions():
    """KV-9 fixed (2/2): a real ``torch.compile`` graph raises, not wraps.

    ``backend="eager", fullgraph=True`` captures the whole step, so
    ``_check_tensor_all`` is lowered into the graph. A valid position compiles
    and writes; a negative one raises inside the compiled function. Lead
    counterpart:
    ``tests/core/test_cache_input_guards.py::test_dense_negative_tensor_start_pos_rejected_through_torch_compile``.
    """
    cache = KVCache(1, 8, 1, 2, device="cpu", dtype=torch.float32)
    k = torch.ones(1, 1, 1, 2)

    def step(start_pos: torch.Tensor) -> torch.Tensor:
        cache.update_at_indices(torch.tensor([0]), k, k, start_pos)
        return cache.k_cache.sum()

    compiled = torch.compile(step, backend="eager", fullgraph=True)
    assert float(compiled(torch.tensor([0]))) == 2.0
    with pytest.raises(RuntimeError, match=r"assertion|start_pos"):
        compiled(torch.tensor([-1]))


def test_def3_in_tree_callers_only_supply_non_negative_positions():
    """LIMIT-KV-1 scope proof (P9): engine positions are all non-negative.

    The engine still generates normally with the guard active; the recorded
    position ids are non-negative. The static call-graph argument (only the
    engine produces ``batch_indices``/``position_ids``) is in the report.
    """
    from llm.models.decoder import DecoderModel
    from llm.serving.batch_engine import ContinuousBatchingEngine
    from llm.serving.schemas import GenerationRequest
    from tests.support.tokenizers import StubTokenizer

    torch.manual_seed(0)
    model = DecoderModel(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    model.eval()
    engine = ContinuousBatchingEngine(
        model=model, tokenizer=StubTokenizer(token_ids=[1, 2, 3]), device="cpu", max_batch_size=2, max_seq_len=16
    )
    seen_positions: list[int] = []
    original = engine.model.forward

    def recording_forward(*args, **kwargs):
        position_ids = kwargs.get("position_ids")
        if position_ids is not None:
            seen_positions.extend(int(value) for value in position_ids.flatten().tolist())
        return original(*args, **kwargs)

    engine.model.forward = recording_forward  # type: ignore[method-assign]
    request = GenerationRequest(prompt="abc", max_new_tokens=2, temperature=0.0)
    request.request_id = "limit-kv1"
    engine.generate_request(request)
    assert seen_positions, "the engine path did not reach the attention position ids"
    assert min(seen_positions) >= 0, f"an engine position id was negative: {min(seen_positions)}"


# ---------------------------------------------------------------------------
# LIMIT-PKV-1 / DEF-4: multi-row and per-layer token-count contract (fixed)
# ---------------------------------------------------------------------------


def test_def4_multi_row_update_is_rejected_before_any_state_change():
    """DEF-4a fixed: batch != 1 and k/v shape mismatch are rejected pre-mutation.

    Pre-fix, the rejected call still extended the block table and advanced
    ``num_tokens`` (existing sequence) or created the sequence (new one). The
    guard now runs before ``allocate_sequence``/``extend_sequence``. Regression
    counterpart: ``tests/core/test_cache_input_guards.py::test_paged_multi_row_update_is_rejected_before_any_state_change``,
    ``::test_paged_mismatched_k_and_v_shapes_are_rejected_before_any_state_change``.
    """
    cache = _page_cache()
    rows = torch.ones(1, 2, 1, 2)
    cache.update(0, rows, rows)
    before = _page_snapshot(cache)
    with pytest.raises(ValueError, match="exactly one row"):
        cache.update(0, torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2))
    assert _page_snapshot(cache) == before, "a rejected multi-row update mutated the sequence/block state"

    with pytest.raises(ValueError, match="same shape"):
        cache.update(0, torch.ones(1, 1, 1, 2), torch.ones(1, 2, 1, 2))
    assert _page_snapshot(cache) == before, "a rejected mismatched-shape update mutated state"

    before = _page_snapshot(cache)
    with pytest.raises(ValueError, match="exactly one row"):
        cache.update(9, torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2))
    assert _page_snapshot(cache) == before, "a rejected prefill created a sequence"


def test_def4_mismatched_layer_token_count_is_rejected_before_write():
    """DEF-4b fixed: a later layer must use this step's layer-0 S.

    Pre-fix a mismatching ``S`` silently wrote the shorter layer at
    ``num_tokens - S``, leaving the first token unwritten. The guard fires
    before the write loop; correct layer pairing still works and the bookkeeping
    is cleared on ``free`` (a fresh sequence does not inherit a stale step
    length). Regression counterpart:
    ``tests/core/test_cache_input_guards.py::test_paged_later_layer_with_a_different_token_count_is_rejected``.
    """
    cache = _page_cache()
    layer0_rows = torch.tensor([[[[10.0, 10.0]], [[20.0, 20.0]]]])  # [1, 2, 1, 2]
    cache.update(0, layer0_rows, layer0_rows, layer_idx=0)
    before = _page_snapshot(cache)
    layer1_short = torch.tensor([[[[99.0, 99.0]]]])
    with pytest.raises(ValueError, match=r"layer 1 writes 1 tokens.*layer 0 wrote 2"):
        cache.update(0, layer1_short, layer1_short, layer_idx=1)
    assert _page_snapshot(cache) == before, "a rejected layer write mutated the cache"
    assert not bool(cache.get(0, 0, 2, layer_idx=1)[0].any()), "a rejected layer write wrote K/V"

    # The correct per-layer pairing still writes both layers.
    cache.update(0, layer0_rows, layer0_rows, layer_idx=1)
    assert torch.equal(
        cache.get(0, 0, 2, layer_idx=1)[0].transpose(0, 1).reshape(2, -1),
        layer0_rows[0, :, 0],
    )

    # free() drops the step bookkeeping: a fresh layer 0 with S=1 does not
    # accept a layer 2 write of S=2 (stale S=2 would have made it pass).
    cache.free(0)
    cache.update(0, torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 2), layer_idx=0)
    with pytest.raises(ValueError, match="layer 1 writes 2 tokens"):
        cache.update(0, torch.ones(1, 2, 1, 2), torch.ones(1, 2, 1, 2), layer_idx=1)


# ---------------------------------------------------------------------------
# KV-7: FunctionalKVCache history aliases inputs; batch size is fixed
# ---------------------------------------------------------------------------


def test_kv7_functional_cache_history_aliases_supplied_tensors():
    """KV-7 precondition (not an immutability guarantee): the history stores
    the caller's tensor objects, so mutating one after ``update`` changes later
    returns. The implemented contract is "exactly the concatenation of the
    supplied objects"; callers must treat those tensors as immutable (or pay
    for a defensive clone, which would be O(n) per step).
    """
    cache = FunctionalKVCache(2, 8, 1, 2, device="cpu", dtype=torch.float32)
    first = torch.ones(2, 1, 1, 2)
    cache.update(first, first)
    assert cache.seq_len == 1
    first.fill_(9.0)  # caller violates the immutability precondition AFTER the update
    second = torch.zeros(2, 1, 1, 2)
    history, _ = cache.update(second, second)
    assert float(history[0, 0, 0, 0]) == 9.0, "history did not alias the supplied tensor object"
    assert float(history[0, 0, 1, 0]) == 0.0
    assert cache.seq_len == 2


def test_kv7_functional_cache_rejects_batch_size_change_before_appending():
    """KV-7: batch size is fixed for the cache's lifetime; a change raises in
    ``torch.cat`` BEFORE the history/``seq_len`` are mutated, and a subsequent
    valid update is unaffected.
    """
    cache = FunctionalKVCache(2, 8, 1, 2, device="cpu", dtype=torch.float32)
    first = torch.ones(2, 1, 1, 2)
    cache.update(first, first)
    assert cache.seq_len == 1
    with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
        cache.update(torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 2))
    assert cache.seq_len == 1, "a rejected batch change appended history"
    second = torch.full((2, 1, 1, 2), 3.0)
    history, _ = cache.update(second, second)
    assert cache.seq_len == 2
    assert history.shape == (2, 1, 2, 2)
    assert float(history[0, 0, 0, 0]) == 1.0
    assert float(history[0, 0, 1, 0]) == 3.0


# ---------------------------------------------------------------------------
# LIMIT-BM-1: no rollback after a later-layer allocation failure
# ---------------------------------------------------------------------------


def _layer_state(manager: BlockManager) -> list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]]:
    return [(tuple(alloc.free_blocks), tuple(sorted(alloc.ref_counts.items()))) for alloc in manager.allocators]


def test_limit_bm1_public_operations_never_expose_the_rollback_gap():
    """LIMIT-BM-1 scoping proof: layer lockstep makes the gap unreachable.

    Public operations apply the same allocator calls to every layer, and the
    layers start identical, so an allocation failure happens on the FIRST layer
    and therefore before any later-layer mutation. Here the public path raises
    with both layers and the token count unchanged (all-or-nothing at layer 0),
    while the report's exhaustive manager scan independently proves the layers
    never diverge over its whole alphabet.
    """
    manager = BlockManager(num_blocks=2, block_size=2, num_layers=2)
    manager.allocate_sequence(0, 3)  # both blocks on both layers, no free block left
    assert manager.allocators[0].num_free_blocks == 0
    with pytest.raises(RuntimeError, match="Not enough free blocks"):
        manager.extend_sequence(0, 2)  # 5 tokens -> 3 blocks -> one more block per layer, none free
    assert manager.get_num_tokens(0) == 3
    assert list(manager.get_block_table(0)) == [0, 1]
    states = _layer_state(manager)
    assert states[0] == states[1], "a rejected extension diverged the layer allocators"


def test_limit_bm1_partial_extension_requires_breaking_layer_lockstep():
    """LIMIT-BM-1 gap demonstration; reachable only by mutating private state.

    Draining layer 1's allocator directly (a test-only violation of the lockstep
    invariant) makes ``extend_sequence`` succeed on layer 0 and fail on layer 1:
    the table gains a block while ``num_tokens`` stays unchanged and the layers
    diverge. No public manager operation creates such a pre-state — this test
    is evidence for the *unreachability* proof, not a reachable input.
    """
    manager = BlockManager(num_blocks=2, block_size=2, num_layers=2)
    manager.allocate_sequence(0, 1)  # block 0 both layers, free [1] both layers
    manager.allocators[1].free_blocks.clear()  # force layer 1 to look exhausted: violates lockstep
    with pytest.raises(RuntimeError, match="Not enough free blocks"):
        manager.extend_sequence(0, 2)  # needs one more block on every layer
    assert manager.get_num_tokens(0) == 1, "the extension advanced num_tokens despite raising"
    assert list(manager.get_block_table(0)) == [0, 1], "layer 0 allocated the block before layer 1 failed"
    states = _layer_state(manager)
    assert states[0] != states[1], "the forced divergence did not reproduce the missing-rollback state"


# ---------------------------------------------------------------------------
# LIMIT-FAC-1: from_config and the registry
# ---------------------------------------------------------------------------


def test_limit_fac1_from_config_does_route_through_the_model_registry():
    """LIMIT-FAC-1 resolution: the earlier report claim was wrong.

    ``ModelFactory.from_config`` builds kwargs for the decoder shape and then
    RETURNS ``ModelFactory.build(model_type, **kwargs)``, which resolves through
    ``MODEL_REGISTRY.get``. A replaced ``"decoder"`` builder therefore IS used;
    the previous "bypasses the registry" limitation was a misreading and is
    corrected in the report. See proof P8.
    """
    original = MODEL_REGISTRY.get("decoder")
    marker = object()
    captured: dict[str, object] = {}

    def probe(**kwargs: object) -> object:
        captured.update(kwargs)
        return marker

    MODEL_REGISTRY.replace("decoder", probe)
    try:
        config = ModelConfig(vocab_size=16, hidden_size=8, num_layers=1, num_heads=2, max_seq_len=8)
        assert ModelFactory.from_config(config) is marker, "from_config bypassed the registry builder"
        assert captured.get("hidden_size") == 8
        assert captured.get("max_seq_len") == 8
    finally:
        MODEL_REGISTRY.replace("decoder", original)
    assert MODEL_REGISTRY.get("decoder") is original


# ---------------------------------------------------------------------------
# LIMIT-SMP-1 / DEF-5: non-finite logits rejected, -inf masks allowed (fixed)
# ---------------------------------------------------------------------------


def test_def5_non_finite_logits_are_rejected_and_inf_masks_are_allowed():
    """DEF-5 fixed: NaN/+inf/all -inf rows raise; a -inf mask entry is legal.

    The original counterexample: greedy returned 0 for
    ``[nan, 1, 2]``/``[inf, 1, 2]``/all-``-inf`` without an error, and the
    sampling path died later in ``torch.multinomial``. The fix must reject
    those BEFORE a token is emitted, while keeping the ``-inf`` sentinel that
    ``mask_undecodable_logits`` and the engine's pad-token mask legitimately
    apply (a guard that rejects every ``-inf`` breaks every generation request
    with a pad token). Regression counterpart:
    ``tests/inference/test_sampling_nonfinite_logits.py::test_greedy_sampling_refuses_non_finite_logits``,
    ``::test_sampling_probs_refuses_non_finite_logits``,
    ``::test_finite_logits_still_sample_and_greedy_returns_argmax``.
    """
    non_finite_rows = {
        "nan": (torch.tensor([float("nan"), 1.0, 2.0]), r"NaN or \+inf"),
        "pos_inf": (torch.tensor([float("inf"), 1.0, 2.0]), r"NaN or \+inf"),
        "all_neg_inf": (torch.full((3,), float("-inf")), r"finite entry"),
    }
    for logits, message in non_finite_rows.values():
        with pytest.raises(ValueError, match=message):
            sample_next_token(logits, temperature=0.0)
        with pytest.raises(ValueError, match=message):
            sample_next_token(logits)
        with pytest.raises(ValueError, match=message):
            sampling_probs(logits)

    # A -inf MASK entry is not a non-finite failure: the distribution is
    # renormalised over the finite entries and the masked id keeps zero mass.
    masked = torch.tensor([float("-inf"), 1.0, 2.0, 0.0])
    probs = sampling_probs(masked)
    assert torch.isfinite(probs).all()
    assert probs[0] == 0
    assert torch.isclose(probs.sum(), torch.tensor(1.0))
    assert sample_next_token(masked) in (1, 2)

    # The pad/undecodable masking helpers feed exactly such vectors into the
    # sampler; they must remain sampleable.
    pad_masked = torch.zeros(6)
    pad_masked[0] = float("-inf")
    assert torch.isclose(sampling_probs(pad_masked).sum(), torch.tensor(1.0))
    tail_masked = torch.zeros(6)
    mask_undecodable_logits(tail_masked, 4)
    tail_probs = sampling_probs(tail_masked)
    assert torch.isclose(tail_probs.sum(), torch.tensor(1.0))
    assert int((tail_probs > 0).sum()) == 4
    assert sample_next_token(tail_masked, temperature=0.0) < 4

    # Control: finite logits keep their argmax / sampling behaviour.
    assert sample_next_token(torch.tensor([0.1, 5.0, 2.0]), temperature=0.0) == 1
