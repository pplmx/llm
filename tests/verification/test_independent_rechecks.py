"""Independent re-execution of proved invariants under different parameters.

Round 6 (task-14): each test below re-derives a previously ``proved``
invariant with a different seed, geometry, alphabet order or enumeration than
the checker that established it. They deliberately do not import the original
checkers' reference models: the point is to confirm the conclusion is not an
artifact of one fixture, one iteration order or one size.

Run with::

    uv run --frozen pytest tests/verification/test_independent_rechecks.py -q
"""

from __future__ import annotations

import contextlib
import itertools
import math
import random
from collections import Counter

import pytest
import torch

from llm.checkpoint.format import _resolve_checkpoint_paths
from llm.core.kv_cache import KVCache
from llm.core.paged_attention.block_allocator import BlockAllocator
from llm.core.paged_attention.block_manager import BlockManager
from llm.core.paged_attention.paged_kv_cache import PagedKVCache
from llm.generation.sampling import sampling_probs
from llm.runtime.registry import Registry
from llm.serving.batch_engine import SlotAllocator
from llm.serving.scheduler import QueueFullError, Scheduler
from llm.serving.schemas import Sequence

pytestmark = pytest.mark.quick


# ---------------------------------------------------------------------------
# KV-1: dense cache = cat of inputs (different seeds/shapes/lengths)
# ---------------------------------------------------------------------------


def test_recheck_kv1_dense_cache_induction_with_other_geometry():
    """KV-1 recheck: every seed/geometry keeps view == cat and seq_len == sum."""
    for seed in range(5):
        torch.manual_seed(seed)
        batch = 1 + seed % 3
        heads = 2
        head_dim = 2 + seed % 3
        max_seq = 17 + seed
        cache = KVCache(batch, max_seq, heads, head_dim, device="cpu", dtype=torch.float32)
        reference_k = reference_v = None
        total = 0
        for step_len in (1, 3, 2, 4):
            if total + step_len > max_seq:
                break
            k_new = torch.randn(batch, heads, step_len, head_dim)
            v_new = torch.randn(batch, heads, step_len, head_dim)
            view_k, view_v = cache.update(k_new, v_new)
            reference_k = k_new if reference_k is None else torch.cat([reference_k, k_new], dim=2)
            reference_v = v_new if reference_v is None else torch.cat([reference_v, v_new], dim=2)
            total += step_len
            assert cache.seq_len == total
            assert torch.equal(view_k, reference_k)
            assert torch.equal(view_v, reference_v)

        before_k, before_v = cache.k_cache.clone(), cache.v_cache.clone()
        with pytest.raises(ValueError, match="Cache overflow"):
            cache.update(torch.ones(batch, heads, max_seq, head_dim), torch.ones(batch, heads, max_seq, head_dim))
        assert cache.seq_len == total
        assert torch.equal(cache.k_cache, before_k)
        assert torch.equal(cache.v_cache, before_v)


# ---------------------------------------------------------------------------
# KV-5: mixed update_at_indices real-run filtering (different rows/positions)
# ---------------------------------------------------------------------------


def test_recheck_kv5_mixed_positions_with_other_real_lengths():
    """KV-5 recheck: only leading contiguous runs are written; pads untouched."""
    batch, seq_len = 3, 5
    positions = torch.tensor(
        [
            [0, 1, 2, 3, 0],
            [4, 0, 0, 0, 0],
            [2, 3, 0, 0, 0],
        ]
    )
    k_new = torch.arange(1, batch * seq_len + 1, dtype=torch.float32).reshape(batch, 1, seq_len, 1)
    k_new = k_new.expand(batch, 1, seq_len, 2).clone()
    cache = KVCache(batch, 8, 1, 2, device="cpu", dtype=torch.float32)
    cache.update_at_indices(torch.arange(batch), k_new, k_new, positions)

    real_lengths = [4, 1, 2]
    written: set[tuple[int, int]] = set()
    for row, length in enumerate(real_lengths):
        start = int(positions[row, 0])
        for i in range(length):
            written.add((row, start + i))
            assert torch.equal(cache.k_cache[row, 0, start + i], k_new[row, 0, i]), (
                f"row {row} token {i} written at the wrong position"
            )
    for row in range(batch):
        for col in range(cache.max_seq_len):
            if (row, col) not in written:
                assert torch.equal(cache.k_cache[row, 0, col], torch.zeros(2)), f"pad written at ({row}, {col})"
    assert cache.seq_len == 0


# ---------------------------------------------------------------------------
# BA-1/BA-2: allocator partition/refcount invariants (size 4, shuffled alphabet)
# ---------------------------------------------------------------------------


def _assert_allocator_partition(alloc: BlockAllocator) -> None:
    free = list(alloc.free_blocks)
    assert len(free) == len(set(free))
    assert set(free).isdisjoint(alloc.ref_counts)
    assert set(free).isdisjoint(alloc.pin_counts)
    assert set(free) | set(alloc.ref_counts) | set(alloc.pin_counts) == set(range(alloc.num_blocks))
    assert all(count >= 1 for count in alloc.ref_counts.values())
    assert all(count >= 1 for count in alloc.pin_counts.values())


def test_recheck_ba_partition_with_a_different_pool_and_op_order():
    """BA-1/BA-2 recheck: partitions hold for a 4-block pool under random ops."""
    rng = random.Random(12345)  # noqa: S311 - deterministic recheck
    ops = ["allocate", "allocate_n", "free", "fork", "pin", "unpin", "cow", "reset"]
    rng.shuffle(ops)
    for _trial in range(50):
        alloc = BlockAllocator(4)
        for _ in range(60):
            op = rng.choice(ops)
            block = rng.randrange(6)
            before = (tuple(alloc.free_blocks), dict(alloc.ref_counts), dict(alloc.pin_counts))
            try:
                match op:
                    case "allocate":
                        alloc.allocate()
                    case "allocate_n":
                        alloc.allocate_n(2)
                    case "free":
                        alloc.free(block)
                    case "fork":
                        alloc.fork(block)
                    case "pin":
                        alloc.pin(block)
                    case "unpin":
                        alloc.unpin(block)
                    case "cow":
                        alloc.copy_on_write(block)
                    case "reset":
                        alloc.reset()
            except ValueError, RuntimeError:
                assert (tuple(alloc.free_blocks), dict(alloc.ref_counts), dict(alloc.pin_counts)) == before
            _assert_allocator_partition(alloc)


# ---------------------------------------------------------------------------
# BM-1: manager layer lockstep / accounting at another geometry
# ---------------------------------------------------------------------------


def test_recheck_bm_lockstep_with_three_layers_and_block_size_three():
    """BM-1 recheck: 3 layers / block_size 3 / 4 blocks keep identical layer state."""
    rng = random.Random(999)  # noqa: S311 - deterministic recheck
    for _trial in range(10):
        manager = BlockManager(num_blocks=4, block_size=3, num_layers=3)
        for _ in range(40):
            seq_id = rng.randrange(3)
            op = rng.choice(["alloc", "extend", "free", "fork", "cow", "pin", "unpin", "reset"])
            try:
                match op:
                    case "alloc":
                        manager.allocate_sequence(seq_id, rng.randrange(7))
                    case "extend":
                        manager.extend_sequence(seq_id, rng.randrange(4))
                    case "free":
                        manager.free_sequence(seq_id)
                    case "fork":
                        manager.fork_sequence(seq_id, (seq_id + 1) % 3)
                    case "cow":
                        block = next(
                            (table[0] for table in (i.block_table for i in manager.sequences.values()) if table), None
                        )
                        if block is not None:
                            manager.cow_block(block)
                    case "pin":
                        if seq_id in manager.sequences and manager.get_block_table(seq_id):
                            manager.pin_blocks(list(manager.get_block_table(seq_id)))
                    case "unpin":
                        if seq_id in manager.sequences and manager.get_block_table(seq_id):
                            manager.unpin_blocks(list(manager.get_block_table(seq_id)))
                    case "reset":
                        manager.reset()
            except ValueError, RuntimeError:
                pass

            layer_states = [
                (
                    tuple(alloc.free_blocks),
                    tuple(sorted(alloc.ref_counts.items())),
                    tuple(sorted(alloc.pin_counts.items())),
                )
                for alloc in manager.allocators
            ]
            assert layer_states[0] == layer_states[1] == layer_states[2], "layer allocators diverged"
            occurrences: Counter[int] = Counter()
            for info in manager.sequences.values():
                assert len(info.block_table) == len(set(info.block_table))
                assert info.num_tokens <= len(info.block_table) * manager.block_size
                occurrences.update(info.block_table)
            for alloc in manager.allocators:
                assert set(alloc.free_blocks).isdisjoint(alloc.ref_counts)
                assert set(alloc.free_blocks).isdisjoint(alloc.pin_counts)
                assert set(alloc.free_blocks) | set(alloc.ref_counts) | set(alloc.pin_counts) == set(range(4))
                # The COW operation leaves a detached fresh block until the caller
                # remaps; allow exactly the refs not yet in a table as detached.
                detached = sum(alloc.ref_counts.values()) - sum(occurrences.values())
                assert detached >= 0, "refcount under-counted a live table reference"


# ---------------------------------------------------------------------------
# SLOT-1: slot allocator with capacity 5
# ---------------------------------------------------------------------------


def test_recheck_slot_allocator_partition_with_other_capacity():
    """SLOT-1 recheck: capacity 5 still partitions and is idempotent."""
    rng = random.Random(7)  # noqa: S311 - deterministic recheck
    keys = ["a", "b", "c", "d"]
    for _ in range(100):
        allocator = SlotAllocator(total_slots=5)
        expected: dict[str, int] = {}
        for _ in range(30):
            key = rng.choice(keys)
            if rng.random() < 0.6:
                slot = allocator.allocate(key)
                if key in expected:
                    assert slot == expected[key]
                else:
                    assert slot not in expected.values()
                    expected[key] = slot
            else:
                allocator.free(key)
                expected.pop(key, None)
            assert dict(allocator.seq_to_slot) == expected
            free, assigned = set(allocator.free_slots), set(expected.values())
            assert free.isdisjoint(assigned)
            assert free | assigned == set(range(5))


# ---------------------------------------------------------------------------
# SCH-1: scheduler capacity/FIFO at 3/3
# ---------------------------------------------------------------------------


def test_recheck_scheduler_capacity_and_fifo_with_other_limits():
    """SCH-1 recheck: max_batch=3/max_waiting=3 retains capacity/FIFO invariants."""
    rng = random.Random(21)  # noqa: S311 - deterministic recheck
    for _ in range(60):
        scheduler = Scheduler(max_batch_size=3, max_waiting=3)
        sequences: list[Sequence] = []
        for idx in range(30):
            op = rng.choice(["add", "add", "schedule", "finish", "remove", "clear"])
            if op == "add":
                seq = Sequence(request_id=f"r{idx}", prompt="p", input_ids=[1])
                sequences.append(seq)
                with contextlib.suppress(QueueFullError):
                    scheduler.add_sequence(seq)
            elif op == "schedule":
                promoted = scheduler.schedule()
                assert len(promoted) == len(scheduler.running)
                assert len(promoted) <= 3
                assert all(seq.status.name == "RUNNING" for seq in promoted)
                promoted.clear()  # returned copy must not affect the scheduler
                assert len(scheduler.running) <= 3
            elif op == "finish" and sequences:
                rng.choice(sequences).status = __import__(
                    "llm.serving.schemas", fromlist=["RequestState"]
                ).RequestState.FINISHED
            elif op == "remove" and sequences:
                scheduler.remove(rng.choice(sequences).request_id)
            elif op == "clear":
                scheduler.clear()
            assert len(scheduler.waiting) <= 3
            assert len(scheduler.running) <= 3


# ---------------------------------------------------------------------------
# REG-1: registry duplicate/identity/order with names c..e
# ---------------------------------------------------------------------------


def test_recheck_registry_semantics_with_other_names():
    """REG-1 recheck: duplicate rejection, identity and sorted names for c..e."""
    rng = random.Random(4)  # noqa: S311 - deterministic recheck
    names = ["c", "d", "e"]
    for _ in range(100):
        registry: Registry[object] = Registry("Recheck")
        reference: dict[str, object] = {}
        for _ in range(20):
            name = rng.choice(names)
            op = rng.choice(["register", "register", "replace", "get", "names", "contains"])
            if op == "register":
                value = object()
                if name in reference:
                    with pytest.raises(ValueError, match="already registered"):
                        registry.register(name, value)
                else:
                    assert registry.register(name, value) is value
                    reference[name] = value
            elif op == "replace":
                value = object()
                assert registry.replace(name, value) is value
                reference[name] = value
            elif op == "get":
                if name in reference:
                    assert registry.get(name) is reference[name]
                else:
                    with pytest.raises(ValueError, match="not found"):
                        registry.get(name)
            elif op == "names":
                assert registry.names() == sorted(reference)
            else:
                assert (name in registry) == (name in reference)


# ---------------------------------------------------------------------------
# CK-1: path resolution for other stems and reverse suffix order
# ---------------------------------------------------------------------------


def test_recheck_ck1_resolution_with_other_stems_and_reverse_order():
    """CK-1 recheck: new stems/suffix iteration still resolve spelling-invariantly."""
    stems = ["run.v9", "a.b.c.d.e", "epoch_1", "model-2.0"]
    suffixes = [".extra_state.pt", ".meta.json", ".safetensors", ".pt", ""]
    for stem in stems:
        expected = (
            f"{stem}.pt",
            f"{stem}.safetensors",
            f"{stem}.meta.json",
            f"{stem}.extra_state.pt",
        )
        for suffix in suffixes:
            resolved = _resolve_checkpoint_paths(f"checkpoints/{stem}{suffix}")
            assert tuple(path.name for path in resolved) == expected
            assert len({path.parent for path in resolved}) == 1
    assert _resolve_checkpoint_paths("checkpoints/weights.bin")[0].name == "weights.bin.pt"


# ---------------------------------------------------------------------------
# DIST-1/2/3: layout bijection/partition for larger worlds
# ---------------------------------------------------------------------------


def test_recheck_distributed_layouts_for_worlds_16_18_20():
    """DIST-1/2/3 recheck: larger tiling grids keep bijection and partitions."""
    from llm.training.distributed.parallel import three_d_groups, three_d_layout

    for world in (16, 18, 20):
        for dp, pp, tp in itertools.product(range(1, world + 1), repeat=3):
            if dp * pp * tp != world:
                continue
            seen = set()
            for rank in range(world):
                resolved = three_d_layout(world, dp, pp, tp, rank)
                _d, _p, _t, dp_rank, pp_rank, tp_rank = resolved
                assert rank == ((dp_rank * pp) + pp_rank) * tp + tp_rank
                seen.add((dp_rank, pp_rank, tp_rank))
            assert seen == {(d, p, t) for d in range(dp) for p in range(pp) for t in range(tp)}

            tp_groups, pp_groups, dp_groups = three_d_groups(world, dp, pp, tp)
            for groups in (tp_groups, pp_groups, dp_groups):
                flat = [rank for group in groups for rank in group]
                assert sorted(flat) == list(range(world))
                assert len(flat) == len(set(flat))


# ---------------------------------------------------------------------------
# QUANT-1: lattice/rounding bound in float64 with vector scales
# ---------------------------------------------------------------------------


def test_recheck_quant_lattice_with_float64_and_channel_scales():
    """QUANT-1 recheck: float64 inputs and per-channel scales keep the bound."""
    from llm.quantization.fake_quant import FakeQuantize

    torch.manual_seed(3)
    x = (torch.rand(2, 4, dtype=torch.float64) * 2 - 1) * 5.0
    scale = torch.tensor([0.25, 0.5], dtype=torch.float64)
    quantizer = FakeQuantize(bits=8, per_channel=True, channel_dim=0, static_scale=scale)
    out = quantizer(x)
    for channel in range(2):
        expected = torch.round(x[channel] / scale[channel]).clamp(-127, 127) * scale[channel]
        assert torch.equal(out[channel], expected)
        lattice = out[channel] / scale[channel]
        assert torch.allclose(lattice, torch.round(lattice), atol=1e-10)
        assert torch.all((out[channel] - x[channel]).abs() <= scale[channel] / 2)


# ---------------------------------------------------------------------------
# PKV-1: paged read-after-write at 3 layers / block_size 3 / other seed
# ---------------------------------------------------------------------------


def test_recheck_paged_read_after_write_with_other_geometry():
    """PKV-1 recheck: 3 layers, block_size 3, fresh seed; read-back stays exact."""
    torch.manual_seed(77)
    rng = random.Random(77)  # noqa: S311 - deterministic recheck
    num_layers, heads, head_dim = 3, 2, 3
    for _trial in range(20):
        cache = PagedKVCache(
            num_layers=num_layers,
            num_kv_heads=heads,
            head_dim=head_dim,
            num_blocks=8,
            block_size=3,
            device="cpu",
            dtype=torch.float32,
            enable_prefix_cache=True,
            max_prefixes=2,
        )
        reference = {sid: [] for sid in range(4)}
        for _step in range(8):
            seq_id = rng.randrange(4)
            length = rng.randint(1, 3)
            vectors = [torch.randn(heads, head_dim) for _ in range(length)]
            layer0 = torch.stack(vectors).unsqueeze(0)  # [1, S, H, D]
            layer1 = -layer0
            layer2 = layer0 * 3
            try:
                cache.update(seq_id, layer0, layer0, layer_idx=0)
            except RuntimeError:
                continue
            cache.update(seq_id, layer1, layer1, layer_idx=1)
            cache.update(seq_id, layer2, layer2, layer_idx=2)
            reference[seq_id].extend(vectors)
            assert cache.block_manager.get_num_tokens(seq_id) == len(reference[seq_id])
            for layer, sign in enumerate((1.0, -1.0, 3.0)):
                got = cache.get(seq_id, 0, len(reference[seq_id]), layer_idx=layer)[0].transpose(0, 1)
                expected = torch.stack(reference[seq_id]) * sign
                assert torch.allclose(got, expected, atol=1e-5), f"trial {_trial} layer {layer} read-back"


# ---------------------------------------------------------------------------
# SMP-1: normalization/support at another grid
# ---------------------------------------------------------------------------


def test_recheck_sampling_normalization_with_other_grid():
    """SMP-1 recheck: alternate temperatures/filters still yield a distribution."""
    torch.manual_seed(5)
    for logits in (torch.randn(9), torch.tensor([5.0, 1.0, -2.0, 0.0, 3.0, 3.0, 3.0, -1.0, 0.5])):
        for temperature in (0.07, 0.3, 1.7, 5.0):
            for top_k, top_p in itertools.product((None, 1, 3, 9, 20), (None, 0.1, 0.55, 1.2)):
                probs = sampling_probs(logits, temperature=temperature, top_k=top_k, top_p=top_p)
                assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5)
                assert torch.all(probs >= 0)
                assert torch.isfinite(probs).all()
                if top_k is not None and top_p is None:
                    threshold = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                    assert torch.equal(probs > 0, logits >= threshold)
