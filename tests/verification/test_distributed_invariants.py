"""Invariants for the distributed layout / gradient-clipping helpers.

Evidence for DIST-1..DIST-5 in ``docs/verification/invariants.md``.

The layout helpers are pure integer arithmetic, so the tests enumerate every
small valid factorization and every rank: `rank <-> (dp, pp, tp)` must be a
bijection, each group family must partition the world exactly once, and the
ZeRO round-robin owner map must be a balanced partition. The clipping helper is
checked against the single-process reference (``torch.nn.utils.clip_grad_norm_``)
and against the closed-form scale factor.

Run with::

    uv run --frozen pytest tests/verification/test_distributed_invariants.py -q
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from llm.training.distributed.parallel import (
    clip_grad_norm_tp,
    three_d_groups,
    three_d_layout,
    three_d_rank_groups,
    tp_dp_layout,
)
from llm.training.distributed.zero import _owner_of

pytestmark = pytest.mark.quick


def _factor_triples(world_size: int) -> list[tuple[int, int, int]]:
    triples = []
    for dp in range(1, world_size + 1):
        for pp in range(1, world_size + 1):
            if world_size % (dp * pp) != 0:
                continue
            tp = world_size // (dp * pp)
            triples.append((dp, pp, tp))
    return triples


# ---------------------------------------------------------------------------
# DIST-1: tp_dp_layout is a rank <-> coordinate bijection
# ---------------------------------------------------------------------------


def test_tp_dp_layout_is_a_bijection_and_rejects_invalid_shapes():
    """DIST-1: row-major ``[DP][TP]`` mapping is a bijection for divisors.

    ``rank = dp_rank * tp_size + tp_rank`` with ``dp_rank, tp_rank =
    divmod(rank, tp_size)``; ``divmod`` is a bijection on ``range(world_size)``
    for any positive ``tp_size``, and the guards reject shapes that cannot tile
    the world. Enumerated over every small world size and divisor.
    """
    for world_size in range(1, 13):
        for tp_size in [d for d in range(1, world_size + 1) if world_size % d == 0]:
            seen: set[tuple[int, int]] = set()
            for rank in range(world_size):
                resolved_tp, dp_size, dp_rank, tp_rank = tp_dp_layout(world_size, tp_size, rank)
                assert resolved_tp == tp_size
                assert dp_size == world_size // tp_size
                assert dp_rank == rank // tp_size
                assert tp_rank == rank % tp_size
                assert rank == dp_rank * tp_size + tp_rank
                assert (dp_rank, tp_rank) not in seen, "two ranks share one 2D coordinate"
                seen.add((dp_rank, tp_rank))
            assert seen == {(d, t) for d in range(world_size // tp_size) for t in range(tp_size)}

        # ``tp_size <= 0`` / ``None`` means "whole world is one TP group".
        assert tp_dp_layout(world_size, None, 0) == (world_size, 1, 0, 0)
        assert tp_dp_layout(world_size, 0, 0) == (world_size, 1, 0, 0)
        assert tp_dp_layout(world_size, -3, 0) == (world_size, 1, 0, 0)

    with pytest.raises(ValueError, match="cannot exceed"):
        tp_dp_layout(4, 8, 0)
    with pytest.raises(ValueError, match="must divide"):
        tp_dp_layout(6, 4, 0)


# ---------------------------------------------------------------------------
# DIST-2: three_d_layout is a rank <-> coordinate bijection
# ---------------------------------------------------------------------------


def test_three_d_layout_is_a_bijection_and_rejects_non_tiling_grids():
    """DIST-2: ``rank = ((dp_rank * pp_size) + pp_rank) * tp_size + tp_rank``.

    Enumerated over every small world size and every factor triple. Invalid
    products must be rejected before any rank mapping (every rank must agree on
    one grid); ``None``/``0``/negative extents collapse to 1.
    """
    for world_size in range(1, 13):
        for dp, pp, tp in _factor_triples(world_size):
            seen: set[tuple[int, int, int]] = set()
            for rank in range(world_size):
                resolved = three_d_layout(world_size, dp, pp, tp, rank)
                actual_dp, actual_pp, actual_tp, dp_rank, pp_rank, tp_rank = resolved
                assert (actual_dp, actual_pp, actual_tp) == (dp, pp, tp)
                assert rank == ((dp_rank * pp) + pp_rank) * tp + tp_rank
                assert (dp_rank, pp_rank, tp_rank) not in seen
                seen.add((dp_rank, pp_rank, tp_rank))
            assert seen == {(d, p, t) for d in range(dp) for p in range(pp) for t in range(tp)}

        for bad in ((2, 2, world_size + 1), (world_size + 1, 1, 1)):
            if bad[0] * bad[1] * bad[2] != world_size:
                with pytest.raises(ValueError, match="must tile"):
                    three_d_layout(world_size, *bad, 0)

        # 0/None/negative extents collapse to 1 and must still tile the world.
        norm = (max(1, 1), max(1, 1), max(1, world_size))
        assert three_d_layout(world_size, 0, None, world_size, 0)[:3] == norm


# ---------------------------------------------------------------------------
# DIST-3: group families partition the world exactly once
# ---------------------------------------------------------------------------


def test_three_d_groups_partition_every_axis_and_match_rank_membership():
    """DIST-3: each of TP / PP / DP group families is a partition of the world.

    For every valid small factor triple: the union of each family is
    ``range(world_size)``, groups are pairwise disjoint, group sizes/counts are
    ``tp``/``dp*pp`` (TP), ``pp*tp``/``dp`` (PP), ``dp``/``pp*tp`` (DP), and
    ``three_d_rank_groups`` returns exactly the family members that contain the
    rank (each rank appears in one group per family).
    """
    for world_size in range(1, 13):
        for dp, pp, tp in _factor_triples(world_size):
            tp_groups, pp_groups, dp_groups = three_d_groups(world_size, dp, pp, tp)
            families = {
                "tp": (tp_groups, tp, dp * pp),
                "pp": (pp_groups, pp * tp, dp),
                "dp": (dp_groups, dp, pp * tp),
            }
            for name, (groups, size, count) in families.items():
                assert len(groups) == count, f"{name}: wrong group count for {(dp, pp, tp)}"
                assert all(len(group) == size for group in groups)
                flat = [rank for group in groups for rank in group]
                assert sorted(flat) == list(range(world_size)), f"{name}: families do not partition the world"
                assert len(flat) == len(set(flat)), f"{name}: a rank appears twice in one family"

            for rank in range(world_size):
                membership = three_d_rank_groups(world_size, dp, pp, tp, rank)
                _d, _p, _t, dp_rank, pp_rank, tp_rank, tp_group, pp_group, dp_group = membership
                assert rank in tp_group
                assert rank in pp_group
                assert rank in dp_group
                assert tp_group == tp_groups[dp_rank * pp + pp_rank]
                assert pp_group == pp_groups[dp_rank]
                assert dp_group == dp_groups[pp_rank * tp + tp_rank]


# ---------------------------------------------------------------------------
# DIST-4: ZeRO round-robin ownership is a balanced partition
# ---------------------------------------------------------------------------


def test_zero_owner_round_robin_is_a_balanced_partition():
    """DIST-4: ``owner(i) = i % world_size`` partitions flat parameters evenly.

    Every index has exactly one owner in ``range(world_size)``; owner sizes for
    ``n`` parameters differ by at most one (floor/ceil of ``n / world_size``).
    Enumerated over a finite grid of world sizes and parameter counts.
    """
    for world_size in range(1, 9):
        for num_params in range(0, 41):
            counts = [0] * world_size
            for index in range(num_params):
                owner = _owner_of(index, world_size)
                assert 0 <= owner < world_size
                counts[owner] += 1
            assert sum(counts) == num_params
            assert max(counts) - min(counts) <= 1, f"unbalanced shard for {world_size=} {num_params=}"
            assert math.floor(num_params / world_size) <= min(counts)
            assert max(counts) <= math.ceil(num_params / world_size)


# ---------------------------------------------------------------------------
# DIST-5: gradient clipping uses the global norm and the closed-form factor
# ---------------------------------------------------------------------------


def _make_model_with_grads(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter)
    return model


def _grad_norm(model: nn.Module) -> torch.Tensor:
    return torch.sqrt(
        sum((parameter.grad.float() ** 2).sum() for parameter in model.parameters() if parameter.grad is not None)
    )


def test_clip_grad_norm_tp_matches_the_single_process_reference():
    """DIST-5: ``group=None`` clips with the plain full-model L2 norm.

    The returned value is the norm BEFORE clipping; when it exceeds
    ``max_norm`` every gradient is multiplied by the closed-form factor
    ``max_norm / (norm + eps)``, so the post-clip norm is
    ``norm * max_norm / (norm + eps) < max_norm``; below the threshold the
    gradients are untouched. A non-finite gradient poisons the returned norm so
    the engine's ``isfinite`` skip check fires.
    """
    model = _make_model_with_grads()
    before = [parameter.grad.clone() for parameter in model.parameters()]
    reference_norm = _grad_norm(model)
    norm = clip_grad_norm_tp(model, max_norm=reference_norm + 1.0, eps=1e-6)
    assert torch.allclose(norm, reference_norm, atol=1e-5)
    for parameter, original in zip(model.parameters(), before, strict=True):
        assert torch.equal(parameter.grad, original), "gradients were clipped below the threshold"

    model = _make_model_with_grads(seed=1)
    before = [parameter.grad.clone() for parameter in model.parameters()]
    reference_norm = _grad_norm(model)
    max_norm = float(reference_norm) / 3.0
    norm = clip_grad_norm_tp(model, max_norm=max_norm, eps=1e-6)
    assert torch.allclose(norm, reference_norm, atol=1e-5)
    factor = max_norm / (float(reference_norm) + 1e-6)
    for parameter, original in zip(model.parameters(), before, strict=True):
        assert torch.allclose(parameter.grad, original * factor, atol=1e-6)
    assert float(_grad_norm(model)) <= max_norm * (1 + 1e-6)

    # No gradients at all: a zero norm, no crash.
    bare = nn.Linear(2, 2)
    assert float(clip_grad_norm_tp(bare, max_norm=1.0)) == 0.0

    # A non-finite gradient propagates into the returned norm (skip signal).
    model = _make_model_with_grads(seed=2)
    next(model.parameters()).grad[0, 0] = float("nan")
    poisoned = clip_grad_norm_tp(model, max_norm=1.0)
    assert not bool(torch.isfinite(poisoned)), "a non-finite gradient did not poison the norm"
