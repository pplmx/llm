"""Property tests for MoE routing, the prefix cache, AWQ grouping and early stopping.

Bugs (all ``example-guard`` records converted in round 14):

* ``bbb3a27a`` — ``routing_fractions`` skipped the ``gate_logits.shape[1] != num_experts``
  check its sibling ``mean_dispatch_probability`` already had, so a mismatch returned a
  plausible-looking wrong vector (extra phantom experts, or a short sum) instead of raising.
* ``d6c4e734`` — ``PrefixCache.add`` evicted the LRU entry whenever the cache was at
  capacity, even when the hash was already present: an in-place overwrite does not grow the
  cache, so registering a shared prefix dropped an unrelated entry.
* ``f75ad62e`` — ``PagedKVCache.add_prefix`` stored the caller's block_ids list by
  reference; the owner's later decode ``extend_sequence`` grows that live list, so the
  cached prefix described decode blocks too. It must snapshot the input.
* ``de58f023`` — ``_group_quantize_dequant`` iterated ``range(in_f // group_size)``, so a
  group size that does not divide the row left every trailing column at zero; slicing to
  ``in_f`` quantizes the whole row.
* ``c14a56c0`` — ``EarlyStopping._check_mode`` mutated ``self.min_delta`` in place
  (``*= -1``), so a second resolution flipped the improvement threshold sign back.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.moe.load_balance import routing_fractions
from llm.core.paged_attention.paged_kv_cache import PagedKVCache, PrefixCache
from llm.quantization.awq import _group_quantize_dequant
from llm.training.core.callbacks import EarlyStopping


@st.composite
def _mismatched_gate(draw: st.DrawFn) -> tuple[int, int, int]:
    tokens = draw(st.integers(min_value=1, max_value=16))
    logits_experts = draw(st.integers(min_value=1, max_value=6))
    num_experts = draw(st.integers(min_value=1, max_value=8).filter(lambda n: n != logits_experts))
    return tokens, logits_experts, num_experts


@settings(max_examples=50, deadline=None)
@given(spec=_mismatched_gate())
def test_routing_fractions_refuses_a_width_that_disagrees_with_the_logits(spec: tuple[int, int, int]) -> None:
    """A num_experts that disagrees with the logits width is refused, both directions.

    The fixed version raises ValueError for every mismatch; the unfixed version returns
    a vector of the requested/observed length (six phantom experts for a 4-wide gate
    with ``num_experts=6``, or four entries summing to 0.75 with ``num_experts=2``).
    """
    tokens, logits_experts, num_experts = spec
    gate = torch.randn(tokens, logits_experts)
    with pytest.raises(ValueError, match="gate_logits experts"):
        routing_fractions(gate, num_experts)


@settings(max_examples=30, deadline=None)
@given(
    tokens=st.integers(min_value=4, max_value=8),
    experts=st.integers(min_value=1, max_value=6),
)
def test_routing_fractions_returns_one_slice_per_gate_column_that_sums_to_one(tokens: int, experts: int) -> None:
    """When the width agrees, every expert gets a fraction and the fractions sum to 1."""
    gate = torch.randn(tokens, experts)
    fracs = routing_fractions(gate, experts)
    assert fracs.shape == (experts,)
    assert torch.allclose(fracs.sum(), torch.ones(()), atol=1e-6)


@settings(max_examples=40, deadline=None)
@given(
    max_prefixes=st.integers(min_value=2, max_value=5),
    new_blocks=st.lists(st.integers(min_value=0, max_value=99), min_size=1, max_size=3),
)
def test_an_overwrite_at_capacity_evicts_no_unrelated_entry(max_prefixes: int, new_blocks: list[int]) -> None:
    """Re-adding an existing hash replaces in place and must not shrink the cache.

    The buggy size-only guard popped the LRU entry before re-inserting the existing key,
    losing an unrelated prefix and leaving ``max_prefixes - 1`` entries.
    """
    cache = PrefixCache(max_prefixes=max_prefixes)
    hashes = [f"h{i}" for i in range(max_prefixes)]
    for index, name in enumerate(hashes):
        cache.add(name, [index])

    cache.add(hashes[-1], new_blocks)

    assert list(cache.cache) == hashes
    assert cache.cache[hashes[-1]] == new_blocks


@settings(max_examples=30, deadline=None)
@given(
    max_prefixes=st.integers(min_value=2, max_value=4),
    extra_blocks=st.lists(st.integers(min_value=0, max_value=99), min_size=1, max_size=2),
)
def test_a_genuinely_new_key_at_capacity_still_evicts_the_lru(max_prefixes: int, extra_blocks: list[int]) -> None:
    """The overwrite fix must not disable LRU eviction for a new key."""
    cache = PrefixCache(max_prefixes=max_prefixes)
    hashes = [f"k{i}" for i in range(max_prefixes)]
    for index, name in enumerate(hashes):
        cache.add(name, [index])

    cache.add("fresh", extra_blocks)

    assert list(cache.cache) == [*hashes[1:], "fresh"]
    assert cache.cache["fresh"] == extra_blocks


@settings(max_examples=25, deadline=None, derandomize=True)
@given(
    prefix=st.lists(st.integers(min_value=0, max_value=64), min_size=3, max_size=6),
    extra_blocks=st.lists(st.integers(min_value=2, max_value=7), min_size=1, max_size=3).filter(
        lambda blocks: len(set(blocks)) == len(blocks)
    ),
)
def test_add_prefix_snapshots_the_callers_block_table(prefix: list[int], extra_blocks: list[int]) -> None:
    """Mutating the caller's block list after registration must not change the entry.

    The old implementation stored the list object itself, so the owner's decode appends
    became visible through ``try_get_prefix_blocks`` and a hit forked the decode blocks.
    """
    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=16,
        block_size=2,
        device="cpu",
        dtype=torch.float32,
        enable_prefix_cache=True,
    )
    blocks = [0, 1]
    cache.add_prefix(seq_id=1, prefix_tokens=prefix, block_ids=blocks)
    assert cache.try_get_prefix_blocks(prefix) == blocks

    # Simulate the owner's later decode growing the LIVE table in place.
    blocks.extend(extra_blocks)
    assert cache.try_get_prefix_blocks(prefix) == [0, 1]


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    out_features=st.integers(min_value=1, max_value=4),
    group_size=st.integers(min_value=1, max_value=8),
    tail=st.integers(min_value=1, max_value=7),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_group_quantize_dequant_quantizes_every_column_of_a_ragged_row(
    out_features: int, group_size: int, tail: int, seed: int
) -> None:
    """Every column of a row whose width is not a multiple of group_size must be quantized.

    The old loop ``range(in_f // group_size)`` stopped at the last full group, leaving the
    trailing ``tail`` columns at exactly zero.
    """
    in_features = group_size + tail
    generator = torch.Generator().manual_seed(seed)
    w = torch.randn(out_features, in_features, generator=generator).abs() + 0.5

    out = _group_quantize_dequant(w, bits=4, group_size=group_size)

    assert out.shape == w.shape
    assert torch.isfinite(out).all()
    assert (out[:, -tail:] != 0).any(), "trailing columns were left at zero"
    assert (out != 0).any(dim=1).all()


@settings(max_examples=30, deadline=None)
@given(
    monitor=st.sampled_from(["val_loss", "val_acc", "train_loss"]),
    mode=st.sampled_from(["auto", "min", "max"]),
    delta=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_resolving_the_early_stopping_mode_twice_is_idempotent(monitor: str, mode: str, delta: float) -> None:
    """Re-resolving the mode must not flip the sign of ``min_delta``.

    The old ``_check_mode`` did ``self.min_delta *= -1`` for min/auto-loss modes, so a
    second call produced ``+delta`` and early stopping compared against the wrong
    threshold.
    """
    stopper = EarlyStopping(monitor=monitor, min_delta=delta, mode=mode)
    first_op = stopper.monitor_op
    first_delta = stopper.min_delta

    stopper._check_mode()
    assert stopper.monitor_op is first_op
    assert stopper.min_delta == first_delta
