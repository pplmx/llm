"""Property tests for serving metrics, generation-metric alignment and PEFT merge.

Bugs:

* ``04f3efb3`` — ``record_kv_cache_hit_ratio`` range-checked the ratio but let
  NaN through (both comparisons are False), exposing ``NaN`` on ``/metrics`` and
  poisoning every dashboard aggregation until the next step.
* ``96cc2c89`` — generation metrics let a predictions/references length
  mismatch reach ``zip(strict=True)``; the error named neither the metric nor
  the arrays, and gave no hint that ``predict()`` had dropped rows.
* ``ac7e414e`` — LoRA/AdaLoRA ``merge_weights`` folded the adapter into the base
  but left the adapter path enabled, double-counting it on every forward (a
  ~2x-strength model at serve time).
* ``da34cf61`` — a second ``merge_weights`` re-stored ``scaling`` (already 0)
  as the unmerge snapshot, so a later unmerge left the base permanently folded.
* ``f6f39920`` — ``target_modules=[""]`` bypassed the substring filter
  completely (``"" in name`` is always True) and wrapped every layer, while
  ``["  "]`` matched nothing; blank patterns are typos and must fail loudly.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry

from llm.core.lora import LoRALinear
from llm.core.peft.types import reject_blank_target_patterns
from llm.evaluation.metrics.generation import BleuMetric, _require_aligned
from llm.serving.metrics import ServingMetrics


@settings(max_examples=20, deadline=None)
@given(ratio=st.floats(min_value=0.0, max_value=1.0))
def test_a_finite_ratio_in_range_is_recorded(ratio: float) -> None:
    metrics = ServingMetrics(registry=CollectorRegistry())
    metrics.record_kv_cache_hit_ratio(ratio)
    assert metrics.kv_cache_hit_ratio._value.get() == pytest.approx(ratio)


@settings(max_examples=20, deadline=None)
@given(bad=st.sampled_from([math.nan, math.inf, -math.inf]))
def test_a_non_finite_ratio_is_refused(bad: float) -> None:
    metrics = ServingMetrics(registry=CollectorRegistry())
    with pytest.raises(ValueError, match="finite"):
        metrics.record_kv_cache_hit_ratio(bad)


@settings(max_examples=20, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1.0 + 1e-9, allow_nan=False, allow_infinity=False),
    )
)
def test_an_out_of_range_ratio_is_refused(bad: float) -> None:
    metrics = ServingMetrics(registry=CollectorRegistry())
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        metrics.record_kv_cache_hit_ratio(bad)


@settings(max_examples=30, deadline=None)
@given(
    num_predictions=st.integers(min_value=0, max_value=3),
    num_references=st.integers(min_value=0, max_value=3),
    metric_name=st.sampled_from(["bleu", "rouge", "chrf"]),
)
def test_generation_metrics_require_aligned_lists(num_predictions: int, num_references: int, metric_name: str) -> None:
    predictions = ["x"] * num_predictions
    references = ["y"] * num_references
    if num_predictions == num_references:
        _require_aligned(predictions, references, metric_name)
    else:
        with pytest.raises(ValueError, match="aligned") as excinfo:
            _require_aligned(predictions, references, metric_name)
        message = str(excinfo.value)
        assert metric_name in message
        assert str(num_predictions) in message
        assert str(num_references) in message


def test_a_metric_surfaces_the_alignment_error_before_importing_its_scorer() -> None:
    with pytest.raises(ValueError, match="aligned"):
        BleuMetric().compute(["a"], ["a", "b"])


@settings(max_examples=10, deadline=None)
@given(rank=st.integers(min_value=1, max_value=3), alpha=st.floats(min_value=1.0, max_value=8.0))
def test_merging_lora_preserves_the_forward_output(rank: int, alpha: float) -> None:
    base = torch.nn.Linear(4, 4)
    layer = LoRALinear(base, rank=rank, alpha=alpha)
    with torch.no_grad():  # B is zero-initialised; give the adapter a non-trivial delta
        layer.lora_A.normal_()
        layer.lora_B.normal_()
    layer.eval()
    hidden = torch.randn(3, 4)
    before = layer(hidden).detach().clone()

    layer.merge_weights()
    torch.testing.assert_close(layer(hidden).detach(), before, atol=1e-5, rtol=1e-5)
    layer.unmerge_weights()
    torch.testing.assert_close(layer(hidden).detach(), before, atol=1e-5, rtol=1e-5)


@settings(max_examples=10, deadline=None)
@given(rank=st.integers(min_value=1, max_value=3), alpha=st.floats(min_value=1.0, max_value=8.0))
def test_merging_twice_then_unmerging_restores_the_original_base(rank: int, alpha: float) -> None:
    base = torch.nn.Linear(4, 4)
    layer = LoRALinear(base, rank=rank, alpha=alpha)
    with torch.no_grad():  # B is zero-initialised; give the adapter a non-trivial delta
        layer.lora_A.normal_()
        layer.lora_B.normal_()
    layer.eval()
    original_base = base.weight.detach().clone()
    hidden = torch.randn(2, 4)
    before = layer(hidden).detach().clone()

    layer.merge_weights()
    layer.merge_weights()
    layer.unmerge_weights()

    torch.testing.assert_close(base.weight.detach(), original_base, atol=1e-6, rtol=0)
    torch.testing.assert_close(layer(hidden).detach(), before, atol=1e-5, rtol=1e-5)


@settings(max_examples=20, deadline=None)
@given(method=st.sampled_from(["LoRA", "AdaLoRA", "IA3"]), blank=st.sampled_from(["", " ", "\t", "\n  "]))
def test_blank_target_patterns_are_rejected(method: str, blank: str) -> None:
    with pytest.raises(ValueError, match="blank pattern") as excinfo:
        reject_blank_target_patterns(["q_proj", blank], method)
    assert method in str(excinfo.value)


@settings(max_examples=10, deadline=None)
@given(
    patterns=st.one_of(st.none(), st.just([]), st.lists(st.text(alphabet="qv_", min_size=1), min_size=1, max_size=3))
)
def test_non_blank_pattern_lists_are_accepted(patterns: list[str] | None) -> None:
    reject_blank_target_patterns(patterns, "LoRA")
