"""Property tests for evaluation metric contracts and JSON-safe serialization.

Bugs:

* commit ``fbc91869`` — ``AccuracyMetric`` / ``F1Metric`` accepted a
  ``torch.Tensor`` and failed inside the truthiness test with
  ``Boolean value of Tensor with more than one value is ambiguous``, an error
  naming neither the argument nor the fix. A length mismatch between predictions
  and references surfaced as ``zip() argument 2 is longer than argument 1``.
* commit ``a4fe03b6`` — ``_to_serializable`` called ``.item()`` on every tensor,
  so a multi-element tensor raised ``RuntimeError: only one element tensors...``
  and the whole evaluation report was lost.
* commit ``bc9844d2`` — an empty input made ``RougeMetric`` return ``{}`` while
  every sibling metric reports ``0.0``, so consumers doing
  ``results["rouge-1"]`` hit a ``KeyError`` on an empty eval set.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.evaluation.metrics.accuracy import AccuracyMetric, F1Metric
from llm.evaluation.metrics.generation import RougeMetric
from llm.evaluation.runner import _to_serializable


@settings(max_examples=60, deadline=None)
@given(
    predictions=st.lists(st.integers(min_value=-3, max_value=3), max_size=12),
    references=st.lists(st.integers(min_value=-3, max_value=3), max_size=12),
    tensor_side=st.sampled_from(["predictions", "references"]),
)
def test_accuracy_is_the_fraction_of_exact_matches(
    predictions: list[int], references: list[int], tensor_side: str
) -> None:
    """A tensor must be refused by name; equal-length lists must be scored exactly."""
    metric = AccuracyMetric()
    if len(predictions) != len(references):
        with pytest.raises(ValueError, match="one reference per prediction"):
            metric.compute(predictions, references)
        return
    expected = (
        sum(p == r for p, r in zip(predictions, references, strict=True)) / len(predictions) if predictions else 0.0
    )
    assert metric.compute(predictions, references) == {"accuracy": expected}
    if not predictions:
        return

    arguments = {"predictions": predictions, "references": references}
    arguments[tensor_side] = torch.tensor(predictions or [0])
    with pytest.raises(TypeError, match=tensor_side):
        metric.compute(**arguments)


@settings(max_examples=20, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=3), min_size=1, max_size=8))
def test_f1_refuses_a_tensor_before_reaching_sklearn(labels: list[int]) -> None:
    with pytest.raises(TypeError, match="predictions"):
        F1Metric().compute(torch.tensor(labels), labels)


@st.composite
def _report_with_tensors(draw: st.DrawFn) -> Any:
    tensors = []
    for _ in range(draw(st.integers(min_value=1, max_value=3))):
        shape = draw(st.lists(st.integers(min_value=1, max_value=3), min_size=1, max_size=2))
        tensors.append(torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape))
    scalar = draw(st.floats(allow_nan=True, allow_infinity=True))
    return {"metrics": tensors, "nested": [scalar, {"t": tensors[0]}], "count": draw(st.integers())}


@settings(max_examples=40, deadline=None)
@given(_report_with_tensors())
def test_every_tensor_becomes_json_safe_whatever_its_shape(report: Any) -> None:
    """A multi-element tensor must be converted, not crash the report writer."""
    serialized = _to_serializable(report)
    # Strict JSON: NaN/Infinity tokens are not valid JSON, so allow_nan must pass.
    text = json.dumps(serialized, allow_nan=False)
    assert isinstance(text, str)
    for index, tensor in enumerate(report["metrics"]):
        converted = serialized["metrics"][index]
        assert not isinstance(converted, torch.Tensor)
        flat = torch.as_tensor(converted).reshape(-1)
        assert flat.numel() == tensor.numel(), "a multi-element tensor lost elements in serialization"


@settings(max_examples=20, deadline=None)
@given(rouge_types=st.lists(st.sampled_from(["rouge1", "rouge2", "rougeL"]), min_size=1, max_size=3, unique=True))
def test_rouge_reports_zero_for_every_requested_dimension_on_empty_input(rouge_types: list[str]) -> None:
    """The per-dimension keys must not vanish on an empty evaluation set."""
    result = RougeMetric(rouge_types=rouge_types).compute([], [])
    assert result == {name.replace("rouge", "rouge-").lower(): 0.0 for name in rouge_types}


@settings(max_examples=10, deadline=None)
@given(text=st.text(alphabet="abcde", min_size=1, max_size=6))
def test_rouge_scores_an_identical_string_as_one(text: str) -> None:
    result = RougeMetric(rouge_types=["rouge1"]).compute([text], [text])
    assert result["rouge-1"] == pytest.approx(1.0)
