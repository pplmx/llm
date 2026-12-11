"""Property tests for the perplexity metric's reference handling and ignore mask.

Bugs:

* ``0af25dce`` — ``PerplexityMetric`` only accepted tensor references, so the raw
  list path through ``EvaluationRunner`` crashed; and the LM eval task did not
  pass the tokenizer's pad id as ``ignore_index``, so padded tails were scored.
* ``30410188`` — when every shifted target was ignored, ``cross_entropy`` with
  ``reduction='mean'`` averaged over zero elements and returned NaN. NaN
  serialises to JSON ``null`` and poisons the report; the documented answer for
  an undefined perplexity is ``inf``.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.evaluation.metrics.perplexity import PerplexityMetric


def _logits(batch: int, length: int, vocab: int, scale: float) -> torch.Tensor:
    values = torch.linspace(-1.0, 1.0, batch * length * vocab).reshape(batch, length, vocab)
    return values * scale


@settings(max_examples=30, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    length=st.integers(min_value=2, max_value=4),
    vocab=st.sampled_from([3, 4]),
    scale=st.floats(min_value=0.5, max_value=2.0),
)
def test_list_references_are_accepted_like_tensors(batch: int, length: int, vocab: int, scale: float) -> None:
    logits = _logits(batch, length, vocab, scale)
    references = torch.randint(0, vocab, (batch, length))
    references[0, 0] = -100  # an ignored label
    tensor_result = PerplexityMetric().compute(logits, references)
    list_result = PerplexityMetric().compute(logits, references.tolist())
    assert list_result.keys() == tensor_result.keys()
    assert list_result["perplexity"] == pytest.approx(tensor_result["perplexity"], rel=1e-6)


@settings(max_examples=25, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    length=st.integers(min_value=2, max_value=4),
    vocab=st.sampled_from([3, 4]),
    ignore_index=st.integers(min_value=0, max_value=3),
)
def test_ignore_index_masks_padded_targets(batch: int, length: int, vocab: int, ignore_index: int) -> None:
    """The score must equal cross-entropy over the predicting window with pads skipped."""
    logits = _logits(batch, length, vocab, 1.0)
    references = torch.randint(0, vocab, (batch, length))
    references[0, :] = ignore_index
    metric = PerplexityMetric(ignore_index=ignore_index)
    result = metric.compute(logits, references)
    expected_loss = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, vocab),
        references[:, 1:].reshape(-1),
        ignore_index=ignore_index,
    )
    if bool((references[:, 1:] == ignore_index).all().item()):
        assert result["perplexity"] == float("inf")
        return
    assert result["perplexity"] == pytest.approx(float(torch.exp(expected_loss).item()), rel=1e-5)


@settings(max_examples=20, deadline=None)
@given(length=st.integers(min_value=2, max_value=4), vocab=st.sampled_from([3, 4]))
def test_an_all_ignored_batch_reports_inf_not_nan(length: int, vocab: int) -> None:
    """NaN would serialise to JSON null and poison the report."""
    logits = _logits(1, length, vocab, 1.0)
    references = torch.full((1, length), -100, dtype=torch.long)
    result = PerplexityMetric(ignore_index=-100).compute(logits, references)
    assert result["perplexity"] == float("inf")
    assert not torch.isnan(torch.tensor(result["perplexity"]))


def test_ragged_references_fail_with_an_actionable_message() -> None:
    with pytest.raises(ValueError, match="rectangular"):
        PerplexityMetric().compute(_logits(1, 3, 4, 1.0), [[1, 2, 3], [1]])
