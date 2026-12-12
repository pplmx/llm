"""Property tests for evaluation-metric corpus scoring, empty inputs and label windows.

Bugs:

* ``0c78d96f`` — BLEU/chrF built ``[[r] for r in references]``: sacrebleu reads
  the outer list as reference INDEX and the inner as sentences, so it declared
  N streams of length one and scored only the first sentence of a multi-sentence
  corpus (measured ``sys_len`` 6 instead of 11).
* ``9099aa72`` — empty Bleu/chrF inputs reached sacrebleu, which raises a raw
  ``IndexError`` on an empty reference corpus; sibling metrics document ``0.0``
  for "nothing to score".
* ``2585e9d7`` — ``PerplexityMetric`` sliced labels with ``references[:, 1:]``
  while the logits are clamped to the model context window: for a small-context
  model the predictions were narrower, so ``cross_entropy`` raised a shape error
  mid-evaluation. Both sides must be clipped to the shared ``label_width``.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from sacrebleu import corpus_bleu

from llm.evaluation.metrics.generation import BleuMetric
from llm.evaluation.metrics.perplexity import PerplexityMetric


@settings(max_examples=15, deadline=None)
@given(
    sentences=st.lists(st.text(alphabet="abcde ", min_size=1, max_size=12), min_size=2, max_size=4, unique=True),
)
def test_bleu_scores_the_whole_corpus_not_just_the_first_sentence(sentences: list[str]) -> None:
    predictions = list(sentences)
    references = list(sentences)
    expected = corpus_bleu(predictions, [references]).score
    actual = BleuMetric().compute(predictions, references)["bleu"]
    assert actual == pytest.approx(expected, rel=1e-6), (
        "BLEU must be the corpus score over every sentence, not the first sentence"
    )


@settings(max_examples=10, deadline=None)
@given(st.just(True))
def test_empty_bleu_inputs_report_zero_instead_of_crashing(flag: bool) -> None:
    assert flag
    metric = BleuMetric()
    assert metric.compute([], []) == {"bleu": 0.0}
    assert metric.compute(["a sentence"], []) == {"bleu": 0.0}
    assert metric.compute([], ["a sentence"]) == {"bleu": 0.0}


@settings(max_examples=20, deadline=None)
@given(
    prompt_width=st.integers(min_value=2, max_value=5),
    extra_context=st.integers(min_value=1, max_value=4),
    vocab=st.sampled_from([3, 4]),
)
def test_perplexity_scores_the_shared_prediction_horizon(prompt_width: int, extra_context: int, vocab: int) -> None:
    """Predictions narrower than the references must not raise a shape error."""
    predictions = torch.randn(1, prompt_width, vocab)
    references = torch.randint(0, vocab, (1, prompt_width + extra_context))
    metric = PerplexityMetric()
    result = metric.compute(predictions, references)

    label_width = min(references.shape[1] - 1, prompt_width - 1)
    expected_loss = torch.nn.functional.cross_entropy(
        predictions[:, :label_width, :].reshape(-1, vocab),
        references[:, 1 : 1 + label_width].reshape(-1),
    )
    assert result["perplexity"] == pytest.approx(float(torch.exp(expected_loss)), rel=1e-5)
