"""Property tests for front truncation, completion drops, non-finite penalties, perplexity coercion and metrics resolution.

Bugs (all ``example-guard`` records converted in round 40):

* ``e727640c`` — SFT/DPO/Reward datasets truncated with
  ``input_ids[:max_seq_len]`` (keeping the prompt, chopping the supervised
  response tail). Truncation now keeps the END of prompt+completion so the
  supervised response survives.
* ``be573ec3`` — a completion that ALONE reaches ``max_seq_len`` leaves no
  prompt context after front truncation; those rows are now dropped at load.
* ``cbdd384c`` — penalty helpers compared args to constants (``<= 0``,
  ``== 0.0``, ``not logit_bias``), so NaN slipped past every guard and wrote
  NaN into logits. Each helper now rejects non-finite values.
* ``9a7a0c45`` — ``PerplexityMetric`` crashed on 1-D references and gave a raw
  torch error on ragged lists. 1-D now broadcasts to one batch row and ragged
  references raise a clear metric-level ValueError.
* ``a286e44a`` — ``EvalConfig.metrics`` (a list of NAMES) was dead config
  because the runner only ran task.metrics objects. ``resolve_metrics`` now
  resolves names through ``METRIC_REGISTRY`` and raises on unknown names.
"""

from __future__ import annotations

import json
import math
from string import printable

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(max_seq_len=st.integers(min_value=6, max_value=12))
def test_sft_truncation_keeps_supervised_response_tail(tmp_path, max_seq_len: int) -> None:
    """Truncation keeps the end of prompt+response so supervised labels survive."""
    from llm.data.datasets.sft import SFTDataset
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tokenizer = SimpleCharacterTokenizer([printable])
    row = {"instruction": "A" * 40, "input": "", "output": "B" * 2}
    path = tmp_path / "sft.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    dataset = SFTDataset(str(path), tokenizer, max_seq_len=max_seq_len)
    item = dataset[0]
    prompt, response = dataset.alpaca_template(row)
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response)
    combined = prompt_ids + response_ids
    full_labels = [-100] * len(prompt_ids) + response_ids

    assert item["input_ids"].tolist() == combined[-max_seq_len:]
    assert item["labels"].tolist() == full_labels[-max_seq_len:]
    assert not torch.all(item["labels"] == -100)
    assert item["attention_mask"].tolist() == [1] * max_seq_len


@settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(max_seq_len=st.integers(min_value=4, max_value=8), completion_len=st.integers(min_value=4, max_value=8))
def test_sft_drops_response_over_window(tmp_path, max_seq_len: int, completion_len: int) -> None:
    """A completion that alone reaches max_seq_len leaves no prompt context and is dropped."""
    from llm.data.datasets.sft import SFTDataset
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    if completion_len < max_seq_len:
        return
    tokenizer = SimpleCharacterTokenizer([printable])
    row = {"instruction": "A", "input": "", "output": "B" * completion_len}
    path = tmp_path / "over.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = SFTDataset(str(path), tokenizer, max_seq_len=max_seq_len)
    assert len(dataset) == 0


@settings(max_examples=8, deadline=None)
@given(
    bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    helper=st.sampled_from(["repetition", "frequency", "presence"]),
)
def test_penalty_helpers_reject_nonfinite_values(bad: float, helper: str) -> None:
    """NaN/inf penalties must raise ValueError, not poison logits."""
    from llm.generation import sampling

    logits = torch.zeros(6)
    if helper == "repetition":
        with pytest.raises(ValueError, match="repetition_penalty"):
            sampling.apply_repetition_penalty(logits, [1, 2], bad)
    elif helper == "frequency":
        with pytest.raises(ValueError, match="frequency_penalty"):
            sampling.apply_frequency_penalty(logits, [1, 2], bad)
    else:
        with pytest.raises(ValueError, match="presence_penalty"):
            sampling.apply_presence_penalty(logits, [1, 2], bad)


@settings(max_examples=8, deadline=None)
@given(bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]))
def test_logit_bias_rejects_nonfinite_values(bad: float) -> None:
    """A non-finite logit_bias entry must be rejected, not written as NaN."""
    from llm.generation import sampling

    logits = torch.zeros(6)
    with pytest.raises(ValueError, match="logit_bias"):
        sampling.apply_logit_bias(logits, {1: bad})
    with pytest.raises(ValueError, match="logit_bias"):
        sampling.apply_logit_bias(logits, {"1": bad})


@settings(max_examples=8, deadline=None)
@given(seq=st.integers(min_value=2, max_value=6), vocab=st.integers(min_value=3, max_value=8))
def test_perplexity_accepts_1d_and_rejects_ragged_references(seq: int, vocab: int) -> None:
    """1-D references broadcast to one batch row; ragged lists raise ValueError."""
    from llm.evaluation.metrics.perplexity import PerplexityMetric

    metric = PerplexityMetric()
    logits = torch.zeros(1, seq, vocab)
    labels_2d = torch.tensor([[1, 2] + [0] * (seq - 2)])
    expected = metric.compute(logits, labels_2d)["perplexity"]
    assert metric.compute(logits, labels_2d[0])["perplexity"] == pytest.approx(expected)
    assert metric.compute(logits, labels_2d[0].tolist())["perplexity"] == pytest.approx(expected)
    assert not math.isnan(expected)

    with pytest.raises(ValueError, match=r"ragged|rectangular"):
        metric.compute(logits, [[1, 2], [3]])


@settings(max_examples=8, deadline=None)
@given(
    names=st.lists(
        st.sampled_from(["perplexity", "accuracy", "f1", "bleu", "chrf", "rouge"]),
        min_size=1,
        max_size=4,
    )
)
def test_resolve_metrics_returns_instances_by_name(names: list[str]) -> None:
    """Every registered metric name resolves to an instance with that name."""
    from llm.evaluation.metrics import METRIC_REGISTRY, resolve_metrics

    resolved = resolve_metrics(names)
    assert len(resolved) == len(names)
    for name, instance in zip(names, resolved, strict=True):
        assert instance.name == name
        assert instance is not None
        assert type(instance) is METRIC_REGISTRY[name]


@settings(max_examples=4, deadline=None)
@given(name=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8))
def test_resolve_metrics_rejects_unknown_names(name: str) -> None:
    """An unknown metric name must raise a loud ValueError, not run nothing."""
    from llm.evaluation.metrics import METRIC_REGISTRY, resolve_metrics

    if name in METRIC_REGISTRY:
        return
    with pytest.raises(ValueError, match="metric"):
        resolve_metrics([name])
