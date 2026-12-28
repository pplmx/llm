"""Property tests for missing config paths, text padding, perplexity and empty sources.

Bugs (all ``example-guard`` records converted in round 20):

* ``6148a90f`` — ``Config.from_yaml`` silently returned a default ``Config()``
  when the YAML path did not exist, so an explicitly-passed ``--config-path``
  to a missing file fell back to defaults instead of failing fast. It now
  raises ``FileNotFoundError``.
* ``2a2fffb9`` — when any row forced ``TextDataset``'s whole-file → per-line
  fallback, each line was re-encoded via ``splitlines()`` which strips
  newlines, so a 99%-ASCII file with one non-ASCII row trained newline-less
  while the same file minus the bad row kept newlines. The fallback now
  re-inserts the newline token between encodable lines.
* ``9caa7a4d`` — ``PerplexityMetric.compute`` died on ``compute([], [])`` with
  ``AttributeError: 'list' object has no attribute 'shape'``; an empty eval
  split must report the documented ``inf``, while a non-empty non-tensor
  raises an actionable ``TypeError``.
* ``6b55d906`` — ``TextDataset`` cloned padded input ids into labels and left
  the padding positions unmasked, so training/eval scored pad tokens (often
  equal to EOS). Padding label positions are now ``-100``.
* ``1631170e`` — ``LocalLineTextSource.iter_texts`` silently yielded nothing
  for an empty/whitespace-only file; it now warns, naming the file.
"""

from __future__ import annotations

import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError  # noqa: F401


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=20, deadline=None)
@given(
    name=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_-", min_size=1, max_size=20),
)
def test_config_from_yaml_missing_path_raises(name: str, tmp_path) -> None:
    """A missing explicit config path must fail, not silently use defaults."""
    from llm.training.core.config import Config

    missing = tmp_path / f"{name}.yaml"
    with pytest.raises(FileNotFoundError, match="config file not found"):
        Config.from_yaml(missing)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=30, deadline=None)
@given(
    num_real=st.integers(min_value=1, max_value=6),
    max_seq_len=st.integers(min_value=4, max_value=20),
)
def test_text_dataset_pads_labels_with_minus_100(num_real: int, max_seq_len: int, tmp_path) -> None:
    """Padding positions in labels must be masked to -100, never pad token ids."""
    from llm.data.datasets.text import TextDataset
    from tests.support.tokenizers import LineTokenizer

    path = tmp_path / "corpus.txt"
    path.write_text("a" * num_real + "\n", encoding="utf-8")
    dataset = TextDataset(str(path), LineTokenizer(), max_seq_len=max_seq_len)
    assert len(dataset) >= 1
    item = dataset[0]
    labels = item["labels"].tolist()
    real_len = len(dataset.sequences[0])
    padding = max_seq_len - real_len
    if padding > 0:
        assert all(v == -100 for v in labels[real_len:])
    assert item["input_ids"].shape == item["labels"].shape


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=20, deadline=None)
@given(
    lines=st.lists(
        st.text(alphabet="abcdefgXYZ 012", min_size=1, max_size=10).filter(lambda s: s.strip()),
        min_size=1,
        max_size=5,
    )
)
def test_undecodable_fallback_keeps_newline_tokens(lines: list[str], tmp_path) -> None:
    """The per-line fallback must re-insert newline tokens between encodable rows."""
    import string

    from llm.data.datasets.text import TextDataset
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tok = SimpleCharacterTokenizer([string.printable])
    newline_ids = tok.encode("\n")
    assert len(newline_ids) == 1

    path = tmp_path / "mixed.txt"
    # Insert an emoji row so the whole-file encode fails and the fallback runs.
    path.write_text("\n".join(lines[:1]) + "\n\U0001f600\n" + "\n".join(lines[1:]), encoding="utf-8")
    dataset = TextDataset(str(path), tok, max_seq_len=64)
    stream = [token for seq in dataset.sequences for token in seq]
    assert newline_ids[0] in stream


@settings(max_examples=20, deadline=None)
@given(
    garbage=st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=3),
)
def test_perplexity_empty_list_returns_inf_and_non_tensor_raises(garbage: list[int]) -> None:
    """An empty eval split reports ``inf``; a non-empty non-tensor fails loudly."""
    from llm.evaluation.metrics.perplexity import PerplexityMetric

    metric = PerplexityMetric()
    assert metric.compute([], []) == {"perplexity": float("inf")}
    with pytest.raises(TypeError, match=r"\(batch, seq, vocab\)"):
        metric.compute(garbage, garbage)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=25, deadline=None)
@given(
    raw_lines=st.lists(
        st.one_of(
            st.text(alphabet=" \t", min_size=0, max_size=3),
            st.text(alphabet="abc", min_size=1, max_size=5),
        ),
        min_size=0,
        max_size=6,
    )
)
def test_local_source_warns_only_when_no_non_blank_lines(raw_lines: list[str], tmp_path, caplog) -> None:
    """An all-blank source must warn; a source with a real row must stay quiet."""
    from llm.data.sources import LocalLineTextSource

    path = tmp_path / "source.txt"
    path.write_text("\n".join(raw_lines), encoding="utf-8")
    emitted = [line for line in raw_lines if line.strip()]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="llm.data.sources"):
        rows = list(LocalLineTextSource(path).iter_texts())
    assert rows == [line.strip() for line in emitted]
    warned = any("yielded 0 non-blank lines" in record.getMessage() for record in caplog.records)
    if not emitted:
        assert warned
    else:
        assert not warned
