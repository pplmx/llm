"""Property tests for dedup scoping, DPO truncation, SFT empty responses and LMTask clamping.

Bugs (all ``example-guard`` records converted in round 21):

* ``83dfc2e4`` — ``DedupTextSource.iter_texts(skip=N)`` delegated ``skip`` to the
  inner source as a raw-record fast-forward, but the streaming resume cursor
  counts deduplicated survivors; with in-memory dedup a resume re-yielded the
  consumed tail. In-memory mode now counts survivors and rebuilds the seen set.
* ``d9619456`` — ``DedupTextSource._seen`` grew monotonically over the source's
  lifetime, so a streaming corpus cycle classified every record as already seen
  on the second pass. Dedup is now scoped per iteration pass (seeded from the
  persisted baseline, cleared by ``reset_cross_run_seen``).
* ``85879423`` — DPO/Reward/Prompt datasets crashed on valid-JSON scalar rows
  (non-dict) and DPO/Reward truncated each pair side independently, so a longer
  chosen side kept a truncated prompt suffix while the shorter rejected side
  kept the full prompt. Non-dict rows are skipped; both sides now share one
  pair-level front trim.
* ``ff421a6c`` — an SFT row with an empty ``output`` still occupied a dataset
  slot and failed the run on first fetch; it is now dropped at load time with
  a warning.
* ``c855e0e9`` — ``LMTask.predict`` padded batches to the dataset's global
  length, so evaluating a smaller-context model crashed on the positional table;
  it now clamps the batch sequence dimension to ``model.max_seq_len``.
"""

from __future__ import annotations

import json
from string import printable

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.data.datasets.dpo import DPODataset
from llm.data.datasets.prompt import PromptDataset
from llm.data.datasets.sft import SFTDataset
from llm.data.sources import DedupTextSource, LocalLineTextSource
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=20, deadline=None)
@given(
    repeats=st.integers(min_value=1, max_value=3),
    duplicates=st.lists(st.integers(min_value=0, max_value=2), min_size=1, max_size=4),
)
def test_dedup_in_memory_skip_counts_survivors(
    repeats: int, duplicates: list[int], tmp_path: pytest.TempPathFactory
) -> None:
    """In-memory ``skip`` must count deduplicated survivors, not raw rows."""
    rows = [f"t{index}" for index in range(max(1, len(duplicates) + repeats))]
    raw_rows = rows + [rows[index % len(rows)] for index in duplicates]
    path = tmp_path / "dedup.txt"
    path.write_text("\n".join(raw_rows), encoding="utf-8")

    source = DedupTextSource(LocalLineTextSource(path))
    survived = list(source.iter_texts())
    assert survived == rows
    for skip in range(len(survived) + 1):
        assert list(source.iter_texts(skip=skip)) == survived[skip:]


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=15, deadline=None)
@given(tokens=st.lists(st.text(alphabet="abc", min_size=1, max_size=4), min_size=1, max_size=4))
def test_dedup_seen_set_is_scoped_per_pass(tokens: list[str], tmp_path: pytest.TempPathFactory) -> None:
    """A second iteration must re-yield the same corpus (pass-scoped dedup)."""
    path = tmp_path / "cycle.txt"
    path.write_text("\n".join(tokens), encoding="utf-8")
    source = DedupTextSource(LocalLineTextSource(path))
    first = list(source.iter_texts())
    second = list(source.iter_texts())
    assert first == second


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=20, deadline=None)
@given(
    scalar=st.one_of(st.integers(), st.text(alphabet="abc", max_size=5)),
)
def test_prompt_dataset_skips_non_dict_scalar_rows(scalar: object, tmp_path: pytest.TempPathFactory) -> None:
    """A valid-JSON scalar row must be skipped, not crash dataset construction."""
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps(scalar) + "\n" + json.dumps({"prompt": "hello"}) + "\n", encoding="utf-8")
    dataset = PromptDataset(path)
    assert len(dataset) == 1
    assert dataset[0] == {"prompt": "hello"}


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=20, deadline=None)
@given(
    chosen_len=st.integers(min_value=1, max_value=5),
    rejected_len=st.integers(min_value=1, max_value=5),
    prompt_len=st.integers(min_value=1, max_value=6),
    max_seq_len=st.integers(min_value=4, max_value=8),
)
def test_dpo_pair_truncation_is_shared_between_chosen_and_rejected(
    chosen_len: int, rejected_len: int, prompt_len: int, max_seq_len: int, tmp_path: pytest.TempPathFactory
) -> None:
    """Both pair sides must drop the same leading token count on overflow."""
    path = tmp_path / "dpo.jsonl"
    record = {"prompt": "p" * prompt_len, "chosen": "c" * chosen_len, "rejected": "r" * rejected_len}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer([printable])
    dataset = DPODataset(path, tokenizer, max_seq_len=max_seq_len)
    if len(dataset) == 0:
        return  # the pair was dropped by the load-time guard
    item = dataset[0]
    chosen_labels = item["chosen_labels"]
    chosen_mask = item["chosen_attention_mask"].bool()
    rejected_labels = item["rejected_labels"]
    rejected_mask = item["rejected_attention_mask"].bool()
    chosen_context = int((chosen_labels[chosen_mask] == -100).sum().item())
    rejected_context = int((rejected_labels[rejected_mask] == -100).sum().item())
    # Context tokens (the -100 prompt prefix within the real, non-padded
    # region) must match on both sides of the pair.
    assert chosen_context == rejected_context


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=20, deadline=None)
@given(
    output=st.sampled_from(["", "   ", "\n\t"]),
    has_valid=st.booleans(),
)
def test_sft_empty_response_rows_are_dropped_at_load(
    output: str, has_valid: bool, tmp_path: pytest.TempPathFactory
) -> None:
    """An empty/blank output must be dropped with a warning and occupy no slot."""
    records = [{"instruction": "Say hi.", "input": "", "output": output}]
    if has_valid:
        records.append({"instruction": "Say bye.", "input": "", "output": "Bye"})
    path = tmp_path / "sft.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer([printable])
    dataset = SFTDataset(path, tokenizer, max_seq_len=32)
    assert len(dataset) == int(has_valid)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=15, deadline=None)
@given(
    model_capacity=st.integers(min_value=2, max_value=8),
    input_length=st.integers(min_value=1, max_value=12),
)
def test_lm_task_predict_clamps_to_model_capacity(
    model_capacity: int, input_length: int, tmp_path: pytest.TempPathFactory
) -> None:
    """The batch sequence dimension must never exceed model.max_seq_len."""
    from llm.evaluation.eval_tasks.lm_task import LMTask

    corpus = tmp_path / "eval.txt"
    corpus.write_text("hello world\n" * 8, encoding="utf-8")
    task = LMTask(dataset_path=str(corpus), batch_size=2, max_seq_len=128)

    seen: list[int] = []

    class SmallModel:
        max_seq_len = model_capacity

        def __init__(self) -> None:
            self.vocab_size = task.tokenizer.vocab_size

        def __call__(self, input_ids, attn_mask=None):
            seen.append(input_ids.shape[1])
            return torch.zeros(input_ids.shape[0], input_ids.shape[1], self.vocab_size)

    inputs = [torch.arange(1, input_length + 1, dtype=torch.long)]
    task.predict(SmallModel(), inputs)
    assert seen
    assert all(length <= model_capacity for length in seen)
