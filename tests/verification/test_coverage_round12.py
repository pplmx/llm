"""Round-12 coverage audit: map-style batching edges, tokenizer empty/special
inputs, and state-dict namespace edges.

Evidence for DLOAD-1, DATA-5, TOK-4/TOK-5, STATE-3 and STATE-4 in
``docs/verification/invariants.md``.

STATE-3 is an OPEN potential defect (DEF-10): a mixed compiled/uncompiled state
dict silently collapses keys instead of failing loud. It is pinned with a strict
xfail. The others are passing bounded checks.

Run with::

    uv run --frozen pytest tests/verification/test_coverage_round12.py -q
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from llm.data.datasets.text import TextDataset, build_text_dataloader
from llm.data.modules.map_base import SamplerMapDataModule
from llm.tokenization.bpe_tokenizer import BPETokenizer
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer
from llm.tokenization.tokenizer import IncrementalDecoder
from llm.training.distributed.parallel import (
    _align_state_dict_keys,
    _strip_compile_prefix,
    _strip_peft_adapter_state,
)

pytestmark = pytest.mark.quick


class _Module(SamplerMapDataModule):
    def prepare_data(self) -> None:
        return None

    def setup(self, stage: str | None = None) -> None:
        return None


def _module(n_train: int, *, n_val: int | None = 0) -> _Module:
    config = SimpleNamespace(
        training=SimpleNamespace(batch_size=2),
        optimization=SimpleNamespace(
            persistent_workers=False,
            num_workers=0,
            pin_memory=False,
            prefetch_factor=2,
        ),
    )
    module = _Module(config)
    module.train_dataset = TensorDataset(torch.zeros(n_train, 1))
    module.val_dataset = TensorDataset(torch.zeros(n_val, 1)) if n_val is not None else None
    return module


# ---------------------------------------------------------------------------
# DLOAD-1: drop_last sampler emptiness and partial-batch semantics
# ---------------------------------------------------------------------------


def test_dload_1_drop_last_guard_rejects_empty_epochs_but_keeps_partial_drops():
    """DLOAD-1: drop_last train sampler never yields a zero-sample epoch.

    With ``DistributedSampler(drop_last=True)``, ``len(train_dataset) <
    world_size`` (or 0) leaves every rank with zero samples; the DataModule must
    raise instead of training an empty epoch. When ``N >= world_size`` the
    sampler length is ``N // world_size`` (partial samples dropped), and the
    loader yields exactly that many samples. Validation (drop_last=False) over
    an empty dataset yields zero batches, and a missing val dataset returns
    ``(None, None)``.
    """
    module = _module(1)
    with pytest.raises(ValueError, match="too small for world_size"):
        module.train_dataloader(0, 2)

    module = _module(0)
    with pytest.raises(ValueError, match="too small for world_size"):
        module.train_dataloader(0, 1)

    module = _module(3)
    loader, sampler = module.train_dataloader(0, 2)
    assert len(sampler) == 1
    batches = list(loader)
    assert len(batches) == 1
    assert len(batches[0][0]) == 1, "partial batch must be dropped, not padded"

    module = _module(4)
    loader, sampler = module.train_dataloader(0, 2)
    assert len(sampler) == 2
    batches = list(loader)
    assert len(batches) == 1
    assert len(batches[0][0]) == 2

    module = _module(3, n_val=0)
    val_loader, val_sampler = module.val_dataloader(0, 2)
    assert val_loader is not None
    assert val_sampler is not None
    assert len(val_loader) == 0
    assert len(val_sampler) == 0

    module = _module(3, n_val=None)
    assert module.val_dataloader(0, 2) == (None, None)


# ---------------------------------------------------------------------------
# DATA-5: empty/short/overlapping TextDataset sequencing
# ---------------------------------------------------------------------------


def test_data_5_empty_corpus_and_short_sequences_are_stable(tmp_path: Path):
    """DATA-5: empty corpus -> 0 sequences/0 batches; short rows pad exactly.

    An empty corpus yields an empty dataset and a DataLoader with zero batches
    (no zero-length sample or division error). A shorter-than-max row is padded
    to exactly ``max_seq_len`` (input ids = pad, labels = -100); a longer row
    splits into ceil(n/max_seq_len) full-length rows with only the final pad
    positions masked.
    """
    tokenizer = SimpleCharacterTokenizer(["abcdef"])
    empty_path = tmp_path / "empty.txt"
    empty_path.write_text("", encoding="utf-8")
    empty_dataset = TextDataset(empty_path, tokenizer, max_seq_len=4)
    assert len(empty_dataset) == 0
    assert len(build_text_dataloader(empty_dataset, batch_size=2, shuffle=False)) == 0

    short_path = tmp_path / "short.txt"
    short_path.write_text("ab", encoding="utf-8")
    short_dataset = TextDataset(short_path, tokenizer, max_seq_len=4, padding_value=99)
    assert len(short_dataset) == 1
    sample = short_dataset[0]
    assert sample["input_ids"].tolist() == [tokenizer.stoi["a"], tokenizer.stoi["b"], 99, 99]
    assert sample["labels"].tolist() == [tokenizer.stoi["a"], tokenizer.stoi["b"], -100, -100]

    long_path = tmp_path / "long.txt"
    long_path.write_text("abcdef", encoding="utf-8")
    long_dataset = TextDataset(long_path, tokenizer, max_seq_len=4, overlap=0, padding_value=99)
    assert len(long_dataset) == 2
    first, second = long_dataset[0], long_dataset[1]
    assert first["input_ids"].shape == second["input_ids"].shape == (4,)
    assert first["labels"].tolist() == [
        tokenizer.stoi["a"],
        tokenizer.stoi["b"],
        tokenizer.stoi["c"],
        tokenizer.stoi["d"],
    ]
    assert second["input_ids"].tolist() == [tokenizer.stoi["e"], tokenizer.stoi["f"], 99, 99]
    assert second["labels"].tolist() == [tokenizer.stoi["e"], tokenizer.stoi["f"], -100, -100]


# ---------------------------------------------------------------------------
# TOK-4: incremental decoder never emits half a character
# ---------------------------------------------------------------------------


class _ByteTokenizer:
    """Pseudo byte-level tokenizer: ids 0/1/2 are the UTF-8 bytes of 中, 3 is 'a'."""

    _BYTES = (b"\xe4", b"\xb8", b"\xad", b"a")

    def decode(self, ids: list[int]) -> str:
        return b"".join(self._BYTES[token] for token in ids).decode("utf-8", errors="replace")


def test_tok_4_incremental_decoder_holds_partial_characters_and_reports_truncation():
    """TOK-4: split characters are emitted whole; empty/truncated streams are safe.

    For a three-token UTF-8 ``中`` the first two pushes emit nothing (a fragment
    alone is U+FFFD), the third emits ``中``, and finalize is empty. An empty
    stream finalizes to ``""`` with empty text/full_text. A stream truncated
    mid-character reports U+FFFD via finalize rather than silently dropping it.
    """
    decoder = IncrementalDecoder(_ByteTokenizer())
    assert decoder.push(0) == ""
    assert decoder.push(1) == ""
    assert decoder.push(2) == "中"
    assert decoder.finalize() == ""
    assert decoder.text == "中"
    assert decoder.full_text == "中"

    empty = IncrementalDecoder(_ByteTokenizer())
    assert empty.finalize() == ""
    assert empty.text == ""
    assert empty.full_text == ""

    truncated = IncrementalDecoder(_ByteTokenizer())
    assert truncated.push(0) == ""
    assert truncated.finalize() == "\ufffd"
    assert truncated.full_text == "\ufffd"


# ---------------------------------------------------------------------------
# TOK-5: BPE empty/special-only inputs
# ---------------------------------------------------------------------------


def test_tok_5_bpe_empty_and_special_only_inputs_are_defined(tmp_path: Path):
    """TOK-5: BPE encodes empty text to no ids and handles special-only input.

    ``encode("") == []`` and ``decode([]) == ""``. A registered special token
    encodes as one id; decoding it with ``skip_special_tokens=True`` yields "",
    while ``False`` returns the marker text. This pins the zero-length/special
    boundary without depending on a pretrained tokenizer.
    """
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\nhello there\n" * 4, encoding="utf-8")
    tokenizer = BPETokenizer.train([str(corpus)], vocab_size=64, min_frequency=1)

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""

    pad_ids = tokenizer.encode("[PAD]")
    assert len(pad_ids) == 1
    assert tokenizer.decode(pad_ids) == ""
    assert tokenizer.decode(pad_ids, skip_special_tokens=False) == "[PAD]"


# ---------------------------------------------------------------------------
# STATE-3 (open): mixed compiled/uncompiled namespace collision
# ---------------------------------------------------------------------------


def test_state_3_mixed_compile_namespace_collision_fails_loud():
    """STATE-3/DEF-10 fixed: a target-key collision raises, unique mixed keys work.

    ``_strip_compile_prefix``/``_align_state_dict_keys`` normalize a dict by
    ``_orig_mod.`` namespace. Both spellings of one logical key are a malformed
    mixed namespace: the fix raises ``ValueError`` naming the key instead of a
    dict comprehension silently keeping the last value. A mixed dict with no
    logical collision still normalizes, preserving each value.
    """
    conflicting = {"_orig_mod.a": 1, "a": 2}
    with pytest.raises(ValueError, match="conflicting compiled/plain keys"):
        _strip_compile_prefix(conflicting)
    with pytest.raises(ValueError, match="conflicting compiled/plain keys"):
        _align_state_dict_keys(conflicting, ["a"])

    unique_mixed = {"_orig_mod.a": 1, "b": 2}
    assert _strip_compile_prefix(unique_mixed) == {"a": 1, "b": 2}
    assert _align_state_dict_keys({"_orig_mod.a": 1, "b": 2}, ["a", "b"]) == {"a": 1, "b": 2}


# ---------------------------------------------------------------------------
# STATE-4: composition of prefix and PEFT normalization
# ---------------------------------------------------------------------------


def test_state_4_compile_and_peft_normalization_compose():
    """STATE-4: stripping compile then PEFT yields the plain base state.

    Applying ``_strip_compile_prefix`` and then ``_strip_peft_adapter_state``
    recovers the plain base keys/values (adapter tensors dropped, base_layer
    prefixes removed); empty and adapter-only dicts normalize to ``{}`` without
    a KeyError; both helpers are idempotent on already-normalized input.
    """
    peft_state = {
        "blocks.0.base_layer.weight": "w0",
        "blocks.0.lora_A": "a",
        "blocks.0.lora_B": "b",
        "lm_head.weight": "head",
    }
    compiled = {f"_orig_mod.{key}": value for key, value in peft_state.items()}
    plain = _strip_peft_adapter_state(_strip_compile_prefix(compiled))
    assert plain == {"blocks.0.weight": "w0", "lm_head.weight": "head"}
    assert _strip_peft_adapter_state(_strip_compile_prefix({})) == {}
    assert _strip_peft_adapter_state({"_orig_mod.blocks.0.lora_A": "a"}) == {}
    assert _strip_peft_adapter_state(_strip_compile_prefix(plain)) is plain
