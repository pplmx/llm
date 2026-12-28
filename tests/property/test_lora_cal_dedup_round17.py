"""Property tests for PPO batching, LoRA disable, FP8 calibration, hook idempotency and dedup skip.

Bugs (all ``example-guard`` records converted in round 17):

* ``6099d5bd`` — ``PPOConfig.mini_batch_size`` had no constraint and was the
  stride in ``RolloutBuffer.get_batches``: zero raised a bare ``ValueError: n
  must be at least one`` from inside the buffer, and a negative value yielded no
  batches at all while reading as a valid setting. The config now requires > 0.
* ``5a649b7d`` — ``disable_lora`` snapshotted ``scaling`` unconditionally: a
  merged layer already has ``scaling == 0`` (the real value lives in
  ``_merged_scaling``), and a repeated disable saved the 0 written by the first
  call — both lost the adapter permanently. Merged layers are now skipped and an
  already-disabled layer keeps its first snapshot.
* ``6b799af3`` — the FP8 static activation hook seeded its capture with a
  ``numel() == 1`` sentinel that also matches a 0-dim scalar, so every batch
  re-seeded and the stored scale silently came from the LAST calibration batch.
  The capture now seeds once and keeps a running max.
* ``6bbc35d3`` — ``CalibrationDataCollector.register_hooks`` attached a second
  hook to every layer on a repeat call; both hooks append to the same
  ``ActivationStats``, doubling every ``num_samples`` count and skewing scales.
  A repeat call now removes the old hooks first.
* ``6e2ded5d`` — ``HFStreamTextSource.iter_texts(skip)`` delegated ``skip`` to
  ``datasets.StreamingIterableDataset.skip()``, which fast-forwards RAW rows
  before the empty/missing-row filter; with any filtered row, a resume started
  too late and re-emitted already-consumed text. ``skip`` now counts survivors.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.data.sources import HFStreamTextSource
from llm.quantization.calibration import CalibrationDataCollector
from llm.quantization.fp8 import Fp8Config, quantize_model_fp8
from llm.training.core.config import PPOConfig


@settings(max_examples=30, deadline=None)
@given(bad=st.integers(max_value=0, min_value=-100))
def test_ppo_mini_batch_size_must_be_positive(bad: int) -> None:
    with pytest.raises(ValueError, match="mini_batch_size must be > 0"):
        PPOConfig(mini_batch_size=bad)


@settings(max_examples=30, deadline=None)
@given(good=st.integers(min_value=1, max_value=256))
def test_ppo_mini_batch_size_accepts_positive_values(good: int) -> None:
    assert PPOConfig(mini_batch_size=good).mini_batch_size == good


def test_disable_lora_twice_keeps_the_first_snapshot() -> None:
    """A repeat disable must not save the 0 written by the first call."""
    from llm.core.lora import LoRALinear, disable_lora, enable_lora

    layer = LoRALinear(torch.nn.Linear(8, 8), rank=4, alpha=8.0)
    original = layer.scaling
    model = torch.nn.Sequential(layer)
    disable_lora(model)
    disable_lora(model)
    assert layer._original_scaling == original
    enable_lora(model)
    assert layer.scaling == original


def test_disable_lora_on_a_merged_layer_keeps_the_adapter() -> None:
    """A merged layer's scaling is 0; disable must not record that 0."""
    from llm.core.lora import LoRALinear, disable_lora, enable_lora, merge_lora, unmerge_lora

    layer = LoRALinear(torch.nn.Linear(8, 8), rank=4, alpha=8.0)
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.1)
    original = layer.scaling
    model = torch.nn.Sequential(layer)
    merge_lora(model)
    disable_lora(model)
    enable_lora(model)
    assert layer.scaling == 0.0
    unmerge_lora(model)
    assert layer.scaling == original


@settings(max_examples=20, deadline=None)
@given(
    first=st.floats(min_value=0.1, max_value=1000.0, allow_nan=False, allow_infinity=False),
    second=st.floats(min_value=0.1, max_value=1000.0, allow_nan=False, allow_infinity=False),
)
def test_fp8_static_scale_is_the_running_max_across_batches(first: float, second: float) -> None:
    """The stored scale must come from the largest calibration batch, not the last."""
    from llm.quantization._fp8_layer import FP8_MAX

    model = torch.nn.Sequential(torch.nn.Linear(8, 4)).eval()
    batch_a = torch.full((2, 8), first)
    batch_b = torch.full((2, 8), second)
    quantized = quantize_model_fp8(model, iter([batch_a, batch_b]), Fp8Config(activation="static"))
    layer = quantized[0]
    assert layer.activation_scale is not None
    expected = max(first, second) / FP8_MAX["e4m3"]
    assert layer.activation_scale.item() == pytest.approx(expected, rel=1e-3)


def test_calibration_register_hooks_is_idempotent() -> None:
    """Calling register_hooks twice must not stack a second set of hooks."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    collector = CalibrationDataCollector(model)
    collector.register_hooks()
    first = sum(len(m._forward_hooks) for m in model.modules())
    assert first > 0
    collector.register_hooks()
    second = sum(len(m._forward_hooks) for m in model.modules())
    assert second == first
    collector.remove_hooks()


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    fake_sample=st.integers(min_value=1, max_value=20),
)
def test_hf_stream_skip_counts_survivors(monkeypatch: pytest.MonkeyPatch, fake_sample: int) -> None:
    """Blank/missing rows must not be counted by ``skip`` (survivors only)."""
    rows: list[dict[str, object]] = []
    for index in range(fake_sample):
        rows.append({"text": f"t{index}"})
        rows.append({"text": ""})  # filtered out
    rows.append({"text": None})  # filtered out

    class FakeDataset:
        def __iter__(self):
            return iter(rows)

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda *args, **kwargs: FakeDataset()
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    source = HFStreamTextSource("demo", text_column="text")
    all_rows = list(source.iter_texts())
    assert all_rows == [f"t{index}" for index in range(fake_sample)]
    if fake_sample > 2:
        assert list(source.iter_texts(skip=2)) == [f"t{index}" for index in range(2, fake_sample)]
