"""Property tests for config registry hints, PTQ empty models, and empty corpora.

Bugs (all ``example-guard`` records converted in round 19):

* ``3c5f7a77`` — SmoothQuant's ``_activation_scale`` clamped the zero-scale
  floor to ``1e-8``, but the packed layer stores ``act_scale`` as fp16 where
  that value flushes to ``0`` — a dead-in-calibration layer then divided by
  zero and produced NaN. The floor is now the fp16-safe ``finfo(float16).tiny``
  so every packed scale stays strictly positive and exact in fp16.
* ``ad17acbb`` — simple PTQ's ``quantize_model`` returned an unquantized copy
  (and logged "Quantized 0 linear layers") for a model with no ``nn.Linear``;
  every sibling method raised. It now raises the same ValueError.
* ``6575a180`` — the KV-cache capability error hard-coded "(currently: mha)"
  even after other impls gained support; it is now derived from
  ``ATTENTION_KV_CACHE_CAPABILITY`` so it cannot disagree with the check.
* ``9484e540`` — ``DataConfig.data_source`` had a hardcoded
  ``^(local|hf|dedup_local|dedup_hf)$`` pattern that rejected every
  ``SOURCE_REGISTRY`` plugin name at parse time; validation is now lazy
  against the registry, so custom plugin names are accepted and unknown ones
  still fail fast.
* ``0d37634f`` — ``TextDataset`` returned an empty ``sequences`` list for a
  zero-byte corpus with no message; it now warns (naming the file) so the
  silent no-op is visible.
"""

from __future__ import annotations

import logging

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=25, deadline=None)
@given(
    in_features=st.integers(min_value=2, max_value=8),
    out_features=st.integers(min_value=2, max_value=6),
)
def test_smoothquant_dead_layer_scale_survives_fp16(in_features: int, out_features: int) -> None:
    """The stored fp16 act_scale must stay strictly positive for a dead layer.

    ``1e-8`` flushes to 0 in float16 (its subnormal min is ~5.96e-8), so the
    forward divided by zero and produced NaN. The floor must be fp16-exact.
    """
    from llm.quantization.smooth import SmoothQuantConfig, _quantize_linear_with_smoothquant

    layer = torch.nn.Linear(in_features, out_features)
    zero_calib = [torch.zeros(2, in_features)]
    qlayer = _quantize_linear_with_smoothquant(layer, zero_calib, SmoothQuantConfig())
    act_scale = qlayer.act_scale
    assert act_scale is not None
    assert float(act_scale.to(torch.float16).item()) > 0.0, "fp16 scale flushed to 0"
    out = qlayer(torch.randn(3, in_features))
    assert torch.isfinite(out).all()


@settings(max_examples=20, deadline=None)
@given(num_embeddings=st.integers(min_value=2, max_value=16), dim=st.integers(min_value=2, max_value=8))
def test_simple_ptq_rejects_a_model_without_linear(num_embeddings: int, dim: int) -> None:
    """Every PTQ sibling raises on a model with no nn.Linear; simple PTQ too."""
    from llm.quantization.ptq import QuantConfig, quantize_model

    class NoLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(num_embeddings, dim)

        def forward(self, x):
            return self.emb(x)

    with pytest.raises(ValueError, match=r"no nn\.Linear"):
        quantize_model(NoLinear(), QuantConfig())


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    extra_flag=st.sampled_from([True, False]),
)
def test_kv_cache_error_lists_every_capable_impl(monkeypatch: pytest.MonkeyPatch, extra_flag: bool) -> None:
    """The error message must list the registry's KV-capable impls, not a literal."""
    from llm.core.registry import ATTENTION_KV_CACHE_CAPABILITY, ATTENTION_REGISTRY
    from llm.models.config import ModelConfig

    name = "test_no_cache_impl_round19"
    monkeypatch.setattr(ATTENTION_REGISTRY, "_entries", dict(ATTENTION_REGISTRY._entries))
    ATTENTION_REGISTRY.replace(name, object)
    monkeypatch.setitem(ATTENTION_KV_CACHE_CAPABILITY, name, False)
    if extra_flag:
        monkeypatch.setitem(ATTENTION_KV_CACHE_CAPABILITY, "test_extra_capable_round19", True)

    expected = sorted(impl for impl, supports in ATTENTION_KV_CACHE_CAPABILITY.items() if supports)
    with pytest.raises(ValueError, match="does not support KV cache") as excinfo:
        ModelConfig(attn_impl=name, use_kv_cache=True)
    message = str(excinfo.value)
    for impl in expected:
        assert impl in message, f"KV-capable impl {impl!r} missing from the error message"
    assert "currently:" in message


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    name=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=3, max_size=20).filter(
        lambda s: s not in {"local", "hf", "dedup_local", "dedup_hf"}
    ),
)
def test_data_source_accepts_a_registered_plugin_name(name: str) -> None:
    """A SOURCE_REGISTRY-registered name must validate at DataConfig parse time."""
    from llm.data.sources import SOURCE_REGISTRY, ensure_sources_registered
    from llm.training.core.config import DataConfig

    ensure_sources_registered()
    SOURCE_REGISTRY.replace(name, lambda cfg: None)
    cfg = DataConfig(data_source=name)
    assert cfg.data_source == name


def test_data_source_still_rejects_an_unknown_name() -> None:
    from llm.training.core.config import DataConfig

    with pytest.raises(ValueError, match="unknown data_source"):
        DataConfig(data_source="definitely_not_registered_source")


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(text=st.text(alphabet="abcXYZ 012", min_size=1, max_size=40))
def test_non_empty_corpus_never_warns_about_being_empty(text: str, caplog: pytest.LogCaptureFixture) -> None:
    """The empty-corpus warning must only fire for a zero-byte file."""
    import tempfile
    from pathlib import Path

    from llm.data.datasets.text import TextDataset
    from tests.support.tokenizers import LineTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "corpus.txt"
        path.write_text(text, encoding="utf-8")
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="llm.data.datasets.text"):
            dataset = TextDataset(str(path), LineTokenizer(), max_seq_len=8)
    assert len(dataset) >= 0
    if text.strip():
        assert not any("is empty" in record.getMessage() for record in caplog.records)


def test_empty_corpus_warns_and_yields_no_sequences(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """A zero-byte corpus must log a WARNING naming the file and stay empty."""
    from llm.data.datasets.text import TextDataset
    from tests.support.tokenizers import LineTokenizer

    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="llm.data.datasets.text"):
        dataset = TextDataset(str(path), LineTokenizer(), max_seq_len=8)
    assert len(dataset) == 0
    messages = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any("is empty" in message for message in messages)
    assert any(str(path) in message for message in messages)
