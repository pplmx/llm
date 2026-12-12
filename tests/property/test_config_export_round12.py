"""Property tests for config warnings and export helpers.

Bugs:

* ``22c12377`` — dedup knobs (``seen_hashes_path`` / ``write_seen_hashes`` /
  ``hash_algo``) are read only by the ``dedup_*`` source factories; setting them
  with a plain ``local`` source silently duplicates records. The config now warns.
* ``d39064a6`` — ``rope_theta`` is read only while building the RoPE table inside
  ``if use_rope``; with RoPE off it is inert (two configs differing only in
  ``rope_theta`` produce bit-identical logits). The config now warns when the
  user explicitly set it with ``use_rope=False``.
* ``1a1fc697`` — trace-based exporters built random token ids in ``[0, 100)``;
  a model with ``vocab_size < 100`` crashed inside the embedding. Dummy inputs
  must be bounded by the model's real vocabulary.
* ``0653db5a`` — GGUF self-export reset a non-default norm epsilon to the loader
  default (RMS norm scaled differently means wrong inference).
* ``a42a3789`` — the GGUF payload serializer wrote NaN/Inf weights straight into
  the file (or crashed with an unrelated message in a quantizer); a diverged
  checkpoint must be refused, not silently exported.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.export._wrapper import model_vocab_size
from llm.export.gguf.exporter import _model_norm_eps
from llm.export.gguf.spec import GGMLQuantizationType
from llm.export.gguf.writer import GGUFError, _encode_payload
from llm.models.config import ModelConfig
from llm.models.decoder import DecoderModel
from llm.training.core.config import DataConfig


@settings(
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    source=st.sampled_from(["local", "hf", "dedup_local", "dedup_hf"]),
    knob=st.sampled_from(["seen_hashes_path", "write_seen_hashes", "hash_algo"]),
)
def test_dedup_knobs_warn_only_without_a_dedup_source(source: str, knob: str, caplog: pytest.LogCaptureFixture) -> None:
    values = {"seen_hashes_path": "seen_hashes.txt", "write_seen_hashes": True, "hash_algo": "sha1"}
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="llm.training.core.config"):
        DataConfig(data_source=source, **{knob: values[knob]})
    warned = [record for record in caplog.records if "no effect" in record.getMessage()]
    assert bool(warned) is (not source.startswith("dedup_"))


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(rope_theta=st.sampled_from([500000.0, 50000.0]))
def test_rope_theta_warns_when_explicitly_set_without_rope(rope_theta: float, caplog: pytest.LogCaptureFixture) -> None:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="llm.models.config"):
        ModelConfig(rope_theta=rope_theta)  # use_rope defaults to False
    assert any("rope_theta" in record.getMessage() for record in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="llm.models.config"):
        ModelConfig(rope_theta=rope_theta, use_rope=True)
        ModelConfig()  # default value, not explicitly set
    assert not [record for record in caplog.records if "rope_theta" in record.getMessage()]


@settings(max_examples=10, deadline=None)
@given(vocab_size=st.sampled_from([8, 16, 64]))
def test_the_export_vocab_is_the_models_embedding_rows(vocab_size: int) -> None:
    model = DecoderModel(vocab_size=vocab_size, hidden_size=8, num_layers=1, num_heads=1, max_seq_len=16)
    assert model_vocab_size(model) == vocab_size
    assert model_vocab_size(torch.nn.Identity()) is None


@settings(max_examples=10, deadline=None)
@given(norm_eps=st.sampled_from([1e-6, 1e-5, 1e-3]))
def test_the_export_records_the_models_live_norm_epsilon(norm_eps: float) -> None:
    model = DecoderModel(
        vocab_size=16,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=16,
        norm_impl="rms_norm",
        norm_eps=norm_eps,
    )
    assert _model_norm_eps(model) == pytest.approx(norm_eps)
    assert _model_norm_eps(torch.nn.Identity()) == pytest.approx(1e-5)


@settings(max_examples=20, deadline=None)
@given(bad=st.sampled_from([float("nan"), float("inf"), float("-inf")]))
def test_the_gguf_payload_refuses_non_finite_weights(bad: float) -> None:
    values = np.array([1.0, 2.0, bad, 4.0], dtype=np.float32)
    with pytest.raises(GGUFError, match="non-finite"):
        _encode_payload(values, GGMLQuantizationType.F32)


@settings(max_examples=10, deadline=None)
@given(value=st.floats(min_value=-2.0, max_value=2.0))
def test_the_f32_payload_round_trips_finite_values(value: float) -> None:
    payload = _encode_payload(np.array([value, -value], dtype=np.float32), GGMLQuantizationType.F32)
    decoded = np.frombuffer(payload, dtype="<f4")
    np.testing.assert_allclose(decoded, np.array([value, -value], dtype=np.float32))
