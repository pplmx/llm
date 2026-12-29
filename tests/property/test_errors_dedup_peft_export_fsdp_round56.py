"""Property tests for validation-error JSON safety, rank-gated PEFT sidecar and dedup writes, RoPE pre-seeding and FSDP knob forwarding.

Bugs (all ``example-guard`` records converted in round 56):

* ``0809fd03`` — pydantic keeps the raw ValueError in a ``value_error``
  entry's ``ctx["error"]``; feeding that into ``JSONResponse`` raised
  ``TypeError`` inside the 422 handler and answered 500 instead of 422. The
  handler now recursively coerces validation details to JSON-safe primitives.
* ``33225185`` — ``PEFTAdapterCheckpointCallback.on_train_end`` ran on every
  DDP rank, so N processes concurrently wrote/truncated the same sidecar
  path. It is now rank-0-gated.
* ``562befed`` — every DDP rank appended its whole-corpus seen hashes to the
  shared dedup file, bloating it up to world_size times. DedupTextSource only
  persists from rank 0.
* ``4aba3077`` — ``torch.jit.trace`` runs the model twice; RoPE builds its
  cos/sin cache lazily on the first run, making the second differ. The
  exporter now pre-seeds every RotaryPositionEmbedding cache to the example
  length before tracing.
* ``0c39ab6f`` — the engine forwarded only parallel-shape arguments to
  ``wrap_model_for_training``, silently dropping ``fsdp_mixed_precision`` /
  ``fsdp_auto_wrap_min_params`` / ``fsdp_cpu_offload`` from the config. All
  three are now forwarded explicitly.
"""

from __future__ import annotations

import json

import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=5, deadline=None)
@given(count=st.integers(min_value=1, max_value=3))
def test_validation_error_envelope_is_json_serializable(count: int) -> None:
    """A RequestValidationError carrying a ValueError in ctx must serialize to JSON."""
    from fastapi.exceptions import RequestValidationError

    from llm.serving.errors import envelope_from_validation_error

    errors = [
        {
            "type": "value_error",
            "loc": ("body", "field", i),
            "msg": "bad value",
            "input": object(),
            "ctx": {"error": ValueError(f"bad value {i}")},
        }
        for i in range(count)
    ]
    exc = RequestValidationError(errors)
    envelope = envelope_from_validation_error(exc, "req-1")
    serialized = json.dumps(envelope)
    parsed = json.loads(serialized)
    assert parsed["error"]["code"] == "invalid_request"
    assert parsed["error"]["request_id"] == "req-1"
    entries = parsed["error"]["details"]["errors"]
    assert len(entries) == count
    for entry in entries:
        ctx_error = entry["ctx"]["error"]
        assert ctx_error["type"] == "ValueError"
        assert "message" in ctx_error


@settings(max_examples=3, deadline=None)
@given(rank=st.sampled_from([1, 2, 3]))
def test_peft_sidecar_write_is_rank_zero_only(rank: int, tmp_path_factory) -> None:
    """PEFTAdapterCheckpointCallback.on_train_end must not write on non-zero ranks."""
    import torch.nn as nn

    from llm.core.lora import LoRALinear
    from llm.training.core.callbacks import PEFTAdapterCheckpointCallback

    class _MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = _MLP()
    model.fc = LoRALinear(model.fc, rank=2, alpha=4.0)
    sidecar = tmp_path_factory.mktemp("peft") / "adapter.bin"

    class _Engine:
        pass

    engine = _Engine()
    engine.model = model
    engine.rank = rank
    cb = PEFTAdapterCheckpointCallback(peft_method="lora", peft_save_path=str(sidecar))
    cb.set_engine(engine)  # type: ignore[arg-type]
    cb.on_train_end()

    assert not sidecar.exists(), f"rank {rank} wrote the shared PEFT sidecar (must be rank-0 only)"


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(rank=st.sampled_from([1, 2]))
def test_dedup_nonzero_rank_does_not_persist_hashes(rank: int, tmp_path_factory) -> None:
    """Non-zero ranks must not append to the shared dedup seen-hashes file."""
    from unittest.mock import patch

    from llm.data.sources import DedupTextSource, LocalLineTextSource

    tmp_path = tmp_path_factory.mktemp("dedup")
    data_path = tmp_path / "data.txt"
    data_path.write_text("a\nb\na\n", encoding="utf-8")
    seen_path = tmp_path / "seen.txt"
    seen_path.write_text("", encoding="utf-8")

    source = DedupTextSource(
        LocalLineTextSource(data_path),
        seen_hashes_path=seen_path,
        write_seen_hashes=True,
    )
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=rank),
    ):
        list(source.iter_texts())

    assert seen_path.read_text(encoding="utf-8") == "", f"rank {rank} appended to the shared seen file"


@settings(max_examples=2, deadline=None)
@given(seq_len=st.sampled_from([8, 16]))
def test_torchscript_export_preseed_rope_cache(seq_len: int, tmp_path_factory) -> None:
    """Exporting a RoPE model to TorchScript must succeed by pre-seeding its cos/sin caches."""
    from llm.export.torchscript import export_to_torchscript
    from llm.models.decoder import DecoderModel

    model = DecoderModel(vocab_size=128, hidden_size=32, num_layers=1, num_heads=2, max_seq_len=64, use_rope=True)
    out = tmp_path_factory.mktemp("ts") / "model.pt"
    export_to_torchscript(model, out, example_inputs=torch.randint(0, 128, (1, seq_len)))
    assert out.exists()
    assert out.stat().st_size > 0
    loaded = torch.jit.load(str(out))
    assert loaded is not None


@settings(max_examples=3, deadline=None)
@given(field_value=st.sampled_from([("fsdp_mixed_precision", "fp32"), ("fsdp_cpu_offload", True)]))
def test_engine_forwards_fsdp_knobs_to_wrapper(field_value) -> None:
    """TrainingEngine must forward the config's FSDP knobs to wrap_model_for_training."""
    from unittest.mock import MagicMock, patch

    from llm.training.core.config import Config
    from llm.training.core.engine import TrainingEngine
    from llm.training.tasks.sft_task import SFTTask

    field, value = field_value
    cfg = Config()
    cfg.model.hidden_size = 8
    cfg.model.num_heads = 2
    cfg.model.intermediate_size = 16
    cfg.model.num_layers = 1
    cfg.model.vocab_size = 32
    cfg.model.max_seq_len = 8
    cfg.training.epochs = 1
    setattr(cfg.distributed, field, value)

    empty_iter = MagicMock()
    empty_iter.__iter__ = MagicMock(return_value=iter([]))
    empty_iter.__len__ = MagicMock(return_value=0)
    loader_pair = (empty_iter, None)
    fake_dm = MagicMock(
        train_dataloader=MagicMock(return_value=loader_pair),
        val_dataloader=MagicMock(return_value=loader_pair),
        is_streaming=False,
    )
    captured: dict = {}

    def _capture(model, **kwargs):
        captured.update(kwargs)
        return model

    with patch("llm.training.core.engine.wrap_model_for_training", side_effect=_capture):
        task = SFTTask(cfg, data_module=fake_dm)
        task.build_model = lambda: torch.nn.Linear(cfg.model.hidden_size, cfg.model.vocab_size)
        TrainingEngine(config=cfg, task=task, rank=0, world_size=1, data_module=fake_dm, callbacks=None)

    assert field in captured, f"engine never forwarded {field}; passed keys: {sorted(captured)}"
    assert captured[field] == value
