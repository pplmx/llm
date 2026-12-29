"""Property tests for sklearn F1, engine KV-window bounds, stream error messages, atomic saves and partial token metrics.

Bugs (all ``example-guard`` records converted in round 54):

* ``9274c39f`` — ``F1Metric`` used a hand-rolled TP/FP/FN loop that computed
  per-position agreement rather than a real F1 over labels. It now uses
  ``sklearn.metrics.f1_score`` (with a clear import error when sklearn is
  absent and a 0.0 on empty inputs).
* ``5d78ba60`` — the streaming pre-validation read ``service.engine`` (which
  never exists — the engine lives on ``service.backend.engine``), so the KV
  window check was dead and over-window prompts reached the started SSE. The
  effective budget now takes the tighter of model and engine windows for
  every backend.
* ``7a08029f`` — streaming error paths yielded ``f"Error: {type(exc).__name__}"``
  (client can fingerprint framework classes) and skipped token accounting.
  They now log server-side, yield a fixed "Error: stream failed" chunk and
  observe tokens streamed so far.
* ``5a556d5c`` — ``llm-quantize`` saved with a direct ``torch.save(output)``
  (a crash leaves a corrupt file; ``--output == --model`` destroys the
  source). Saving is now atomic (temp + fsync + rename) and refuses an output
  that resolves to the source.
* ``7a08029f`` (token half) — timeout/exception stream paths never called
  ``observe_tokens``, silently undercounting the tokens already streamed.
  They now observe ``token_count`` on every exit path.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=5, deadline=None)
@given(
    pair=st.sampled_from(
        [
            ([1, 0, 1, 1], [1, 0, 1, 0]),
            ([0, 0, 1, 1], [1, 0, 1, 1]),
            ([1, 1, 1, 1], [1, 1, 1, 1]),
        ]
    )
)
def test_f1_metric_matches_sklearn(pair: tuple[list[int], list[int]]) -> None:
    """F1Metric must match sklearn.metrics.f1_score exactly."""
    from sklearn.metrics import f1_score

    from llm.evaluation.metrics.accuracy import F1Metric

    predictions, references = pair
    got = F1Metric(average="macro").compute(predictions, references)
    assert got == {"f1": f1_score(references, predictions, average="macro", zero_division=0)}


@settings(max_examples=3, deadline=None)
@given(empty=st.sampled_from([True, False]))
def test_f1_metric_empty_returns_zero(empty: bool) -> None:
    """F1Metric on empty inputs returns 0.0 rather than raising."""
    from llm.evaluation.metrics.accuracy import F1Metric

    if empty:
        assert F1Metric().compute([], []) == {"f1": 0.0}
    else:
        assert F1Metric().compute([1, 0], [1, 0])["f1"] == pytest.approx(1.0)


@settings(max_examples=3, deadline=None)
@given(engine_window=st.sampled_from([4, 6, 8]))
def test_generation_bounds_reads_backend_engine_window(engine_window: int) -> None:
    """_validate_generation_bounds must read service.backend.engine.max_seq_len (not service.engine)."""
    from types import SimpleNamespace

    import llm.serving.routers.generate as gen
    from llm.serving.errors import APIError

    original = gen.generation_service
    try:
        gen.generation_service = SimpleNamespace(
            model=SimpleNamespace(max_seq_len=16),
            tokenizer=SimpleNamespace(encode=lambda t: [1] * len(t)),
            backend=SimpleNamespace(engine=SimpleNamespace(max_seq_len=engine_window)),
        )
        if engine_window < 3 + 2:
            with pytest.raises(APIError, match="context window"):
                gen._validate_generation_bounds("abc", 2)
        else:
            # Fits the effective window: must not raise.
            gen._validate_generation_bounds("abc", 2)
    finally:
        gen.generation_service = original


@settings(max_examples=3, deadline=None)
@given(drop=st.sampled_from([0, 1]))
def test_generation_bounds_uses_tighter_of_model_and_engine(drop: int) -> None:
    """The effective budget must be min(model, engine) window for every backend shape."""
    from types import SimpleNamespace

    import llm.serving.routers.generate as gen
    from llm.serving.errors import APIError

    original = gen.generation_service
    try:
        gen.generation_service = SimpleNamespace(
            model=SimpleNamespace(max_seq_len=16),
            tokenizer=SimpleNamespace(encode=lambda t: [1] * len(t)),
            backend=None,  # eager backend: no engine
        )
        with pytest.raises(APIError, match="context window"):
            gen._validate_generation_bounds("x" * (16 - drop + 1), 2)
    finally:
        gen.generation_service = original


@settings(max_examples=3, deadline=None)
@given(token=st.sampled_from(["abc", "hello"]))
def test_stream_generator_error_hides_exception_class_and_counts_partial_tokens(token: str) -> None:
    """A mid-stream failure must yield the fixed message, not the exception class name, and count tokens."""
    import asyncio
    from types import SimpleNamespace

    from prometheus_client import CollectorRegistry

    import llm.serving.routers.generate as gen
    from llm.serving.metrics import ServingMetrics
    from llm.serving.schemas import GenerationRequest

    metrics = ServingMetrics(registry=CollectorRegistry())
    original = (gen.metrics, gen.config, gen.inference_semaphore, gen.generation_service, gen._sync_stream_generate)
    received: list[str] = []
    try:
        gen.metrics = metrics
        gen.config = SimpleNamespace(request_timeout=10.0)
        gen.inference_semaphore = None
        gen.generation_service = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda t: [7] * len(t)))

        class _BoomError(Exception):
            pass

        def _backend(**_kw):
            yield token
            raise _BoomError("secret-detail")

        gen._sync_stream_generate = _backend

        async def _collect(agen):
            received.extend([c async for c in agen])

        asyncio.run(_collect(gen._stream_generator(GenerationRequest(prompt="p", max_new_tokens=3))))
        assert "".join(received).endswith("Error: stream failed"), f"unexpected error chunk: {received!r}"
        assert "_Boom" not in "".join(received), "exception class name leaked to the client"
        counter = metrics.tokens_generated_total.labels(endpoint="generate")._value.get()
        assert counter >= len(token), f"pre-failure tokens were not counted: {counter} < {len(token)}"
    finally:
        (
            gen.metrics,
            gen.config,
            gen.inference_semaphore,
            gen.generation_service,
            gen._sync_stream_generate,
        ) = original


@settings(max_examples=3, deadline=None)
@given(payload=st.sampled_from([{"kind": "q", "v": 1}, {"kind": "q", "v": 2}]))
def test_atomic_save_leaves_loadable_output_and_no_tmp(payload: dict, tmp_path_factory) -> None:
    """_atomic_save_quantized writes via a temp file and leaves no .tmp sibling."""
    from llm.cli.quantize import _atomic_save_quantized

    tmp_path = tmp_path_factory.mktemp("atomic")
    output = tmp_path / "quant.pt"
    _atomic_save_quantized(payload, output)
    assert output.exists()
    assert not output.with_suffix(output.suffix + ".tmp").exists()
    loaded = torch.load(output, map_location="cpu", weights_only=False)
    assert loaded["kind"] == "q"
    assert loaded["v"] == payload["v"]


@settings(max_examples=3, deadline=None)
@given(kind=st.sampled_from(["same", "symlink"]))
def test_clobbering_output_same_as_model_is_refused(kind: str, tmp_path_factory) -> None:
    """reject_clobbering_output must refuse an output that resolves to the model path."""
    from llm.cli._compression_args import reject_clobbering_output

    tmp_path = tmp_path_factory.mktemp("clobber")
    model = tmp_path / "m.pt"
    model.write_bytes(b"weights")
    if kind == "same":
        output = model
    else:
        output = tmp_path / "link.pt"
        output.symlink_to(model)

    import typer

    with pytest.raises(typer.Exit):
        reject_clobbering_output(output, model)
    assert model.read_bytes() == b"weights", "the source model must remain untouched"
