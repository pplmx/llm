"""Property tests for CLI config validation, ASGI 413 framing and quantized blob loading.

Bugs (all ``example-guard`` records converted in round 53):

* ``49dec555`` — an explicit ``llm serve --config /nonexistent.yaml`` silently
  used the defaults (no warning, no non-zero exit) because
  ``ServingConfig.from_yaml`` returns defaults for a missing path. The CLI now
  validates the explicit path and exits non-zero with an actionable message.
* ``06d58ca1`` — the CLI resolved a config but never handed it to the app
  uvicorn actually serves (``api.apply_config``), so a YAML ``api_key`` never
  reached auth and the server served anonymously. ``main`` now applies the
  config before starting uvicorn.
* ``8d958143`` — ``RequestBodySizeLimit`` sent ``http.response.start`` with a
  ``Content-Length`` but no ``http.response.body`` (an ASGI protocol
  violation); it now sends the complete envelope-shaped 413 body with the
  request id and a matching content length.
* ``0d838934`` — serving treated a bare ``nn.Module`` quantized blob as a
  checkpoint dict and crashed; ``load_training_checkpoint`` now detects bare
  modules and serves them directly, and strips the legacy ``_orig_mod.``
  compile prefix from checkpoint state dicts.
* ``5fc41675`` — non-streaming routes reported token counts and
  finish_reason from ``len(completion)``; chat now derives completion_tokens
  and finish_reason from ``_token_count`` (the tokenizer-aware counter).
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(kind=st.sampled_from(["missing", "directory"]))
def test_serve_cli_rejects_missing_config_path(kind: str, tmp_path) -> None:
    """An explicit --config that is missing or a directory must exit non-zero."""
    import typer
    from typer.testing import CliRunner

    from llm.serving.cli import serve

    app = typer.Typer()
    app.command()(serve)
    runner = CliRunner()
    if kind == "missing":
        path = tmp_path / "does_not_exist.yaml"
    else:
        path = tmp_path / "config_dir"
        path.mkdir()

    from unittest.mock import patch

    with patch("llm.serving.cli.main", lambda *a, **k: None):
        result = runner.invoke(app, ["--config", str(path)])
    assert result.exit_code != 0, f"{kind} --config must not start the server"
    if kind == "missing":
        assert "not found" in result.output.lower()


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(port=st.sampled_from([8123, 9999]))
def test_serve_cli_hands_config_to_the_app(port: int) -> None:
    """main(config) must call api.apply_config so uvicorn's app sees the resolved config."""
    from unittest.mock import patch

    from llm.serving import api
    from llm.serving.cli import main
    from llm.serving.config import ServingConfig

    config = ServingConfig(host="127.0.0.1", port=port, api_key="secret-in-yaml")
    original_apply = api.apply_config
    applied: list[ServingConfig] = []
    uvicorn_calls: list[tuple] = []

    def _spy(cfg):
        applied.append(cfg)

    try:
        with (
            patch.object(api, "apply_config", _spy),
            patch("uvicorn.run", lambda *a, **k: uvicorn_calls.append((a, k))),
        ):
            main(config)
        assert applied, "main() must apply the resolved config to the app"
        assert applied[0] is config
        assert uvicorn_calls, "main() must start uvicorn"
        assert uvicorn_calls[0][1].get("port") == port
    finally:
        api.apply_config = original_apply
    _ = pytest  # kept for symmetry with the other tests


class _RecordingSend:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def __call__(self, message: dict) -> None:
        self.messages.append(message)

    @property
    def types(self) -> list[str]:
        return [m["type"] for m in self.messages]

    @property
    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.messages if m["type"] == "http.response.body")

    @property
    def start(self) -> dict:
        return next(m for m in self.messages if m["type"] == "http.response.start")


async def _unreachable_app(*_args):
    raise AssertionError("the size cap must reject before the app runs")


@settings(max_examples=4, deadline=None)
@given(payload_bytes=st.sampled_from([1024, 2048, 4096]))
def test_413_sends_complete_envelope_response(payload_bytes: int) -> None:
    """The 413 must send start AND body with matching content-length, in envelope shape."""
    import asyncio
    import json

    from llm.serving.errors import ErrorCode
    from llm.serving.middleware import RequestBodySizeLimit

    async def _no_body_receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    send = _RecordingSend()
    mw = RequestBodySizeLimit(_unreachable_app, max_bytes=payload_bytes)
    scope = {"type": "http", "method": "POST", "path": "/echo", "headers": [(b"content-length", b"99999999")]}
    asyncio.run(mw(scope, _no_body_receive, send))

    assert send.types == ["http.response.start", "http.response.body"], f"incomplete ASGI response: {send.types}"
    assert send.start["status"] == 413
    declared = int(dict(send.start["headers"])[b"content-length"])
    assert declared == len(send.body), f"declared content-length {declared} != bytes sent {len(send.body)}"
    envelope = json.loads(send.body)
    assert envelope["error"]["code"] == ErrorCode.PAYLOAD_TOO_LARGE.value
    assert "request_id" in envelope["error"]


@settings(max_examples=3, deadline=None)
@given(seed=st.sampled_from([0, 1, 2]))
def test_load_training_checkpoint_detects_bare_module_blob(seed: int, tmp_path_factory) -> None:
    """A bare nn.Module blob (quantize output) must be detected and returned as model_obj."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import load_training_checkpoint

    torch.manual_seed(seed)
    model = DecoderModel(vocab_size=32, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    path = tmp_path_factory.mktemp("blob") / "quantized.pt"
    torch.save(model, path)

    ckpt = load_training_checkpoint(path)
    assert ckpt.model_obj is not None, "a bare nn.Module blob must be exposed as model_obj"
    assert isinstance(ckpt.model_obj, DecoderModel)


@settings(max_examples=4, deadline=None)
@given(seed=st.sampled_from([3, 4, 5]))
def test_load_training_checkpoint_strips_orig_mod_prefix(seed: int, tmp_path_factory) -> None:
    """Legacy compiled checkpoints with _orig_mod. keys must load with those keys stripped."""
    from llm.models.decoder import DecoderModel
    from llm.serving.loader import load_training_checkpoint
    from llm.training.distributed import model_state_dict

    torch.manual_seed(seed)
    model = DecoderModel(vocab_size=32, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    plain = model_state_dict(model)
    prefixed = {f"_orig_mod.{key}": value for key, value in plain.items()}

    path = tmp_path_factory.mktemp("pref") / "legacy_ckpt.pt"
    torch.save({"model_state": prefixed, "model_config": {}, "epoch": 0}, path)

    ckpt = load_training_checkpoint(path)
    assert not any(key.startswith("_orig_mod.") for key in ckpt.model_state), (
        "legacy _orig_mod. prefix must be stripped from the loaded state dict"
    )
    assert set(ckpt.model_state) == set(plain)
