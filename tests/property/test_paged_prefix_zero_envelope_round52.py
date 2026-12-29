"""Property tests for paged prefix shortcuts, ZeRO stage validation, envelope errors and CPU compile.

Bugs (all ``example-guard`` records converted in round 52):

* ``6072cd89`` — paged attention + enable_prefix_cache took the dense prefix
  fast path, where ``_copy_kv_between_slots`` is a no-op: a prefix hit
  short-circuited to a 1-token prefill whose KV landed in a brand-new block
  table, silently diverging from the dense path. The shortcut is now gated on
  ``paged_kv_cache is None``.
* ``124273cd`` — after that gate the dense ``SlotPrefixCache`` was never read
  on the paged path, yet ``_lock_step_post`` still inserted an unreachable
  entry per request. Writes now skip the paged path too.
* ``0c28fa2c`` — ``ZeroOptimizer.state_dict()`` marked both stages
  ``_zero_stage1: True`` and recorded no stage, so a Stage-1 checkpoint loaded
  silently in a Stage-2 job. The stage is recorded and cross-stage resume
  raises with both stage numbers.
* ``0e2a5a64`` — real 404/405 responses came from Starlette's default handler
  (no error.code / request_id) and 405 mapped to ``internal``. The handler is
  registered on Starlette's base exception and 405 maps to
  ``method_not_allowed`` while preserving the Allow header.
* ``6a856751`` — ``_compile_if_requested`` refused a CPU target, silently
  turning ``compile_model=True`` into a no-op on every CPU host. It now
  compiles on CPU too and forwards ``compile_mode``.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


class _Tok:
    eos_token_id = 99
    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return list(range(1, len(text) + 1))

    def decode(self, ids) -> str:
        return " ".join(map(str, ids))


def _make_paged_engine(tiny_model, device):
    from llm.serving.batch_engine import ContinuousBatchingEngine

    tiny_model.eval()
    return ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=_Tok(),
        device=str(device),
        max_batch_size=2,
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
        enable_prefix_cache=True,
        max_prefixes=4,
    )


def _finish_prompt(engine, prompt: str, tag: str) -> list[int]:
    from llm.serving.schemas import GenerationRequest, RequestState

    req = GenerationRequest(prompt=prompt, max_new_tokens=3, temperature=0)
    req.request_id = tag
    engine.add_request(req)
    for _ in range(10):
        engine.step()
        seq = engine.scheduler.get_sequence(tag)
        if seq.status == RequestState.FINISHED:
            return list(seq.generated_ids)
    raise AssertionError(f"request {tag} did not finish")


@settings(max_examples=2, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(prompt=st.sampled_from(["hello", "abcd"]))
def test_paged_engine_disables_dense_prefix_shortcut(prompt: str, tiny_model, device) -> None:
    """On the paged path, enable_prefix_cache must not consult the dense prefix shortcut."""
    from unittest.mock import patch

    engine = _make_paged_engine(tiny_model, device)

    def _forbidden(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("paged path consulted the dense SlotPrefixCache shortcut")

    with patch.object(engine.prefix_cache, "get", _forbidden):
        first = _finish_prompt(engine, prompt, "r1")
        second = _finish_prompt(engine, prompt, "r2")
    assert first == second, f"identical prompts diverged on the paged+prefix path: {first} vs {second}"


@settings(max_examples=2, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(prompt=st.sampled_from(["hello", "abcd"]))
def test_paged_path_does_not_populate_dense_prefix_cache(prompt: str, tiny_model, device) -> None:
    """The paged path must not write unreachable entries into the dense SlotPrefixCache."""
    from unittest.mock import patch

    engine = _make_paged_engine(tiny_model, device)

    def _forbidden(*args, **kwargs):  # noqa: ARG001
        raise AssertionError("paged path wrote to the unreachable dense SlotPrefixCache")

    with patch.object(engine.prefix_cache, "put", _forbidden):
        _finish_prompt(engine, prompt, "r1")
    assert not engine.prefix_cache._entries, "paged path populated the dense SlotPrefixCache"


@settings(max_examples=3, deadline=None)
@given(seed=st.sampled_from([0, 1, 2]))
def test_zero_stage_is_recorded_and_cross_stage_load_rejected(seed: int) -> None:
    """ZeroOptimizer state_dict records zero_stage; loading across stages must raise."""
    from llm.training.distributed.zero import ZeroOptimizer, ZeroStage2Optimizer

    torch.manual_seed(seed)
    model1 = torch.nn.Linear(4, 3)
    opt1 = ZeroOptimizer(
        lambda owned: torch.optim.SGD(owned, lr=0.05, momentum=0.9),
        model1.parameters(),
        rank=0,
        world_size=1,
    )
    model1(torch.randn(2, 4)).square().mean().backward()
    opt1.step()
    shard = opt1.state_dict()
    assert shard["zero_stage"] == 1, f"Stage-1 shard must record zero_stage=1, got {shard.get('zero_stage')!r}"

    torch.manual_seed(seed)
    model2 = torch.nn.Linear(4, 3)
    opt2 = ZeroStage2Optimizer(
        lambda owned: torch.optim.SGD(owned, lr=0.05, momentum=0.9),
        model2.parameters(),
        rank=0,
        world_size=1,
    )
    shard2 = opt2.state_dict()
    assert shard2["zero_stage"] == 2, f"Stage-2 shard must record zero_stage=2, got {shard2.get('zero_stage')!r}"
    with pytest.raises(ValueError, match=r"Stage-1.*Stage-2|written by ZeRO Stage"):
        opt2.load_state_dict(shard)
    with pytest.raises(ValueError, match=r"Stage-2.*Stage-1|written by ZeRO Stage"):
        opt1.load_state_dict(shard2)


@settings(max_examples=4, deadline=None)
@given(code=st.sampled_from(["not_found", "method_not_allowed", "payload_too_large"]))
def test_http_error_code_mapping_includes_framework_statuses(code: str) -> None:
    """404/405/413 must map to stable error codes, never 'internal'."""
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from llm.serving.errors import envelope_from_http_exception

    status = {"not_found": 404, "method_not_allowed": 405, "payload_too_large": 413}[code]
    exc = StarletteHTTPException(status_code=status, detail="x")
    env = envelope_from_http_exception(exc, "req-1")
    assert env["error"]["code"] == code, f"HTTP {status} mapped to {env['error']['code']!r}, expected {code!r}"


@settings(max_examples=4, deadline=None)
@given(mode=st.sampled_from(["default", "reduce-overhead"]))
def test_compile_if_requested_compiles_on_cpu(mode: str) -> None:
    """compile_model=True on a CPU path must call torch.compile, not skip."""
    from unittest.mock import patch

    from llm.serving.config import ServingConfig
    from llm.serving.loader import _compile_if_requested

    config = ServingConfig(compile_model=True, device="cpu", compile_mode=mode)
    captured: dict = {}

    def _spy(model, **kwargs):
        captured.update(kwargs)
        return model

    model = torch.nn.Linear(4, 4)
    with patch("llm.serving.loader.torch.compile", _spy):
        out = _compile_if_requested(model, config)
    assert out is model
    assert captured.get("mode") == mode
    assert captured.get("dynamic") is True


@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(path=st.sampled_from(["/does-not-exist", "/nope"]))
def test_unknown_path_returns_envelope_with_request_id(path: str) -> None:
    """Framework 404s must carry the canonical {error:{code,message,request_id}} envelope."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm.serving.errors import register_exception_handlers

    app = FastAPI()
    register_exception_handlers(app)
    client = TestClient(app)
    response = client.get(path)
    assert response.status_code == 404
    body = response.json()
    assert "error" in body, f"404 did not use the error envelope: {body}"
    assert body["error"]["code"] == "not_found"
    assert "request_id" in body["error"]
