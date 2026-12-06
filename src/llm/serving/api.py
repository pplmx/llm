"""FastAPI application factory for the serving API.

This module wires the pieces together:

- :class:`RequestIDMiddleware` (request correlation + access log)
- exception handlers that map every failure to the structured envelope
  in :mod:`llm.serving.errors`
- the four routers (health, generate, chat, completions)
- :class:`prometheus_fastapi_instrumentator.Instrumentator`

All endpoint logic lives in the routers; this file stays focused on
process wiring (logging setup, lifespan, app construction) so adding a
new endpoint doesn't grow it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import Depends, FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from pythonjsonlogger import json

from llm.serving.auth import (
    api_key_header,
    authorization_header,
    get_api_key,
    is_loopback,
)
from llm.serving.auth import is_loopback as _is_loopback
from llm.serving.batch_engine import ContinuousBatchingEngine
from llm.serving.chat_template import (
    DEFAULT_CHAT_GENERATION_PREFIX,
    DEFAULT_CHAT_MESSAGE_TEMPLATE,
)
from llm.serving.chat_template import (
    messages_to_prompt as _messages_to_prompt,
)
from llm.serving.config import ServingConfig
from llm.serving.errors import register_exception_handlers
from llm.serving.generation_service import ServingGenerationService
from llm.serving.metrics import METRICS
from llm.serving.middleware import RequestBodySizeLimit, RequestIDMiddleware
from llm.serving.routers import chat as chat_router
from llm.serving.routers import completions as completions_router
from llm.serving.routers import generate as generate_router
from llm.serving.routers import health as health_router
from llm.serving.routers import responses as responses_router

# Backwards-compat re-exports. The auth, chat-template, middleware, and
# CLI helpers moved out of ``llm.serving.api`` during T2 #16, but their
# previous names remain importable from this module so existing call
# sites (and tests) keep working.
__all__ = [
    "DEFAULT_CHAT_GENERATION_PREFIX",
    "DEFAULT_CHAT_MESSAGE_TEMPLATE",
    "_is_loopback",
    "_messages_to_prompt",
    "api_key_header",
    "app",
    "authorization_header",
    "config",
    "get_api_key",
    "is_loopback",
]


def main() -> None:
    """Backwards-compat entry point.

    Real implementation lives in :mod:`llm.serving.cli`. Kept here as a
    thin alias so ``python -m llm.serving.api`` and ``api.main()`` keep
    working.
    """
    from llm.serving.cli import main as _cli_main

    _cli_main(config=config)


logger = logging.getLogger()
_log_handler = logging.StreamHandler(sys.stdout)
_formatter = json.JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
_log_handler.setFormatter(_formatter)
logger.addHandler(_log_handler)

config = ServingConfig()
logger.setLevel(config.log_level)

# Concurrency control: bound concurrent in-flight generations regardless of
# FastAPI's worker count.
inference_semaphore = asyncio.Semaphore(config.max_concurrent_requests)


def apply_config(config_: ServingConfig) -> None:
    """Replace the module-level config and propagate it to the bound objects.

    uvicorn loads this module by import string (``"llm.serving.api:app"``), so
    every entry point that builds a ``ServingConfig`` *before* the server
    starts — ``llm serve --config X.yaml``, the ``--host``/``--port`` flags, a
    caller passing a pre-built config — has to hand it over explicitly.
    Without this, the module rebuilt a SECOND config from env vars at import
    time and the caller's object was silently discarded. Measured on
    ``llm serve --config`` with ``api_key: secret-in-yaml``: ``/generate`` and
    ``/metrics`` both answered **200 with no auth header**, because the app
    read ``api_key=None`` from the discarded default while the YAML value
    never left the CLI's local object. The bind address looked correct
    throughout, because uvicorn takes host/port as its own arguments — which
    is exactly why the loss went unnoticed.

    Must run BEFORE the lifespan starts, since import-time state
    (``max_request_bytes`` on the size-cap middleware, the concurrency
    semaphore, and the logger level) is derived from ``config``. Keeping that
    sequence is why this is a plain function rather than new arguments to
    :func:`main`.
    """
    global config, inference_semaphore
    config = config_
    logger.setLevel(config.log_level)
    # Rebuild rather than mutate: the semaphore's bound is fixed at
    # construction, so a larger ``max_concurrent_requests`` on the object
    # would otherwise leave the old (smaller) limit in effect.
    inference_semaphore = asyncio.Semaphore(config.max_concurrent_requests)


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, Any]:
    """FastAPI lifespan manager — load model, wire routers, log config."""
    logger.info("Starting up...")

    # Refuse to serve anonymous inference on a non-loopback interface, with
    # no api_key configured.  This guard must live in the *lifespan* (which
    # every entrypoint runs — uvicorn, the Docker CMD that launches
    # ``llm.serving.api:app`` directly, and the ``llm serve`` CLI) rather
    # than only in ``cli.main``: a Docker/uvicorn launch that skipped the CLI
    # used to bind 0.0.0.0 with ``api_key=None`` and serve /generate fully
    # anonymously by default.
    #
    # The bind and the guard now share ONE address: the Docker CMD binds
    # ``$LLM_SERVING_HOST`` and this lifespan validates the same
    # ``ServingConfig.host``, so the fail-closed check fires for direct
    # uvicorn launches too.
    from llm.serving.auth import assert_safe_bind

    assert_safe_bind(config.host, config.api_key)

    generation_service = ServingGenerationService.from_config(config)
    # Startup invariant: ``from_config`` either returns a fully-built service or
    # raises. ``shutdown`` is the only thing that clears ``model``, and it cannot
    # have run yet. Stating that here keeps the field honestly optional (it IS
    # None after shutdown) without every downstream line needing a check.
    if generation_service is None or generation_service.model is None:  # pragma: no cover
        raise RuntimeError("server startup produced no generation service with a model")
    tokenizer = generation_service.tokenizer
    # The ``batched`` backend owns its own ContinuousBatchingEngine (built
    # inside ``from_config`` so ``generation_backend=batched`` can start the
    # server at all); reuse it for the step observer and
    # shutdown instead of building a second, unwired engine the service never
    # uses. Every other backend has no engine, so build one for the observer/
    # unload wiring as before.
    engine = getattr(generation_service.backend, "engine", None) or ContinuousBatchingEngine.from_serving_config(
        config,
        model=generation_service.model,
        tokenizer=tokenizer,
    )

    # Publish ``llm_batch_fill_ratio`` after every ``engine.step()``.
    # Called under the engine's step lock so observers see a consistent
    # post-step snapshot of the slot allocator.
    # ``record_batch_fill_ratio`` takes keyword-only args while the engine
    # invokes observers with a positional ``StepStats``; adapt at the wiring
    # point so every step publishes the metric.
    engine.set_step_observer(_step_observer)

    # Inject dependencies into the routers. Done here (not at import time)
    # so unit tests can replace them via ``monkeypatch.setattr`` on the
    # module-level attributes without instantiating a real model.
    generate_router.configure(config, generation_service, inference_semaphore, METRICS)
    chat_router.configure(config, inference_semaphore, METRICS)
    completions_router.configure(config, inference_semaphore, METRICS)
    responses_router.configure(config, inference_semaphore, METRICS)

    _log_server_config(generation_service, config)

    try:
        yield
    finally:
        engine.unload_model()
        generation_service.shutdown()
        logger.info("Shutting down...")


def _attention_impl_of(model: object) -> str | None:
    """The attention backend the loaded model actually uses, if discoverable.

    ``ServingConfig.attn_impl`` is a fallback for building a model without a
    checkpoint; for a loaded model the backend comes from the checkpoint, so the
    config value can be wrong in the log line as well.
    """
    blocks = getattr(model, "transformer_blocks", None)
    if not blocks:
        return None
    name = type(blocks[0].self_attn).__name__
    return {"MultiHeadAttention": "mha", "MultiLatentAttention": "mla", "FlashAttention": "flash_attn"}.get(name)


def _log_server_config(
    generation_service: ServingGenerationService,
    config: ServingConfig,
) -> None:
    """Emit a single structured JSON line describing the running server.

    Operators rely on this for incident triage: which model is loaded, on
    which device, with which attention impl, with prefix cache on/off,
    etc. Never log the api_key value itself — only whether it is set.
    """
    from llm.utils.common import count_parameters

    model = generation_service.model
    if model is None:  # pragma: no cover - called during startup, before shutdown
        raise RuntimeError("cannot log server config: the generation service has no model")
    total_params, trainable_params = count_parameters(model)
    try:
        first_param = next(model.parameters())
        dtype_str = str(first_param.dtype)
        device_str = str(first_param.device)
    except StopIteration:
        dtype_str = "unknown"
        device_str = "unknown"

    logger.info(
        "server_config",
        extra={
            "event": "server_config",
            "model_class": type(model).__name__,
            "param_count_total": total_params,
            "param_count_trainable": trainable_params,
            "dtype": dtype_str,
            "device": device_str,
            # Report what the MODEL actually runs with, not what the serving
            # config asked for. For a loaded checkpoint the two differ: the
            # architecture comes from the checkpoint's sidecar, while
            # ``ServingConfig`` only supplies fallbacks. Measured on a
            # checkpoint trained at ``max_seq_len=16``, this line said 128 (the
            # ServingConfig default) while the model ran at 16 — the one number
            # an operator compares when a prompt is rejected for exceeding the
            # context window.
            "max_seq_len": getattr(model, "max_seq_len", config.max_seq_len),
            "attn_impl": _attention_impl_of(model) or config.attn_impl,
            "mlp_impl": config.mlp_impl,
            # Keep the requested value visible when it differs, so a config that
            # silently did nothing is not mistaken for one that took effect.
            "max_seq_len_requested": config.max_seq_len,
            "generation_backend": config.generation_backend,
            "enable_prefix_cache": config.enable_prefix_cache,
            "use_paged_attention": config.use_paged_attention,
            "api_key_set": bool(config.api_key),
        },
    )


def _step_observer(stats) -> None:
    """Adapt a ``StepStats`` to :meth:`ServingMetrics.record_batch_fill_ratio`.

    The engine invokes observers with a single positional ``StepStats``,
    while ``record_batch_fill_ratio`` takes keyword-only args; this adapter
    bridges the two at the wiring point.
    """
    METRICS.record_batch_fill_ratio(scheduled=stats.scheduled, total_active_slots=stats.total_active_slots)


app = FastAPI(
    title="LLM Inference API",
    description="Simple REST API for LLM text generation.",
    version="0.1.0",
    lifespan=lifespan,
)

# Middleware (order matters: outer middleware runs first on the way in,
# last on the way out — so the request_id is set before anything else
# reads it).
#
# Request-body cap first-added = outermost after the harness sees every
# request, so oversized bodies are rejected before the routers or schema
# validation buffer them. RequestID stays outermost for
# request tracking on every response, including 413s.
# ``max_bytes`` is resolved through a callable so :func:`apply_config` can
# still change the cap: the middleware is constructed during import, and a
# value captured here would freeze whatever the env happened to hold before
# the CLI handed its config over.
app.add_middleware(RequestBodySizeLimit, max_bytes=lambda: config.max_request_bytes)
app.add_middleware(RequestIDMiddleware)

# Routers.
app.include_router(health_router.router)
app.include_router(generate_router.router)
app.include_router(chat_router.router)
app.include_router(completions_router.router)
app.include_router(responses_router.router)

# Prometheus RED metrics + custom /metrics endpoint.
#
# /metrics is guarded with the SAME api_key dependency as the inference
# endpoints: previously Instrumentator.expose registered a
# plain GET /metrics with no auth, so live throughput/latency metadata was
# scrapable by anyone even when api_key was set. When no api_key is
# configured, get_api_key returns None and the endpoint stays open, matching
# the auth policy of the inference routes.
Instrumentator().instrument(app).expose(app, dependencies=[Depends(get_api_key)])


# Centralized error handling — see :func:`llm.serving.errors.register_exception_handlers`.
register_exception_handlers(app, logger=logger)


if __name__ == "__main__":
    # Lazy import so `python -m llm.serving.api` works without
    # pre-loading uvicorn at import time. Route through the Typer
    # ``app`` so a ``--help`` invocation prints usage and exits instead
    # of silently booting uvicorn on a CUDA device.
    from llm.serving.cli import app as _cli_app

    _cli_app()
