"""Text generation endpoints (``/generate``, ``/batch_generate``)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from llm.serving.auth import get_api_key
from llm.serving.batch_engine import ContinuousBatchingEngine, NoFreeSlotsError
from llm.serving.config import ServingConfig
from llm.serving.errors import DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS, APIError, ErrorCode
from llm.serving.metrics import METRICS, ServingMetrics
from llm.serving.scheduler import QueueFullError, Scheduler
from llm.serving.schemas import (
    BatchGenerationRequest,
    BatchGenerationResponse,
    GenerationRequest,
    GenerationResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["generate"])


@contextlib.asynccontextmanager
async def _null_cm():
    """Async no-op context manager for when the semaphore is not configured.

    Used as a fallback in request handlers so the ``async with`` block is
    always valid even if ``configure()`` was never called (which would be
    a programming error caught by ``_require_generation_service`` later).
    """
    yield


# Module-level references are set by ``llm.serving.api`` during lifespan
# startup. Keeping them here (instead of in the router closure) preserves
# the same module-level shape as before, so any future process-level
# instrumentation (e.g. a /debug route) can reach them without
# dependency-injection refactors.
config: ServingConfig | None = None
generation_service = None  # ServingGenerationService; see llm.serving.generation_service
inference_semaphore: asyncio.Semaphore | None = None
# ``metrics`` is bound to the module-level singleton by default so tests
# that import this module without calling ``configure`` still observe
# their writes (against the default registry). Lifespan re-binds to the
# same singleton, so production and tests see one consistent set of
# counters.
metrics: ServingMetrics = METRICS


def configure(
    config_: ServingConfig,
    generation_service_,
    semaphore_: asyncio.Semaphore,
    metrics_: ServingMetrics | None = None,
) -> None:
    """Bind the module-level references.

    Called once during FastAPI lifespan startup. Importing this module
    without configuring first will yield None values and the endpoints
    will refuse to serve (the ``RuntimeError`` below is a programming
    error, not a runtime condition).
    """
    global config, generation_service, inference_semaphore, metrics
    config = config_
    generation_service = generation_service_
    inference_semaphore = semaphore_
    if metrics_ is not None:
        metrics = metrics_


def _require_generation_service():
    if generation_service is None:
        raise RuntimeError("Generation service not initialized")
    return generation_service


def _plain_token_count(encoder: Any, text: str) -> int:
    """Token count for ``text``, assuming it holds no special markers."""
    try:
        encoded = encoder(text)
    except KeyError, ValueError, TypeError, RuntimeError:
        return len(text)
    if isinstance(encoded, (list, tuple)):
        return len(encoded)
    numel = getattr(encoded, "numel", None)
    if numel is not None and getattr(encoded, "ndim", None) == 1:
        return int(numel())
    return len(text)


def _strip_prompt_echo(prompt: str, generated_text: str) -> str:
    """Drop a prompt the backend echoed back, leaving the completion only.

    The eager backend's ``generate()`` returns ``prompt + completion`` while
    its ``stream()`` yields chunks only, so every non-streaming route has to
    strip the prefix to report a completion. ``str.removeprefix`` is exactly
    the guard the routes used to spell out by hand (``text[len(prompt):] if
    text.startswith(prompt) else text``) — it is a no-op when the prefix is
    absent, so a model that legitimately does not repeat the prompt is
    returned verbatim instead of being over-trimmed.

    Shared here rather than repeated per route: the five copies had already
    drifted in their comments and one route (``/v1/batch_generate``) had
    re-implemented it inside a loop.
    """
    return generated_text.removeprefix(prompt)


def _token_count(text: str) -> int:
    """The generated token count for ``text`` (non-streaming responses).

    The non-streaming routes used ``len(text)`` — a char-count proxy that is
    exact for character-level tokenizers but wrong for HF/BPE tokenizers
    (one token spans several chars), and it diverged from the streaming path
    (serving deep-dive FINDING 4). Re-encode ``text`` with the serving
    tokenizer for the true count; a tokenizer that is unset or fails to
    round-trip its own output falls back to ``len(text)``.

    A SPECIAL MARKER *inside* mixed text is where re-encoding lies.
    ``SimpleCharacterTokenizer.encode`` returns one id only when the whole
    string IS a declared marker; for ``"a<BOS>b"`` it falls through to the
    per-character loop and yields 7 ids for text generation produced as 3
    tokens. Token counts feed BOTH ``usage.completion_tokens`` and the
    ``finish_reason`` heuristic (``count >= max_tokens`` → ``"length"``), so the
    inflation made a request that stopped early report "length" and claim more
    tokens than it was allowed to produce — measured against a live server, 1 of
    12 requests reported 34 tokens against a budget of 30.

    Each marker occurrence counts as ONE token, and only the stretches between
    markers are re-encoded — which is how the generator emitted them.
    """
    service = generation_service
    tokenizer = getattr(service, "tokenizer", None)
    encoder = getattr(tokenizer, "encode", None)
    if encoder is None:
        return len(text)

    markers = [
        marker
        for marker in (
            getattr(tokenizer, "bos_char", None),
            getattr(tokenizer, "eos_char", None),
            getattr(tokenizer, "pad_char", None),
        )
        if isinstance(marker, str) and marker and marker in text
    ]
    if not markers:
        return _plain_token_count(encoder, text)

    # Longest first, so a marker containing another one is not mis-split.
    markers.sort(key=len, reverse=True)
    total = 0
    rest = text
    for marker in markers:
        occurrences = rest.count(marker)
        if not occurrences:
            continue
        total += occurrences  # one token per occurrence
        rest = rest.replace(marker, "")
    if rest:
        total += _plain_token_count(encoder, rest)
    return total


# Own thread pool for the streaming bridge instead of ``asyncio.to_thread``:
# ``asyncio.to_thread`` uses the loop's default executor, and
# ``asyncio.run``'s ``shutdown_default_executor`` JOINS it — a stalled
# stream's abandoned ``next()`` would then block the whole test/CLI teardown
# for the duration of the stall. A module-level executor is never joined by
# the loop, and abandoned threads are free to finish (and release the sync
# generator's slot) on their own.
_sync_stream_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm-sync-stream")


def _close_sync_iterator(iterator: Any) -> None:
    """Best-effort ``close()`` of a sync generator (its ``finally`` reap).

    ``close()`` cannot interrupt an executing generator (``ValueError``) and
    is a no-op on an exhausted one (``StopIteration``) — both are fine, the
    slot is released exactly when the generator leaves its yield point.
    """
    with contextlib.suppress(StopIteration, ValueError, RuntimeError):
        iterator.close()


async def _drive_sync_iterator(iterator):
    """Yield from ``iterator`` (a sync generator) off the event loop, and
    CLOSE it the moment the async consumer abandons it.

    Starlette's ``iterate_in_threadpool`` never closes the sync generator
    when the async consumer stops pulling (idle timeout / disconnect), so a
    timeout-aborted stream leaves the engine's ``stream_request`` generator
    suspended mid-generation — holding its KV/scheduler slot and burning
    forward passes until the async generator is finally GC'd. This adapter guarantees the sync generator's ``finally`` reap runs
    as soon as the consumer walks away.

    Cancelling the awaiting task does NOT stop the worker thread: the
    in-flight ``next()`` is a bounded engine step. A done-callback on that
    future closes the generator as soon as the step returns (in the worker
    thread itself), so the reap is prompt and does not depend on the event
    loop staying alive. The 504/error response is never blocked waiting for
    the stalled forward.

    Yields each chunk. Raises ``StopAsyncIteration`` at exhaustion and
    propagates the worker exception (or ``CancelledError`` after the close
    has been scheduled).
    """
    from concurrent.futures import Future

    pending: Future | None = None

    def _next() -> tuple[bool, Any]:
        # Convert StopIteration into a sentinel result: raw StopIteration
        # cannot propagate through a Future ("interacts badly with
        # generators").
        try:
            return False, next(iterator)
        except StopIteration:
            return True, None

    def _abandon() -> None:
        # Arranges the close to run exactly when the in-flight next() in the
        # worker thread returns. A raw concurrent.futures done-callback fires
        # from the worker thread itself, so the reap does NOT depend on the
        # event loop staying alive (the route teardown / asyncio.run may have
        # already closed it).
        if pending is None or pending.done():
            _close_sync_iterator(iterator)
        else:
            pending.add_done_callback(lambda _f: _close_sync_iterator(iterator))

    try:
        while True:
            pending = _sync_stream_executor.submit(_next)
            wrapped = asyncio.wrap_future(pending)
            try:
                exhausted, chunk = await asyncio.shield(wrapped)
            except asyncio.CancelledError, GeneratorExit:
                # Consumer gave up (idle timeout / disconnect / route teardown).
                # Reap the generator once the abandoned forward returns; the
                # error response is not held up by it.
                _abandon()
                raise
            if exhausted:
                return
            yield chunk
    finally:
        # Belt-and-suspenders: if the consumer drops this async generator
        # without a cancellation (plain GC of the bridge), close the sync
        # iterator here too.
        _close_sync_iterator(iterator)


def _validate_prompt_encodable(prompt: str) -> None:
    """Raise a 400 ``APIError`` when the tokenizer cannot encode ``prompt``.

    A character-level tokenizer raises ``KeyError`` for any character outside
    its corpus (a client-caused condition). On the streaming path this must be
    validated BEFORE the SSE starts — an error raised inside the generator
    would otherwise surface as a 200 stream containing ``Error: KeyError``.
    Non-streaming handlers catch the same ``KeyError`` in their
    ``except`` clauses.
    """
    service = _require_generation_service()
    try:
        service.tokenizer.encode(prompt)
    except KeyError as exc:
        raise APIError(
            ErrorCode.INVALID_REQUEST,
            f"Invalid request: {exc}",
            details={"field": str(exc)},
        ) from exc


def _validate_generation_bounds(prompt: str, max_new_tokens: int, *, budget_field: str = "max_new_tokens") -> None:
    """Raise a 400 ``APIError`` when prompt + ``max_new_tokens`` cannot fit.

    Mirrors the ``ServingGenerationService._generation_config`` guard
    (``max_new_tokens >= model.max_seq_len`` leaves the prompt no room). On
    the streaming path it must be validated BEFORE the SSE starts, exactly
    like encodability — otherwise a request that the service rejects
    surfaces as a 200 stream containing ``Error: ValueError``
    instead of the 400 its non-streaming twin returns.

    Also checks ``len(prompt) + max_new_tokens`` against the EFFECTIVE KV
    window: a batched engine's ``max_seq_len`` (e.g.
    ``LLM_SERVING_MAX_SEQ_LEN``) can be SMALLER than ``model.max_seq_len``.
    A prompt that already eats most of that window passes the
    ``max_new_tokens``-only check, then ``ContinuousBatchingEngine.add_request``
    raises ``ValueError`` INSIDE the already-started SSE — an in-band
    ``Error:`` chunk, exactly the class this validation exists to
    prevent.
    """
    service = _require_generation_service()
    model_max_seq = getattr(service.model, "max_seq_len", None)
    if isinstance(model_max_seq, int) and max_new_tokens >= model_max_seq:
        raise APIError(
            ErrorCode.INVALID_REQUEST,
            f"{budget_field} ({max_new_tokens}) must be less than the model's "
            f"max_seq_len ({model_max_seq}); the prompt would have no room "
            "to fit in the context window.",
        )

    # The engine lives on the BACKEND (``BatchedGenerationBackend.engine`` /
    # ``SpeculativeDecodingBackend.engine``), not on the service itself — the
    # original ``service.engine`` read was always None, so this window check
    # never fired. An engine REFUSES over-window
    # requests (``add_request`` raises ValueError INSIDE the started SSE), so
    # those must still be pre-rejected as 400. An engine-less backend (eager)
    # used to SILENTLY tail-truncate over-window prompts — degrading to a
    # ~1-token prompt (and hence garbage output) when ``max_new_tokens``
    # approaches ``max_seq_len``, and diverging from the batched engine's
    # clean 400 for the identical payload. The check
    # now fires for EVERY backend: the budget is the effective model window
    # (``model.max_seq_len``), tightened by the engine's KV window when one
    # exists. Both stream and non-stream reject the same payload the same way.
    backend = getattr(service, "backend", None)
    engine_max = getattr(getattr(backend, "engine", None), "max_seq_len", None)
    budget_vals = [bound for bound in (model_max_seq, engine_max) if isinstance(bound, int)]
    if not budget_vals:
        # No model window surfaced (model without ``max_seq_len``) — nothing
        # to budget against; the ``max_new_tokens``-only guard above already
        # ran.
        return
    budget = min(budget_vals)
    try:
        prompt_len = len(service.tokenizer.encode(prompt))
    except KeyError, ValueError, TypeError:
        # Unencodable prompts fail the dedicated check in
        # ``_validate_prompt_encodable``; skip the budget check rather than
        # duplicate-crash here.
        return
    if prompt_len + max_new_tokens > budget:
        raise APIError(
            ErrorCode.INVALID_REQUEST,
            f"prompt ({prompt_len} tokens) + {budget_field} ({max_new_tokens}) "
            f"would exceed the context window ({budget}); shorten the prompt "
            f"or lower {budget_field}.",
        )


def _validate_queue_has_capacity() -> None:
    """Reject before the SSE/threadpool when the batched engine's waiting
    queue is full — an honest retryable 503 (``ErrorCode.QUEUE_FULL``) instead
    of surfacing the queue-full condition as a misleading ``RuntimeError`` →
    "Model unavailable" (non-stream) or an in-band ``Error: stream failed``
    chunk (stream). Best-effort: the queue can still fill between
    this check and the actual enqueue; the ``QueueFullError`` handlers below
    cover that race.
    """
    service = _require_generation_service()
    scheduler = getattr(getattr(getattr(service, "backend", None), "engine", None), "scheduler", None)
    if not isinstance(scheduler, Scheduler):
        return  # engine-less (eager) backend has no finite queue
    if scheduler.is_full():
        raise APIError(
            ErrorCode.QUEUE_FULL,
            f"server waiting queue is full ({scheduler.max_waiting}); retry later",
            status_code=503,
            retry_after=DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS,
            should_retry=True,
        )


def _validate_stream_request(prompt: str, max_new_tokens: int, *, budget_field: str = "max_new_tokens") -> None:
    """Run all client-caused pre-stream validations (encodability + bounds).

    Shared by ``/generate`` and ``/v1/chat/completions`` streaming routes so
    an invalid request is a real 400 before any SSE bytes are sent, never an ``Error: ...`` chunk inside a 200 stream.
    """
    _validate_prompt_encodable(prompt)
    _validate_generation_bounds(prompt, max_new_tokens, budget_field=budget_field)
    _validate_queue_has_capacity()


def _sync_generate(prompt: str, **kwargs) -> str:
    service = _require_generation_service()
    return service.generate(prompt=prompt, **kwargs)


def _sync_stream_generate(prompt: str, **kwargs):
    service = _require_generation_service()
    yield from service.stream(prompt=prompt, **kwargs)


def _sync_batch_generate(prompts: list[str], **kwargs) -> list[str]:
    service = _require_generation_service()
    return service.batch_generate(prompts=prompts, **kwargs)


@router.post("/generate", response_model=GenerationResponse)
async def generate_text(
    request: GenerationRequest,
    config_: Annotated[ServingConfig, Depends(lambda: config)],
    _api_key: Annotated[str, Depends(get_api_key)],
) -> GenerationResponse | StreamingResponse:
    """Generate text from a single prompt. Supports streaming and non-streaming."""
    if request.stream:
        # Validate before the SSE starts so an un-encodable prompt or a
        # context-overflowing ``max_new_tokens`` is a real 4xx, not an
        # "Error: ..." chunk inside a 200 stream.
        _validate_stream_request(request.prompt, request.max_new_tokens)
        return StreamingResponse(_sse_frames(_stream_generator(request)), media_type="text/event-stream")

    # Non-streaming twin of the same pre-checks: an over-window prompt must be
    # a clean 400 on every backend (eager previously tail-truncated silently
    # ), matching the streaming route and the batched
    # engine rather than producing garbage output; a full waiting queue must
    # be an honest retryable 503.
    _validate_generation_bounds(request.prompt, request.max_new_tokens)
    _validate_queue_has_capacity()

    timer = metrics.request_timer(endpoint="generate")
    with timer as t:
        try:
            async with asyncio.timeout(config_.request_timeout):
                async with inference_semaphore or _null_cm():
                    with metrics.track_inflight():
                        # Thread the client's request_id to the engine so
                        # batched/continuous-batching duplicate-request-id
                        # protection works from the HTTP path
                        # — it was previously dropped at every layer (
                        # FINDING 3).
                        gen_kwargs = {
                            "request_id": request.request_id,
                            "max_new_tokens": request.max_new_tokens,
                            "temperature": request.temperature,
                            "top_k": request.top_k,
                            "top_p": request.top_p,
                            "repetition_penalty": request.repetition_penalty,
                            "frequency_penalty": request.frequency_penalty,
                            "presence_penalty": request.presence_penalty,
                            "logit_bias": request.logit_bias,
                            "stop": request.stop,
                        }
                        service = _require_generation_service()
                        engine = getattr(getattr(service, "backend", None), "engine", None)
                        if not isinstance(engine, ContinuousBatchingEngine):
                            # Eager backend (or a test-service mock without a
                            # real engine): no engine slot to leak, keep the
                            # synchronous generate.
                            generated_text = await run_in_threadpool(
                                _sync_generate, prompt=request.prompt, **gen_kwargs
                            )
                        else:
                            # Engine-backed: drive the REAPABLE stream generator.
                            # ``run_in_threadpool(_sync_generate)`` could not be
                            # interrupted on timeout, so a 504 left the abandoned
                            # ``generate_request`` running in the threadpool —
                            # holding its KV slot and burning forward passes long
                            # after the client left. ``_drive_sync_iterator``
                            # closes the underlying ``stream_request`` generator the
                            # moment the consumer is cancelled, and its ``finally``
                            # reaps the slot promptly.
                            # ``engine.stream_request`` yields only the completion;
                            # restore ``generate_request``'s shape so the shared
                            # prompt-echo strip below stays correct. NOTE: this
                            # must stay an async comprehension — a plain
                            # ``list(_drive_sync_iterator(...))`` would let a
                            # timeout cancel the OUTER await without triggering
                            # the iterator's abandon-close reap.
                            chunks: list[str] = [
                                chunk
                                async for chunk in _drive_sync_iterator(
                                    _sync_stream_generate(prompt=request.prompt, **gen_kwargs)
                                )
                            ]
                            generated_text = request.prompt + "".join(chunks)
        except TimeoutError as exc:
            t.set_status(504)
            raise APIError(ErrorCode.TIMEOUT, "Request timeout") from exc
        except QueueFullError as exc:
            # MUST precede the generic ``RuntimeError`` catch (QueueFullError
            # subclasses it): backpressure is a retryable condition, not a
            # model failure — the generic block would map it to
            # a misleading "Model unavailable during generation".
            t.set_status(503)
            raise APIError(
                ErrorCode.QUEUE_FULL,
                "server waiting queue is full; retry later",
                retry_after=DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS,
                should_retry=True,
            ) from exc
        except NoFreeSlotsError as exc:
            # KV-slot exhaustion is backpressure, not a model failure: the same
            # request will very likely succeed once the running batch drains.
            # MUST precede the generic ``RuntimeError`` catch (it subclasses it),
            # exactly like ``QueueFullError`` above.
            t.set_status(503)
            raise APIError(
                ErrorCode.QUEUE_FULL,
                "server is at KV-cache capacity; retry later",
                retry_after=DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS,
                should_retry=True,
            ) from exc
        except RuntimeError as exc:
            # Do NOT echo the backend exception text back to the client: it can contain filesystem paths / framework internals
            # that aid fingerprinting. Log it server-side, send a fixed message.
            t.set_status(503)
            logger.error("backend generation failed: %s", exc)
            raise APIError(ErrorCode.MODEL_UNAVAILABLE, "Model unavailable during generation") from exc
        except (ValueError, KeyError) as exc:
            t.set_status(400)
            raise APIError(ErrorCode.INVALID_REQUEST, f"Invalid request: {exc}", details={"field": str(exc)}) from exc
        except APIError as exc:
            t.set_status(exc.status_code)
            raise
        except Exception as exc:
            logger.exception("Unexpected error in generate_text")
            t.set_status(500)
            raise APIError(ErrorCode.INTERNAL, "Internal server error") from exc
        else:
            t.set_status(200)
    # The eager backend's ``generate()`` returns ``prompt + completion`` (its
    # ``stream()`` yields chunks only). Reported as-is, the prompt would be
    # echoed into ``generated_text`` and counted as generated tokens,
    # diverging from both this route's streaming mode and ``/v1/chat``.
    completion = _strip_prompt_echo(request.prompt, generated_text)

    metrics.observe_tokens(endpoint="generate", token_count=_token_count(completion))
    return GenerationResponse(generated_text=completion, token_count=_token_count(completion))


async def _sse_frames(payloads: AsyncGenerator[str]) -> AsyncGenerator[str]:
    """Wrap raw streamed payloads in the SSE wire format.

    ``_stream_generator`` yields bare text (token chunks, or a one-line
    ``Error: ...`` message) because its own tests exercise that payload
    contract directly. Over the wire, though, a ``text/event-stream`` body
    must be built from ``data:`` lines separated by blank lines — a spec-
    compliant client (browser ``EventSource``, ``httpx-sse``, the OpenAI
    SDK's stream helper) dispatches NO events from a bare body, so this route
    looked "streaming" to curl while every real SSE client received nothing.
    The chat route already framed its chunks; this one now does too, and adds
    the terminating ``[DONE]`` sentinel both routes use to mark a deliberate
    end-of-stream.
    """
    async for payload in payloads:
        # SSE frames are line-oriented: a bare newline inside ``payload`` ends
        # the field and makes the rest of the text a separate (usually ignored)
        # line, so a streamed token containing ``\n`` lost everything after it.
        # Emit one ``data:`` line per logical line; per the SSE spec a receiver
        # joins them back with ``\n``.
        normalized = payload.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.split("\n")
        yield "".join(f"data: {line}\n" for line in lines) + "\n"
    yield "data: [DONE]\n\n"


async def _stream_generator(request: GenerationRequest) -> AsyncGenerator[str]:
    """Stream tokens from the sync engine as an SSE-friendly async iterable.

    An IDLE timeout (``config.request_timeout`` with no chunk produced) is
    applied per chunk: a stream that keeps producing tokens is never cut
    off, but a stalled/misbehaving generator must not hold the inference
    semaphore slot forever — with ``max_concurrent_requests`` stuck streams
    the whole API would stop admitting new requests (sweep finding).
    """
    timer = metrics.request_timer(endpoint="generate")
    token_count = 0
    timed_out = False
    with timer as t:
        try:
            # Acquire the inference semaphore for the *lifetime of the
            # stream*, exactly like the chat streaming route does. The
            # original concurrency-control fix scoped the
            # semaphore to the non-streaming handlers and chat streaming
            # but missed this route — /generate?stream=true could hold
            # unlimited concurrent generations past
            # max_concurrent_requests while peer routes were bounded
            # .
            async with inference_semaphore or _null_cm():
                with metrics.track_inflight():
                    iterator = _sync_stream_generate(
                        prompt=request.prompt,
                        request_id=request.request_id,  #: thread to the engine
                        max_new_tokens=request.max_new_tokens,
                        temperature=request.temperature,
                        top_k=request.top_k,
                        top_p=request.top_p,
                        repetition_penalty=request.repetition_penalty,
                        frequency_penalty=request.frequency_penalty,
                        presence_penalty=request.presence_penalty,
                        logit_bias=request.logit_bias,
                        stop=request.stop,
                    )
                    timeout_s = config.request_timeout if config is not None else 60.0
                    async_chunks = _drive_sync_iterator(iterator)
                    while True:
                        try:
                            async with asyncio.timeout(timeout_s):
                                chunk = await async_chunks.__anext__()
                        except StopAsyncIteration:
                            break
                        except TimeoutError:
                            # No token for the whole window — abort the stream
                            # and release the semaphore slot.
                            # ``_drive_sync_iterator`` closes the abandoned
                            # sync generator in the background so
                            # ``stream_request``'s finally-reap (scheduler
                            # remove + slot release) runs promptly instead of
                            # at asyncgen GC.
                            timed_out = True
                            t.set_status(504)
                            yield "Error: stream timed out (no tokens for the request_timeout window)"
                            break
                        # Count the DECODED TOKENS in this chunk, not the chunk
                        # itself: with ``stop`` sequences the backend drains
                        # several tokens through its stop buffer as ONE
                        # multi-token chunk, so ``+= 1`` undercounted and
                        # ``finish_reason`` (length-vs-stop) resolved wrong.
                        # Re-encoding matches the non-streaming route's
                        # ``_token_count(completion)`` (direction).
                        token_count += _token_count(chunk)
                        yield chunk
            if not timed_out:
                t.set_status(200)
            # Count every token actually streamed, even on timeout/failure —
            # a stalled or failed stream otherwise silently undercounts token
            # volume (FINDING 7).
            metrics.observe_tokens(endpoint="generate", token_count=token_count)
        except Exception:
            logger.exception("Error in stream generation")
            t.set_status(500)
            # Do NOT echo the exception class name back to the client: it lets a client fingerprint the framework/backend.
            # Log server-side, send a fixed message. Count the tokens streamed
            # before the failure.
            metrics.observe_tokens(endpoint="generate", token_count=token_count)
            yield "Error: stream failed"


@router.post("/batch_generate", response_model=BatchGenerationResponse)
async def batch_generate_text(
    request: BatchGenerationRequest,
    config_: Annotated[ServingConfig, Depends(lambda: config)],
    _api_key: Annotated[str, Depends(get_api_key)],
) -> BatchGenerationResponse:
    """Generate text for a batch of prompts in one call."""
    # Mirror the per-prompt pre-checks of /generate and /v1/completions: without
    # them an over-window batch row reached the eager backend, which silently
    # tail-truncated the prompt and returned 200 instead of the clean 400 the
    # single-prompt route gives for the identical payload.
    for prompt in request.prompts:
        _validate_prompt_encodable(prompt)
        _validate_generation_bounds(prompt, request.max_new_tokens)
    _validate_queue_has_capacity()
    timer = metrics.request_timer(endpoint="batch_generate")
    with timer as t:
        try:
            async with asyncio.timeout(config_.request_timeout):
                async with inference_semaphore or _null_cm():
                    with metrics.track_inflight():
                        results = await run_in_threadpool(
                            _sync_batch_generate,
                            prompts=request.prompts,
                            max_new_tokens=request.max_new_tokens,
                            temperature=request.temperature,
                            top_k=request.top_k,
                            top_p=request.top_p,
                            repetition_penalty=request.repetition_penalty,
                            frequency_penalty=request.frequency_penalty,
                            presence_penalty=request.presence_penalty,
                            logit_bias=request.logit_bias,
                            stop=request.stop,
                        )
        except TimeoutError as exc:
            t.set_status(504)
            raise APIError(ErrorCode.TIMEOUT, "Request timeout") from exc
        except QueueFullError as exc:
            # MUST precede the generic ``RuntimeError`` catch (QueueFullError
            # subclasses it): backpressure is a retryable condition, not a
            # model failure — the generic block would map it to
            # a misleading "Model unavailable during generation".
            t.set_status(503)
            raise APIError(
                ErrorCode.QUEUE_FULL,
                "server waiting queue is full; retry later",
                retry_after=DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS,
                should_retry=True,
            ) from exc
        except NoFreeSlotsError as exc:
            # KV-slot exhaustion is backpressure, not a model failure: the same
            # request will very likely succeed once the running batch drains.
            # MUST precede the generic ``RuntimeError`` catch (it subclasses it),
            # exactly like ``QueueFullError`` above.
            t.set_status(503)
            raise APIError(
                ErrorCode.QUEUE_FULL,
                "server is at KV-cache capacity; retry later",
                retry_after=DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS,
                should_retry=True,
            ) from exc
        except RuntimeError as exc:
            # Do NOT echo the backend exception text back to the client: it can contain filesystem paths / framework internals
            # that aid fingerprinting. Log it server-side, send a fixed message.
            t.set_status(503)
            logger.error("backend generation failed: %s", exc)
            raise APIError(ErrorCode.MODEL_UNAVAILABLE, "Model unavailable during generation") from exc
        except (ValueError, KeyError) as exc:
            t.set_status(400)
            raise APIError(ErrorCode.INVALID_REQUEST, f"Invalid request: {exc}", details={"field": str(exc)}) from exc
        except APIError as exc:
            t.set_status(exc.status_code)
            raise
        except Exception as exc:
            logger.exception("Unexpected error in batch_generate_text")
            t.set_status(500)
            raise APIError(ErrorCode.INTERNAL, "Internal server error") from exc
        else:
            t.set_status(200)
    # Backend ``batch_generate`` returns ``prompt + completion`` per row (it
    # delegates to ``generate()``); strip the echoed prompt so the response is
    # the completion only, consistent with ``/generate`` and streaming.
    # ``strict=False`` preserves the lenient results-driven behavior this
    # endpoint always had (production backends return one row per prompt, so
    # no truncation happens there).
    stripped = [_strip_prompt_echo(prompt, text) for prompt, text in zip(request.prompts, results, strict=False)]
    # Record per-prompt token count; the counter is cumulative across
    # the whole batch, the histogram is per-prompt.
    for text in stripped:
        metrics.observe_tokens(endpoint="batch_generate", token_count=_token_count(text))
    return BatchGenerationResponse(
        results=[
            # True tokenizer count, matching the metric above and the sibling
            # /generate route: len(text) is a char-count proxy
            # that over-counts for HF/BPE tokenizers, breaking client
            # token-usage accounting.
            GenerationResponse(generated_text=text, token_count=_token_count(text))
            for text in stripped
        ]
    )
