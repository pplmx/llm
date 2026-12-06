"""OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncGenerator
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from llm.serving.auth import get_api_key
from llm.serving.batch_engine import NoFreeSlotsError
from llm.serving.chat_template import messages_to_prompt
from llm.serving.config import ServingConfig
from llm.serving.errors import DEFAULT_QUEUE_FULL_RETRY_AFTER_SECONDS, APIError, ErrorCode
from llm.serving.ids import new_prefixed_id
from llm.serving.metrics import METRICS, ServingMetrics
from llm.serving.routers.generate import (
    _drive_sync_iterator,
    _require_generation_service,
    _strip_prompt_echo,
    _sync_generate,
    _sync_stream_generate,
    _token_count,
    _validate_generation_bounds,
    _validate_queue_has_capacity,
    _validate_stream_request,
)
from llm.serving.scheduler import QueueFullError
from llm.serving.schemas import (
    ChatCompletionChoice,
    ChatCompletionChoiceMessage,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    ChatMessage,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@contextlib.asynccontextmanager
async def _null_cm():
    """Async no-op context manager for when the semaphore is not configured."""
    yield


config: ServingConfig | None = None
# Bound during lifespan startup so the chat endpoint shares the same
# concurrency cap as /generate. The chat router's configure() takes the
# semaphore as a parameter (instead of importing the generate router's
# copy at import time) so the None→Semaphore transition is atomic from
# the chat router's point of view.
inference_semaphore: asyncio.Semaphore | None = None
# Defaults to the module-level singleton so tests that import the
# router without calling ``configure`` still record into the same
# registry that ``/metrics`` exposes.
metrics: ServingMetrics = METRICS


def configure(
    config_: ServingConfig,
    semaphore_: asyncio.Semaphore,
    metrics_: ServingMetrics | None = None,
) -> None:
    """Bind the module-level config reference, semaphore, and metrics.

    Called during lifespan startup.
    """
    global config, inference_semaphore, metrics
    config = config_
    inference_semaphore = semaphore_
    if metrics_ is not None:
        metrics = metrics_


def _response_format_spec(request: ChatCompletionRequest) -> tuple[str | None, dict | None, str | None]:
    """Read ``response_format`` and return (instruction, schema, name).

    Chat nests the schema under ``json_schema`` while the Responses API puts
    ``name``/``schema`` at the top level; both are lowered to the same
    (instruction, schema, name) triple so the two endpoints constrain identically.
    """
    from llm.serving.json_grammar import instruction_for_mode

    fmt = request.response_format
    if fmt is None or fmt.type == "text":
        return None, None, None
    if fmt.type == "json_object":
        return instruction_for_mode("json_object", name=None, schema=None), None, None
    spec = fmt.json_schema
    return (
        instruction_for_mode("json_schema", name=spec.name, schema=spec.schema_, description=spec.description),
        spec.schema_,
        spec.name,
    )


def _response_format_processor(request: ChatCompletionRequest):
    """A JSON-grammar logits processor for ``response_format``, or None."""
    from llm.serving.json_grammar import build_processor_for_mode

    fmt = request.response_format
    if fmt is None or fmt.type == "text":
        return None
    service = _require_generation_service()
    tokenizer = getattr(service, "tokenizer", None)
    to_text = getattr(tokenizer, "itos", None)
    if not isinstance(to_text, dict) or not to_text:
        return None
    return build_processor_for_mode(
        fmt.type,
        id_to_token=to_text,
        eos_id=getattr(tokenizer, "eos_token_id", None),
        vocab_size=getattr(tokenizer, "vocab_size", None),
    )


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    config_: Annotated[ServingConfig, Depends(lambda: config)],
    _api_key: Annotated[str, Depends(get_api_key)],
) -> ChatCompletionResponse | StreamingResponse:
    """OpenAI-compatible chat completions endpoint."""
    messages = list(request.messages)
    format_instruction, _format_schema, _format_name = _response_format_spec(request)
    if format_instruction:
        # Appended as a final system message so it is the LAST thing the model
        # reads before generating — the position instruction-following models
        # weight most.
        messages = [*messages, ChatMessage(role="system", content=format_instruction)]
    prompt = messages_to_prompt(
        messages,
        message_template=config_.chat_message_template,
        generation_prefix=config_.chat_generation_prefix,
    )
    _format_processor = _response_format_processor(request)
    # ``presence_penalty`` flows through its own kwarg to the service —
    # the OpenAI chat endpoint does not expose ``repetition_penalty``,
    # so the legacy ``1.0 + presence_penalty`` alias was removed in
    # Tier 3 #37 (presence and frequency now use flat-per-token math).
    repetition_penalty = 1.0

    if request.stream:
        # Validate before the SSE starts so an un-encodable message or a
        # context-overflowing ``max_tokens`` is a real 4xx, not an
        # "Error: ..." chunk inside a 200 stream — the sibling ``/generate``
        # stream pre-validates the same way.
        # Name the field the CLIENT sent. ``max_completion_tokens`` is folded
        # into ``max_tokens`` by the schema, so this is the only spelling a
        # user can still be looking at, and it is the one the docs show.
        _validate_stream_request(prompt, request.max_tokens, budget_field="max_tokens")
        return StreamingResponse(
            _chat_stream_generator(
                request,
                prompt,
                repetition_penalty,
                request.frequency_penalty,
                request.presence_penalty,
                request.logit_bias,
                logits_processor=_format_processor,
            ),
            media_type="text/event-stream",
        )

    # Non-streaming twin of the streaming pre-checks. Without the queue check a
    # full waiting queue surfaced as the generic "model unavailable" 503 (the
    # backend raises RuntimeError once enqueue fails) instead of the honest,
    # RETRYABLE ``queue_full`` — and without the bounds check an over-window
    # prompt reached the backend, which is exactly the divergence
    # ``/generate`` already fixed on its own non-streaming path.
    _validate_generation_bounds(prompt, request.max_tokens, budget_field="max_tokens")
    _validate_queue_has_capacity()

    timer = metrics.request_timer(endpoint="chat_completions")
    with timer as t:
        try:
            async with asyncio.timeout(config_.request_timeout):
                async with inference_semaphore or _null_cm():
                    with metrics.track_inflight():
                        generated_text = await run_in_threadpool(
                            _sync_generate,
                            prompt=prompt,
                            max_new_tokens=request.max_tokens,
                            temperature=request.temperature,
                            top_p=request.top_p,
                            repetition_penalty=repetition_penalty,
                            frequency_penalty=request.frequency_penalty,
                            presence_penalty=request.presence_penalty,
                            logit_bias=request.logit_bias,
                            stop=request.stop,
                            logits_processor=_format_processor,
                        )
        except TimeoutError as exc:
            t.set_status(504)
            raise APIError(ErrorCode.TIMEOUT, "Request timeout") from exc
        except QueueFullError as exc:
            # MUST precede the generic ``RuntimeError`` catch (QueueFullError
            # subclasses it): backpressure is a retryable condition, not a
            # model failure.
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
            # Do NOT echo the backend exception text back to the client: it can contain filesystem paths / framework internals.
            t.set_status(503)
            logger.error("backend generation failed: %s", exc)
            raise APIError(ErrorCode.MODEL_UNAVAILABLE, "Model unavailable during generation") from exc
        # Character-level tokenizers raise ``KeyError`` for characters outside
        # their corpus (the same exception the ``/generate`` sibling maps to a
        # client 400). Without it this client-caused error would
        # fall through to the generic handler and surface as a spurious 500.
        except (ValueError, KeyError) as exc:
            t.set_status(400)
            raise APIError(ErrorCode.INVALID_REQUEST, f"Invalid request: {exc}", details={"field": str(exc)}) from exc
        except APIError as exc:
            t.set_status(exc.status_code)
            raise
        except Exception as exc:
            logger.exception("Unexpected error in chat_completions")
            t.set_status(500)
            raise APIError(ErrorCode.INTERNAL, "Internal server error") from exc
        else:
            t.set_status(200)

    # Strip only the prompt prefix if the model echoed it back. The
    # completion itself is returned verbatim — `.strip()` removed a model's
    # own leading/trailing whitespace (e.g. a leading newline char-tokenizers
    # commonly emit), diverging from the streaming path which emits chunks
    # verbatim.
    completion = _strip_prompt_echo(prompt, generated_text)

    # Structured output asked for JSON: report when the reply did not comply.
    # The grammar masks most malformed replies, but the mask is a per-step hook
    # that needs an id->text map (a character-level tokenizer), so a deployment
    # with an HF vocabulary gets prompting only — and either way a reply that is
    # valid JSON but violates the SCHEMA gets through. ``/v1/responses`` has
    # logged this since structured output landed; this route parsed the schema
    # into ``_format_schema`` and then discarded it, so a caller asking for a
    # schema was told nothing at all. Measured on the same non-conforming reply:
    # a WARNING on ``/v1/responses``, zero log records on this route.
    if _format_schema is not None:
        from llm.serving.json_grammar import check_completion_against_schema

        problems = check_completion_against_schema(completion, _format_schema)
        if problems:
            logger.warning(
                "structured output for schema %r did not validate: %s", _format_name, "; ".join(problems[:5])
            )

    # Per the OpenAI spec, a completion truncated by the ``max_tokens`` budget
    # is ``finish_reason="length"``, not ``"stop"``. Token counts come from
    # re-encoding the text with the serving tokenizer (exact for char
    # tokenizers, and correct for HF/BPE tokenizers where one token spans
    # several chars) — matching the ``token_count`` the streaming path
    # accumulates per decoded token (FINDING 4).
    completion_tokens = _token_count(completion)
    metrics.observe_tokens(endpoint="chat_completions", token_count=completion_tokens)
    finish_reason = "length" if completion_tokens >= request.max_tokens else "stop"

    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionChoiceMessage(content=completion),
                finish_reason=finish_reason,
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=_token_count(prompt),
            completion_tokens=completion_tokens,
            total_tokens=_token_count(prompt) + completion_tokens,
        ),
    )


async def _chat_stream_generator(
    request: ChatCompletionRequest,
    prompt: str,
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    logit_bias: dict[int | str, float] | None,
    logits_processor: Any = None,
) -> AsyncGenerator[str]:
    """Generate SSE stream for chat completions."""
    completion_id = new_prefixed_id("chatcmpl-")
    created = int(time.time())

    timer = metrics.request_timer(endpoint="chat_completions")
    token_count = 0
    with timer as t:
        try:
            # First chunk with role.
            first_chunk = ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(delta=ChatCompletionChunkDelta(role="assistant"))],
            )
            yield f"data: {first_chunk.model_dump_json()}\n\n"

            timeout_s = config.request_timeout if config is not None else 60.0
            async with inference_semaphore or _null_cm():
                with metrics.track_inflight():
                    iterator = _sync_stream_generate(
                        prompt=prompt,
                        max_new_tokens=request.max_tokens,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        presence_penalty=presence_penalty,
                        logit_bias=logit_bias,
                        stop=request.stop,
                        logits_processor=logits_processor,
                    )

                    # Every generation backend's ``stream()`` yields only
                    # the *generated* tokens — the prompt is never echoed.
                    # (Only ``generate()`` prepends ``prompt + ...`` for the
                    # non-streaming path, which chat_completions strips
                    # above.) Stripping here again would silently drop any
                    # real generated token that happens to be a prefix of
                    # the rendered prompt string, so every streamed chunk
                    # is emitted verbatim.
                    #
                    # Like the /generate stream, apply an
                    # IDLE timeout per chunk (``request_timeout`` with no
                    # token produced): a steady stream is never cut off, but
                    # a stalled generator must not hold the inference
                    # semaphore slot forever — with max_concurrent_requests
                    # stuck chat streams the whole API would stop admitting
                    # new requests.
                    async_chunks = _drive_sync_iterator(iterator)
                    while True:
                        try:
                            async with asyncio.timeout(timeout_s):
                                token = await async_chunks.__anext__()
                        except StopAsyncIteration:
                            break
                        except TimeoutError:
                            # No token for the whole window — abort the
                            # stream with an SSE error chunk and release the
                            # slot. Since SSE has already started the client
                            # gets the in-band error; the timer records 504
                            # so the failure is visible in metrics.
                            # ``_drive_sync_iterator`` closes the abandoned
                            # sync generator in the background, so the
                            # engine's finally-reap frees the KV/scheduler
                            # slot promptly instead of at asyncgen GC
                            # .
                            t.set_status(504)
                            timeout_chunk = ChatCompletionChunk(
                                id=completion_id,
                                created=created,
                                model=request.model,
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=ChatCompletionChunkDelta(
                                            content="Error: stream timed out (no tokens for the request_timeout window)"
                                        )
                                    )
                                ],
                            )
                            yield f"data: {timeout_chunk.model_dump_json()}\n\n"
                            yield "data: [DONE]\n\n"
                            # Count the tokens streamed before the stall — a
                            # timed-out stream must not undercount volume
                            # (FINDING 7).
                            metrics.observe_tokens(endpoint="chat_completions", token_count=token_count)
                            return
                        # Count the decoded tokens, not the SSE chunk — with
                        # ``stop`` sequences the backend yields several tokens
                        # through its stop buffer as one multi-token chunk.
                        token_count += _token_count(token)

                        chunk = ChatCompletionChunk(
                            id=completion_id,
                            created=created,
                            model=request.model,
                            choices=[ChatCompletionChunkChoice(delta=ChatCompletionChunkDelta(content=token))],
                        )
                        yield f"data: {chunk.model_dump_json()}\n\n"

            # Final chunk with finish_reason. Mirror the non-streaming
            # handler's ``"length"``-on-truncation heuristic: a completion
            # that hit the ``max_tokens`` budget is ``"length"`` per the
            # OpenAI spec, not ``"stop"``. ``token_count`` is the number of
            # streamed tokens, which is the true count; the non-streaming path
            # re-encodes the text through ``_token_count`` to reach the same
            # number (it used a bare ``len(completion)`` char proxy before that
            # was fixed — see that helper's docstring for the measurement).
            finish_reason = "length" if token_count >= request.max_tokens else "stop"
            final_chunk = ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(delta=ChatCompletionChunkDelta(), finish_reason=finish_reason)],
            )
            yield f"data: {final_chunk.model_dump_json()}\n\n"

            # ``stream_options.include_usage``: one extra chunk with an EMPTY
            # ``choices`` list carrying the totals, after the finish_reason chunk
            # and before ``[DONE]`` — that ordering is OpenAI's contract, and the
            # official SDK's stream accumulator looks for exactly this shape to
            # populate ``stream.usage``.
            if request.stream_options is not None and request.stream_options.include_usage:
                usage_chunk = ChatCompletionChunk(
                    id=completion_id,
                    created=created,
                    model=request.model,
                    choices=[],
                    usage=ChatCompletionUsage(
                        prompt_tokens=_token_count(prompt),
                        completion_tokens=token_count,
                        total_tokens=_token_count(prompt) + token_count,
                    ),
                )
                yield f"data: {usage_chunk.model_dump_json()}\n\n"

            yield "data: [DONE]\n\n"
            t.set_status(200)
            metrics.observe_tokens(endpoint="chat_completions", token_count=token_count)

        except Exception:
            logger.exception("Error in chat stream generation")
            t.set_status(500)
            # Do NOT echo the exception class name back to the client: it lets a client fingerprint the framework/backend.
            # Log server-side, send a fixed message. Count the tokens streamed
            # before the failure (FINDING 7).
            metrics.observe_tokens(endpoint="chat_completions", token_count=token_count)

            error_chunk = ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[ChatCompletionChunkChoice(delta=ChatCompletionChunkDelta(content="Error: stream failed"))],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
