"""Generation backend abstractions."""

from __future__ import annotations

import abc
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, override

from llm.models.decoder import DecoderModel

if TYPE_CHECKING:
    from llm.serving.batch_engine import ContinuousBatchingEngine


@dataclass(frozen=True)
class GenerationConfig:
    """Shared generation hyperparameters across inference backends."""

    max_new_tokens: int = 128
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    # Token ids as keys: int for programmatic callers, str when the value came
    # off the OpenAI-compatible wire. Both backends accept both, which they did
    # not before — see ``serving/schemas`` for the mismatch that made an
    # int-keyed bias work on eager and raise on batched.
    logit_bias: dict[int | str, float] | None = None
    use_cache: bool = True
    # OpenAI-compat ``stop``: generation halts the moment the streamed
    # output contains any of these as a suffix; the stop string itself
    # is NOT included in the final response. Accepts a single string or
    # a list of up to 4 strings (OpenAI's documented cap). None means
    # no stop — generation runs to ``max_new_tokens`` (default).
    stop: str | list[str] | None = None
    # Constrained-decoding hook: ``(logits, text_so_far) -> logits``. Used by the
    # serving layer for structured output (``text.format``), where a JSON grammar
    # masks out token ids that would make the reply unparseable. ``None`` means
    # unconstrained, which is every other caller's behaviour.
    #
    # Not part of ``GenerationConfig``'s serialised shape: it is a callable, so it
    # is only ever set programmatically by the route that built the grammar.
    logits_processor: Any = None


class GenerationBackend(abc.ABC):
    """Backend protocol for text generation."""

    @abc.abstractmethod
    def stream(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompt: str,
        config: GenerationConfig,
        *,
        request_id: str | None = None,
    ) -> Generator[str]:
        pass

    def generate(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompt: str,
        config: GenerationConfig,
        *,
        request_id: str | None = None,
    ) -> str:
        chunks = list(self.stream(model, tokenizer, prompt, config, request_id=request_id))
        return prompt + "".join(chunks)

    def batch_generate(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompts: list[str],
        config: GenerationConfig,
    ) -> list[str]:
        return [self.generate(model, tokenizer, prompt, config) for prompt in prompts]


class EagerGenerationBackend(GenerationBackend):
    """Default in-process generation using the library stream_generate path."""

    @override
    def stream(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompt: str,
        config: GenerationConfig,
        *,
        request_id: str | None = None,  # accepted for the ABC; eager has no request identity
    ) -> Generator[str]:
        from llm.generation.eager import stream_generate

        yield from stream_generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            logit_bias=config.logit_bias,
            use_cache=config.use_cache,
            stop=config.stop,
            logits_processor=config.logits_processor,
        )

    @override
    def batch_generate(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompts: list[str],
        config: GenerationConfig,
    ) -> list[str]:
        from llm.generation.eager import batch_generate

        return batch_generate(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            logit_bias=config.logit_bias,
            use_cache=config.use_cache,
            stop=config.stop,
        )


class BatchedGenerationBackend(GenerationBackend):
    """Generation via ContinuousBatchingEngine (iteration-level scheduling)."""

    def __init__(self, engine: ContinuousBatchingEngine):
        self.engine = engine

    @staticmethod
    def _require_cache_enabled(config: GenerationConfig) -> None:
        if config.use_cache is False:
            raise ValueError(
                "BatchedGenerationBackend requires the KV cache: ContinuousBatchingEngine "
                "always runs with use_cache=True and cannot serve use_cache=False. "
                "Use the eager or speculative backend, or keep use_cache=True."
            )

    @override
    def stream(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompt: str,
        config: GenerationConfig,
        *,
        request_id: str | None = None,
    ) -> Generator[str]:
        from llm.serving.schemas import GenerationRequest

        self._require_cache_enabled(config)
        request = GenerationRequest(
            request_id=request_id,
            prompt=prompt,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            logit_bias=config.logit_bias,
            # Constrained decoding: the eager backend forwards this and the
            # batched one did not, so ``response_format`` silently produced
            # unconstrained text on this backend (the shipped production
            # config). A request carrying a processor must never be sampled
            # unmasked.
            logits_processor=config.logits_processor,
            stop=config.stop,
        )
        yield from self.engine.stream_request(request)

    @override
    def batch_generate(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompts: list[str],
        config: GenerationConfig,
    ) -> list[str]:
        from llm.serving.schemas import GenerationRequest

        self._require_cache_enabled(config)
        requests = [
            GenerationRequest(
                prompt=prompt,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p,
                repetition_penalty=config.repetition_penalty,
                frequency_penalty=config.frequency_penalty,
                presence_penalty=config.presence_penalty,
                logit_bias=config.logit_bias,
                logits_processor=config.logits_processor,
                stop=config.stop,
            )
            for prompt in prompts
        ]
        return self.engine.batch_generate_requests(requests)


class SpeculativeDecodingBackend(GenerationBackend):
    """Speculative decoding: small draft model proposes, large target verifies.

    Implements Leviathan et al. 2023 - the draft model speculates
    ``gamma`` tokens ahead; the target scores them in a single
    forward pass and accepts each with probability
    ``min(1, q_target / q_draft)``. On rejection, sample a
    correction token from ``(q_target - q_draft)+``. The output
    distribution exactly matches the target distribution under the
    same sampling parameters.

    The ``model`` argument to :meth:`stream` / :meth:`batch_generate`
    is **ignored** - the target and draft models are bound at
    construction time. ``tokenizer`` must be the shared tokenizer
    used by both models (same vocab, pad id, eos id).

    Args:
        target_model: The "expensive" model whose distribution is
            the canonical output distribution.
        draft_model: The "cheap" model used for speculation. Must
            share vocabulary with ``target_model``.
        gamma: Number of speculative tokens per round (default 5).
            Typical values: 4-8.
    """

    def __init__(
        self,
        target_model: DecoderModel,
        draft_model: DecoderModel,
        *,
        gamma: int = 5,
    ) -> None:
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        self.target_model = target_model
        self.draft_model = draft_model
        self.gamma = gamma

    @override
    def stream(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompt: str,
        config: GenerationConfig,
        *,
        request_id: str | None = None,  # accepted for the ABC; speculative has no request identity
    ) -> Generator[str]:
        from llm.generation.speculative import speculative_generate

        yield from speculative_generate(
            target=self.target_model,
            draft=self.draft_model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=config.max_new_tokens,
            gamma=self.gamma,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            logit_bias=config.logit_bias,
            stop=config.stop,
        )

    @override
    def batch_generate(
        self,
        model: DecoderModel,
        tokenizer: Any,
        prompts: list[str],
        config: GenerationConfig,
    ) -> list[str]:
        return [self.generate(model, tokenizer, prompt, config) for prompt in prompts]
