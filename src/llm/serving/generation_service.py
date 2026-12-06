"""Serving-side generation service backed by GenerationBackend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from llm.generation.backends import GenerationBackend, GenerationConfig
from llm.generation.registry import get_generation_backend
from llm.models.decoder import DecoderModel
from llm.serving.batch_engine import ContinuousBatchingEngine
from llm.serving.config import ServingConfig
from llm.serving.loader import load_model_and_tokenizer
from llm.utils.common import resolve_device


@dataclass
class ServingGenerationService:
    """Shared generation entry point for REST and chat APIs."""

    # ``None`` after ``shutdown``. The field is optional because that is what the
    # object really holds once memory has been released — the previous
    # annotation said ``DecoderModel`` and silenced the assignment with a bare
    # with a bare ignore-comment, so a reader (and the type checker) believed
    # the model was always present.
    model: DecoderModel | None
    tokenizer: Any
    backend: GenerationBackend
    device: torch.device

    def shutdown(self) -> None:
        """Release references to model so GPU memory can be freed."""
        self.model = None

    def _require_model(self) -> DecoderModel:
        """The loaded model, or a clear error when ``shutdown`` already ran.

        ``shutdown`` sets the field to ``None`` so a stopped server cannot keep
        a GPU allocation alive. Every generating method needs the model, and
        before this accessor each of them passed ``self.model`` to a signature
        that requires ``DecoderModel`` — which only type-checked because the
        field was annotated non-optional and the assignment was silenced with
        ``# type: ignore``.
        """
        if self.model is None:
            raise RuntimeError("the generation service has been shut down; its model is no longer loaded")
        return self.model

    @classmethod
    def from_config(
        cls,
        config: ServingConfig,
        *,
        engine: ContinuousBatchingEngine | None = None,
    ) -> ServingGenerationService:
        device = resolve_device(config.device)
        model, tokenizer = load_model_and_tokenizer(config)
        if engine is None:
            model.to(device)
            model.eval()
            # The "batched" backend requires a ContinuousBatchingEngine, but
            # ``api.lifespan`` constructs the service before the engine —
            # so build one from the just-loaded model here instead of
            # letting ``get_generation_backend`` raise ValueError and abort
            # server startup.
            if config.generation_backend == "batched":
                engine = ContinuousBatchingEngine.from_serving_config(
                    config,
                    model=model,
                    tokenizer=tokenizer,
                )
        else:
            if engine.model is None:
                raise RuntimeError("engine model was unloaded")
            model = engine.model
            device = engine.device
        backend = get_generation_backend(config.generation_backend, engine=engine)
        return cls(model=model, tokenizer=tokenizer, backend=backend, device=device)

    def _generation_config(
        self,
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        logit_bias: dict[int | str, float] | None = None,
        stop: str | list[str] | None = None,
        logits_processor: Any = None,
    ) -> GenerationConfig:
        # Reject requests that cannot fit in the model's context window up
        # front, instead of letting the eager backend truncate the prompt to an
        # *empty* input tensor (a 0-length slice when max_new_tokens >=
        # max_seq_len) and 500 on the forward. max_new_tokens min
        # max_seq_len is the absolute floor; realistic sampling always needs
        # at least 1 token of prompt, but this is the backend-agnostic guard.
        model_max_seq = getattr(self.model, "max_seq_len", None)
        if model_max_seq is not None and max_new_tokens >= model_max_seq:
            raise ValueError(
                f"max_new_tokens ({max_new_tokens}) must be less than the model's "
                f"max_seq_len ({model_max_seq}); the prompt would have no room "
                "to fit in the context window."
            )
        return GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            logit_bias=logit_bias,
            use_cache=True,
            stop=stop,
            logits_processor=logits_processor,
        )

    def generate(
        self,
        prompt: str,
        *,
        request_id: str | None = None,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        logit_bias: dict[int | str, float] | None = None,
        stop: str | list[str] | None = None,
        logits_processor: Any = None,
    ) -> str:
        gen_config = self._generation_config(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            logit_bias=logit_bias,
            stop=stop,
            logits_processor=logits_processor,
        )
        return self.backend.generate(self._require_model(), self.tokenizer, prompt, gen_config, request_id=request_id)

    def stream(
        self,
        prompt: str,
        *,
        request_id: str | None = None,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        logit_bias: dict[int | str, float] | None = None,
        stop: str | list[str] | None = None,
        logits_processor: Any = None,
    ):
        gen_config = self._generation_config(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            logit_bias=logit_bias,
            stop=stop,
            logits_processor=logits_processor,
        )
        yield from self.backend.stream(self._require_model(), self.tokenizer, prompt, gen_config, request_id=request_id)

    def batch_generate(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        logit_bias: dict[int | str, float] | None = None,
        stop: str | list[str] | None = None,
    ) -> list[str]:
        gen_config = self._generation_config(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            logit_bias=logit_bias,
            stop=stop,
        )
        return self.backend.batch_generate(self._require_model(), self.tokenizer, prompts, gen_config)
