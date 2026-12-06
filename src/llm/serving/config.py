import logging
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServingConfig(BaseSettings):
    """
    Serving Configuration using environment variables.
    """

    # Model configuration
    model_path: str | None = None  # Path to training checkpoint (.pt)
    tokenizer_path: str | None = None  # Path to tokenizer pickle or HF repo
    tokenizer_type: str = Field("simple", pattern="^(simple|hf)$")
    device: str = "auto"

    # Security & Observability
    api_key: str | None = None  # If set, requires this key for access
    log_level: str = "INFO"
    host: str = "127.0.0.1"  # Set LLM_SERVING_HOST=0.0.0.0 for container bind-all
    port: int = Field(
        8000,
        ge=1,
        le=65535,
        description="TCP port to bind the HTTP server ",
    )  # Set LLM_SERVING_PORT=9000 to override the llm serve default

    # Generation
    generation_backend: str = "eager"  # eager | batched | <third-party plugin>

    # Performance. Kept > 0 deliberately: 0 concurrency builds
    # ``asyncio.Semaphore(0)`` (every request blocks then 504s), a
    # non-positive timeout makes every request time out instantly, and
    # ``max_blocks``/``block_size``/``max_prefixes`` feed directly into
    # block arithmetic that divides by ``block_size``.
    # torch.compile the served model for acceleration. Wired in
    # ``load_model_and_tokenizer``: effective on CPU and CUDA alike for plain
    # DecoderModel checkpoints, and skipped with a warning for quantized blobs
    # whose packed kernels are not compiled.
    compile_model: bool = False
    compile_mode: Literal["default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"] = Field(
        "default",
        description=(
            "torch.compile mode when compile_model is on. The five names torch itself "
            "accepts (verified against this environment). Measured on this repo's CPU: "
            "about 1.6x over eager on a 2-layer decoder."
        ),
    )
    max_concurrent_requests: int = Field(4, ge=1, description="Max concurrent inference requests")
    max_request_bytes: int = Field(
        16 * 1024 * 1024,
        ge=1,
        description=(
            "Maximum accepted request-body size in bytes; larger bodies get 413 before the model does any work."
        ),
    )
    request_timeout: float = Field(60.0, gt=0.0, description="Request timeout in seconds")

    # Chat template (OpenAI /v1/chat/completions).
    # Each message is rendered using ``chat_message_template.format(role=...,
    # content=...)``. The rendered messages are joined with newlines and the
    # ``chat_generation_prefix`` is appended at the end so the model knows
    # where to start producing assistant tokens. Override either field to
    # match your fine-tuned model's expected format (e.g., ChatML,
    # Llama-2-chat, Vicuna). None means: use the built-in defaults.
    chat_message_template: str | None = Field(
        default=None,
        description=(
            "Python format string applied to each chat message. "
            "Available placeholders: {role}, {content}. "
            "If None, falls back to '{role}: {content}'."
        ),
    )
    chat_generation_prefix: str | None = Field(
        default=None,
        description=(
            "String appended after all messages, signaling the model to "
            "start generating the assistant response. "
            "If None, falls back to 'Assistant: '."
        ),
    )

    # Paged Attention (block allocator sidecar; model forward still uses KVCache)
    use_paged_attention: bool = False
    max_blocks: int = Field(256, ge=1)
    block_size: int = Field(16, ge=1)

    # Prefix Cache
    enable_prefix_cache: bool = False
    max_prefixes: int = Field(10, ge=1)

    # Model Params (for dummy init if no ckpt)
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    max_seq_len: int = 128

    # Advanced Arch Params
    num_kv_heads: int | None = None
    num_experts: int = 0
    top_k: int = 0
    attn_impl: str = "mha"
    mlp_impl: str = "mlp"

    # PEFT adapter loading (T2 PEFT #49).
    # Bridges the training-side PEFT save/load surface into the serving
    # loader: trained adapters (LoRA / IA³ / BitFit / Adapter / Pfeiffer
    # / AdaLoRA / QLoRA / Prefix Tuning) are applied to the base model
    # at startup and (optionally) folded into the base weights.
    #
    # Typical workflow:
    #   1. Train with ``TrainingConfig.peft_method="lora"`` +
    #      ``peft_save_path=...`` — the trainer's
    #      ``PEFTAdapterCheckpointCallback`` writes the sidecar on
    #      ``on_train_end``.
    #   2. Serve with ``LLM_SERVING_PEFT_METHOD=lora`` +
    #      ``LLM_SERVING_PEFT_ADAPTER_PATH=...`` — the loader applies
    #      the method and copies the saved adapter values into the
    #      model before the first request.
    peft_method: str | None = Field(
        default=None,
        description=(
            "Registered PEFT method name (e.g. 'lora', 'ia3', 'bitfit'). "
            "When set, the loader applies the method to the base model "
            "after loading the checkpoint. Must be a key in PEFT_REGISTRY."
        ),
    )

    # --- positional encoding for CONFIG-LESS checkpoints ------------------
    #
    # A legacy v0.0.5 single-file checkpoint carries no ``model_config``
    # sidecar, so the architecture has to be recovered from the state-dict key
    # pattern (``infer_legacy_architecture``). Most flags are decidable that
    # way; the positional scheme is NOT, because RoPE and ALiBi add no keys —
    # they change how attention computes positions, not what is stored. The
    # loader used to fall back to the defaults and rely on a "residual-miss"
    # check that cannot fire when nothing is missing: measured, a RoPE
    # checkpoint served with ``use_rope`` defaulted off produced logits 10.8%
    # away from the trained model, with no error and no warning.
    #
    # These fields let the operator state the scheme instead. When a
    # config-less checkpoint is loaded and the operator has stated nothing,
    # the loader refuses rather than guessing.
    use_rope: bool | None = Field(
        default=None,
        description=(
            "Position scheme for a checkpoint that carries no model_config sidecar: "
            "True for RoPE, False for additive positions. Leave None to have the loader "
            "refuse a config-less checkpoint rather than assume."
        ),
    )
    rope_theta: float | None = Field(
        default=None,
        gt=0.0,
        description="RoPE base frequency, used only when use_rope is True for a config-less checkpoint.",
    )
    use_alibi: bool | None = Field(
        default=None,
        description=(
            "ALiBi linear-bias position encoding, for a config-less checkpoint. Mutually exclusive with use_rope."
        ),
    )
    peft_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Kwargs forwarded to ``apply_peft`` (e.g. ``{'rank': 8, "
            "'alpha': 16.0}`` for LoRA). Overridden by ``peft_kwargs`` "
            "stored inside the sidecar when ``peft_adapter_path`` is set."
        ),
    )
    peft_adapter_path: str | None = Field(
        default=None,
        description=(
            "Path to a PEFT sidecar file written by ``save_peft`` (typically "
            "``{checkpoint_dir}/peft_adapter_{method}.bin`` from "
            "``PEFTAdapterCheckpointCallback``). When set, the loader "
            "loads the saved adapter values into the model after applying "
            "the method."
        ),
    )
    peft_merge: bool = Field(
        default=False,
        description=(
            "If True, fold the adapter into the base weights at serve "
            "time (saves per-token routing overhead). Loses the ability "
            "to ``disable_peft`` / ``unmerge_peft`` at runtime. Refused "
            "for methods that don't expose a merge helper (bitfit / "
            "qlora / prefix_tuning)."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="LLM_SERVING_")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ServingConfig:
        """Load configuration from a YAML file.

        Shaped after :meth:`llm.training.core.config.Config.from_yaml`, with
        one deliberate divergence: a missing file returns the
        default :class:`ServingConfig` (``llm serve`` treats an absent config
        as "all defaults"), whereas the training side **raises
        FileNotFoundError** on a missing ``--config-path`` (an explicit path
        is always a user error there). Both behaviours are pinned by tests.

        The YAML keys are the unprefixed field names (``api_key``,
        ``model_path``, ``peft_method``, ...). The same config can be set
        via env vars (``LLM_SERVING_API_KEY``, ``LLM_SERVING_MODEL_PATH``,
        ``LLM_SERVING_PEFT_METHOD``, ...).

        Returns:
            A :class:`ServingConfig` instance built from the YAML content —
            or the default config when the path does not exist.
            Validators (``_validate_peft_method``, cross-field consistency)
            run on construction, so unknown PEFT methods and
            inconsistent ``peft_*`` combinations fail loud at load time.
        """
        path = Path(path)
        if not path.exists():
            return cls()
        with path.open(encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}
        _warn_on_shadowed_env_vars(config_dict)
        return cls.model_validate(config_dict)

    # Methods that don't expose a merge helper. ``peft_merge=True`` is
    # rejected for these in the model_validator below — failing loud at
    # startup is better than silently no-op'ing at first-request time.
    _NON_MERGEABLE_METHODS: frozenset[str] = frozenset({"bitfit", "qlora", "prefix_tuning"})

    @field_validator("generation_backend")
    @classmethod
    def _validate_generation_backend(cls, value: str) -> str:
        """Reject an unknown backend name at config-load time.

        ``get_generation_backend`` does fail loudly with the same list, but
        only at the first request after the server has booted — a typo'd
        ``LLM_SERVING_GENERATION_BACKEND=batchedd`` looked fine through
        startup, model load and ``/health``, then 500'd every call. Validating
        here matches the ``peft_method`` / ``attn_impl`` fail-fast contract: a
        bad config never gets a server up.
        """
        # Lazy import: the auth / CLI-startup guards build a config without
        # ever resolving a backend.
        from llm.generation.registry import BACKEND_REGISTRY, ensure_backends_registered

        ensure_backends_registered()
        try:
            BACKEND_REGISTRY.get(value)
        except ValueError as exc:
            raise ValueError(
                f"Unknown generation_backend {value!r}. Registered backends: {BACKEND_REGISTRY.names()}."
            ) from exc
        return value

    @field_validator("peft_method")
    @classmethod
    def _validate_peft_method(cls, value: str | None) -> str | None:
        """Reject unknown PEFT method names at config-load time.

        Built-ins are registered lazily — calling
        :func:`ensure_methods_registered` here is idempotent so the
        validator triggers the bootstrap without surprising the caller
        (subsequent calls return immediately).
        """
        if value is None:
            return None
        # Lazy import to avoid pulling PEFT into the serving import
        # graph just to instantiate the config (the auth / CLI guards
        # build a config at startup with no PEFT).
        from llm.core.peft import PEFT_REGISTRY
        from llm.core.peft.registry import ensure_methods_registered

        ensure_methods_registered()
        try:
            PEFT_REGISTRY.get(value)
        except ValueError as exc:
            raise ValueError(f"Unknown PEFT method {value!r}. Registered methods: {PEFT_REGISTRY.names()}.") from exc
        return value

    @model_validator(mode="after")
    def _validate_positional_scheme(self) -> ServingConfig:
        """Reject contradictory or dangling positional-encoding settings.

        ``use_rope`` / ``use_alibi`` exist for config-less checkpoints, where
        the scheme cannot be recovered from the weights. Declaring both is a
        contradiction, and a ``rope_theta`` without ``use_rope`` would silently
        do nothing — the same "looks configured, changes nothing" trap the
        training config already guards against.
        """
        if self.use_rope and self.use_alibi:
            raise ValueError("use_rope and use_alibi are mutually exclusive position encodings; set only one.")
        if self.rope_theta is not None and not self.use_rope:
            raise ValueError(
                "rope_theta is set but use_rope is not True, so it has no effect. "
                "Set use_rope=True, or drop rope_theta."
            )
        return self

    @model_validator(mode="after")
    def _validate_peft_field_consistency(self) -> ServingConfig:
        """Cross-field PEFT validation.

        - ``peft_adapter_path`` and ``peft_kwargs`` imply a method is set.
        - ``peft_merge=True`` requires a method that exposes a merge
          helper (raises ``ValueError`` for bitfit / qlora /
          prefix_tuning).
        """
        if self.peft_method is None:
            if self.peft_adapter_path is not None:
                raise ValueError(
                    "peft_adapter_path is set but peft_method is None. "
                    "Set peft_method (e.g. 'lora') to identify which "
                    "method the sidecar was saved with."
                )
            if self.peft_kwargs:
                raise ValueError(
                    "peft_kwargs is set but peft_method is None. Set peft_method (e.g. 'lora') to use the kwargs."
                )
            return self

        if self.peft_merge and self.peft_method in self._NON_MERGEABLE_METHODS:
            raise ValueError(
                f"peft_merge=True is not supported for method "
                f"{self.peft_method!r}: it does not expose a merge "
                f"helper. Either set peft_merge=False or pick a "
                f"different method."
            )
        return self


logger = logging.getLogger(__name__)

#: Fields whose env var is worth flagging when a YAML pins them to null.
#:
#: ``api_key`` is the one that matters for safety: a YAML ``api_key: null`` is
#: an EXPLICIT value and pydantic-settings therefore lets it WIN over
#: ``LLM_SERVING_API_KEY``. An operator who exported a key got a server that
#: served anonymously anyway — measured end-to-end before this warning existed
#: (unauthenticated request returned 200 with the env var set).
_SHADOW_SENSITIVE_FIELDS = frozenset({"api_key", "model_path", "peft_adapter_path", "tokenizer_path"})


def _warn_on_shadowed_env_vars(config_dict: dict[str, Any]) -> None:
    """Log when a YAML ``null`` silently overrides an env var that IS set.

    Precedence is the surprise: most operators expect an exported
    ``LLM_SERVING_*`` variable to win over a config file, but an explicit YAML
    key wins under pydantic-settings. A ``null`` is the worst case — it reads
    as "not configured here" while actually CLEARING the value supplied by the
    environment.

    Logging rather than raising: a genuinely-null field is legitimate (the
    shipped demo configs disable optional features that way), and refusing to
    start on it would be wrong. The point is that the operator can see the
    value they set is being ignored.
    """
    for field, value in config_dict.items():
        if value is not None or field not in _SHADOW_SENSITIVE_FIELDS:
            continue
        env_name = f"LLM_SERVING_{field.upper()}"
        if os.environ.get(env_name):
            logger.warning(
                "config YAML sets %s: null, which OVERRIDES the %s environment "
                "variable; remove the line from the YAML to let the env var take effect",
                field,
                env_name,
                extra={"event": "config_env_shadowed", "field": field, "env_var": env_name},
            )
