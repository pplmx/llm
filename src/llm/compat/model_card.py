"""Model-card generation for :mod:`llm.compat.hf_publisher`.

A published Hub repo without a ``README.md`` renders as an empty page: no
license, no task tag, no statement of what the weights are or are not. This
module turns the model facts :func:`llm.compat.hf_publisher.save_pretrained`
already writes into ``config.json`` into a HuggingFace-renderable model card —
a YAML front matter block (the metadata the Hub indexes on) plus Markdown
body.

Design notes:

* The card is rendered from the **saved** ``config.json`` payload rather than
  from live module attributes, so a card can never disagree with the weights
  next to it. The payload is the single source of architecture facts.
* The front matter is a plain mapping dumped with ``yaml.safe_dump``; every
  value is a string, number, bool or list of strings, so no YAML tag can ever
  be emitted for user data.
* The prose is deliberately factual. A card that overstates what these
  weights are is worse than no card, so the limitations section is rendered
  unconditionally and cannot be turned off.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

#: Hub task tag applied to every card this module renders. The publisher
#: saves Llama-shaped causal LMs only, so the tag is not a caller choice.
DEFAULT_TASK_TAG = "text-generation"

#: Hub library tag. ``llm`` is this project's package name.
LIBRARY_NAME = "llm"


def _fmt_int(value: Any) -> str:
    """Render an architecture integer for the prose, or ``unknown``."""
    if isinstance(value, bool) or not isinstance(value, int):
        return "unknown"
    return f"{value:,}"


def _opt_int(value: Any) -> int | None:
    """Config value → int, or ``None`` when it is absent/unusable.

    Absent must stay absent rather than become ``0``: a card that reports a
    hidden size of zero states a fact that is not true, while ``unknown``
    states the fact that is.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except TypeError, ValueError:
        return None


@dataclass(frozen=True, slots=True)
class ModelCardData:
    """Everything a rendered model card says, minus the derived prose.

    The architecture fields are copied from the ``config.json`` payload by
    :meth:`from_model_config`; the rest are caller-supplied publishing facts.

    Attributes:
        model_name: Display name; also the card's ``# `` heading. Defaults to
            ``"llm"`` when the caller has nothing better.
        license: SPDX license identifier used as the Hub ``license`` field,
            e.g. ``"apache-2.0"``.
        language: One or more ISO 639-1 codes, e.g. ``["en"]``. Empty means
            "not stated"; the front matter then omits the field rather than
            claiming a language nobody verified.
        tags: Extra Hub tags, appended after the built-in task/library tags.
            Duplicates are dropped, order preserved.
        datasets: Hub dataset ids used for training, e.g. ``["tatsu-lab/alpaca"]``.
        base_model: Hub repo id this model was fine-tuned from, when it was.
        training_summary: Free-form training facts (steps, tokens, seed, final
            loss …) rendered as a bullet list. Values must be scalars; they are
            stringified into the prose, never into the front matter.
        architecture: ``config.json``'s ``architectures[0]``.
        hidden_size: Transformer width; ``None`` renders as ``unknown``.
        num_layers: Number of transformer blocks.
        num_heads: Attention head count.
        num_kv_heads: Key/value head count (GQA/MQA); the config's kv count, or the
            head count when it omits one, or ``None`` if neither is stated.
        intermediate_size: MLP hidden width.
        vocab_size: Embedding rows.
        max_position_embeddings: Trained context window.
        torch_dtype: Weight dtype string as written to ``config.json``.
        attn_impl: ``"mha"`` / ``"mla"`` / ``"flash_attn"``.
        norm_impl: ``"layer_norm"`` / ``"rms_norm"``.
        hidden_act: MLP activation name.
        use_glu: Whether the MLP is gated (SwiGLU).
        use_rope: Whether attention applies rotary positions.
        rope_theta: RoPE base; only meaningful when ``use_rope``.
        use_alibi: Whether ALiBi linear biases replaced learned positions.
        pos_encoding_learned: Whether additive position embeddings are learned.
        sliding_window: Sliding-window size, or ``None`` for full context.
        attn_sparse: Sparse/streaming scheme mapping, or ``None`` for dense.
        total_parameters: Parameter count; ``None`` hides the line.
        trainable_parameters: Trainable count (differs under PEFT); ``None`` hides it.
    """

    model_name: str = "llm"
    license: str = "apache-2.0"
    language: tuple[str, ...] = ("en",)
    tags: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    base_model: str | None = None
    training_summary: Mapping[str, Any] = field(default_factory=dict)

    architecture: str = "LlamaForCausalLM"
    hidden_size: int | None = None
    num_layers: int | None = None
    num_heads: int | None = None
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    vocab_size: int | None = None
    max_position_embeddings: int | None = None
    torch_dtype: str = "float32"
    attn_impl: str = "mha"
    norm_impl: str = "layer_norm"
    hidden_act: str = "silu"
    use_glu: bool = True
    use_rope: bool = False
    rope_theta: float = 10000.0
    use_alibi: bool = False
    pos_encoding_learned: bool = False
    sliding_window: int | None = None
    attn_sparse: Mapping[str, Any] | None = None
    total_parameters: int | None = None
    trainable_parameters: int | None = None

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not self.license.strip():
            raise ValueError("license must be a non-empty string; put it in a LICENSE file and name it here")
        for code in self.language:
            if not code.strip():
                raise ValueError(f"language contains an empty code: {self.language!r}")

    # --- construction ------------------------------------------------------

    @classmethod
    def from_model_config(
        cls,
        config: Mapping[str, Any],
        *,
        model_name: str = "llm",
        license: str = "apache-2.0",
        language: tuple[str, ...] = ("en",),
        tags: tuple[str, ...] = (),
        datasets: tuple[str, ...] = (),
        base_model: str | None = None,
        training_summary: Mapping[str, Any] | None = None,
        total_parameters: int | None = None,
        trainable_parameters: int | None = None,
    ) -> ModelCardData:
        """Build card data from a ``config.json`` payload.

        Missing or malformed keys degrade to the dataclass defaults instead of
        raising: a card is a description of the artifact, so it must not be the
        thing that breaks publishing. ``license`` and ``model_name`` still
        raise, because those are the two claims a card exists to make.
        """
        architectures = config.get("architectures") or []
        architecture = architectures[0] if architectures else "LlamaForCausalLM"
        return cls(
            model_name=model_name,
            license=license,
            language=tuple(language),
            tags=tuple(tags),
            datasets=tuple(datasets),
            base_model=base_model,
            training_summary=dict(training_summary or {}),
            architecture=str(architecture),
            hidden_size=_opt_int(config.get("hidden_size")),
            num_layers=_opt_int(config.get("num_hidden_layers")),
            num_heads=_opt_int(config.get("num_attention_heads")),
            # GQA configs state both counts; a missing kv count means MHA.
            num_kv_heads=_opt_int(config.get("num_key_value_heads")) or _opt_int(config.get("num_attention_heads")),
            intermediate_size=_opt_int(config.get("intermediate_size")),
            vocab_size=_opt_int(config.get("vocab_size")),
            max_position_embeddings=_opt_int(config.get("max_position_embeddings")),
            torch_dtype=str(config.get("torch_dtype") or "float32"),
            attn_impl=str(config.get("attn_impl") or "mha"),
            norm_impl=str(config.get("norm_impl") or "layer_norm"),
            hidden_act=str(config.get("hidden_act") or "silu"),
            use_glu=bool(config.get("use_glu", True)),
            use_rope=bool(config.get("use_rope", False)),
            rope_theta=float(config.get("rope_theta") or 10000.0),
            use_alibi=bool(config.get("use_alibi", False)),
            pos_encoding_learned=bool(config.get("pos_encoding_learned", False)),
            sliding_window=config.get("sliding_window"),
            attn_sparse=dict(config["attn_sparse"]) if config.get("attn_sparse") else None,
            total_parameters=total_parameters,
            trainable_parameters=trainable_parameters,
        )

    # --- rendering ---------------------------------------------------------

    def hub_tags(self) -> list[str]:
        """Hub tags in render order: built-ins first, then caller tags, deduped."""
        ordered = [DEFAULT_TASK_TAG, LIBRARY_NAME, *self.tags]
        seen: set[str] = set()
        deduped: list[str] = []
        for tag in ordered:
            if tag and tag not in seen:
                seen.add(tag)
                deduped.append(tag)
        return deduped

    def front_matter(self) -> dict[str, Any]:
        """The YAML metadata block the Hub reads."""
        meta: dict[str, Any] = {
            "license": self.license,
            "library_name": LIBRARY_NAME,
            "tags": self.hub_tags(),
        }
        if self.language:
            meta["language"] = list(self.language)
        if self.datasets:
            meta["datasets"] = list(self.datasets)
        if self.base_model:
            meta["base_model"] = self.base_model
        return meta

    def render(self) -> str:
        """Render the complete ``README.md`` (front matter + Markdown body)."""
        front = yaml.safe_dump(self.front_matter(), sort_keys=False, allow_unicode=True, default_flow_style=False)
        sections = [f"---\n{front}---\n", f"# {self.model_name}\n", *self._body_sections()]
        return "\n".join(section.rstrip("\n") + "\n" for section in sections)

    def _body_sections(self) -> list[str]:
        return [
            "This model card was generated from the `config.json` saved next to the\nweights by `llm.compat.hf_publisher.save_pretrained`.\n",
            self._details_section(),
            self._training_section(),
            self._usage_section(),
            self._limitations_section(),
        ]

    def _details_section(self) -> str:
        rows = [
            ("Architecture", self.architecture),
            ("Total parameters", _fmt_int(self.total_parameters) if self.total_parameters is not None else "unknown"),
        ]
        if self.trainable_parameters is not None and self.trainable_parameters != self.total_parameters:
            rows.append(("Trainable parameters", _fmt_int(self.trainable_parameters)))
        rows.extend(
            [
                ("Hidden size", _fmt_int(self.hidden_size)),
                ("Layers", _fmt_int(self.num_layers)),
                ("Attention heads", _fmt_int(self.num_heads)),
                ("Key/value heads", _fmt_int(self.num_kv_heads)),
                ("MLP width", _fmt_int(self.intermediate_size)),
                ("Vocabulary size", _fmt_int(self.vocab_size)),
                ("Context length", _fmt_int(self.max_position_embeddings)),
                ("Weight dtype", self.torch_dtype),
                ("Attention", self.attn_impl),
                ("Normalization", self.norm_impl),
                ("MLP activation", f"{self.hidden_act} ({'gated' if self.use_glu else 'ungated'})"),
                ("Position encoding", self._position_encoding_label()),
            ]
        )
        if self.sliding_window is not None:
            rows.append(("Sliding window", _fmt_int(self.sliding_window)))
        if self.attn_sparse is not None:
            rows.append(("Sparse attention", _render_mapping(self.attn_sparse)))
        lines = ["## Model details", "", "| Field | Value |", "| --- | --- |"]
        lines.extend(f"| {name} | {value} |" for name, value in rows)
        return "\n".join(lines) + "\n"

    def _position_encoding_label(self) -> str:
        if self.use_alibi:
            return "ALiBi (linear bias)"
        if self.use_rope:
            return f"RoPE (theta={self.rope_theta:g})"
        if self.pos_encoding_learned:
            return "learned absolute embeddings"
        return "sinusoidal absolute embeddings"

    def _training_section(self) -> str:
        if not self.training_summary:
            return "## Training\n\nTraining hyperparameters were not recorded when this card was written.\n"
        lines = ["## Training", "", "| Field | Value |", "| --- | --- |"]
        lines.extend(f"| {key} | {_render_scalar(value)} |" for key, value in self.training_summary.items())
        if self.datasets:
            lines.extend(["", "Datasets: " + ", ".join(f"`{name}`" for name in self.datasets)])
        return "\n".join(lines) + "\n"

    def _usage_section(self) -> str:
        return (
            "## How to use\n\n"
            "```python\n"
            "import torch\n"
            "\n"
            "from llm.compat.hf_loader import from_pretrained\n"
            "\n"
            'model = from_pretrained("<this repo>", device="cuda")\n'
            "model.eval()  # required for inference: dropout is active in training mode\n"
            "with torch.no_grad():\n"
            "    logits = model(input_ids)\n"
            "```\n"
        )

    def _limitations_section(self) -> str:
        lines = [
            "## Limitations",
            "",
            "- The published `config.json` uses Llama naming so this project's loader can read it.",
            "  The network is **this project's architecture**: its decoder blocks are not",
            "  transformers' `LlamaDecoderLayer`. Loading these weights through",
            "  `transformers.AutoModelForCausalLM` builds a different function rather than",
            "  failing, so use `llm.compat.hf_loader.from_pretrained`.",
            "- `from_pretrained` returns the model in training mode. Call `.eval()` before",
            "  generating, or the dropout in every block changes the logits.",
        ]
        if not self.training_summary:
            lines.append("- No training dataset or hyperparameters are recorded on this card.")
        return "\n".join(lines) + "\n"


def _render_scalar(value: Any) -> str:
    """Stringify a training-summary value without letting it break the table."""
    text = f"{value:g}" if isinstance(value, float) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _render_mapping(mapping: Mapping[str, Any]) -> str:
    """Render a nested mapping as a single pipe-safe table cell."""
    parts = [f"{key}={_render_scalar(value)}" for key, value in mapping.items()]
    return ", ".join(parts) if parts else "enabled"


#: Default card file name, as the Hub expects.
MODEL_CARD_FILENAME = "README.md"


def write_model_card(card: ModelCardData, save_directory: str | Path) -> Path:
    """Render ``card`` into ``save_directory/README.md`` and return that path.

    The file is written atomically-adjacent (a plain write, like the other
    publisher outputs) and last: an interrupted save leaves a directory whose
    metadata does not yet claim a model, which is the safe direction.
    """
    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)
    path = save_directory / MODEL_CARD_FILENAME
    path.write_text(card.render(), encoding="utf-8")
    return path
