"""Central model construction for training, serving, and compat loaders."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from llm.models.config import ModelConfig
from llm.models.decoder import DecoderModel
from llm.runtime.registry import Registry

ModelBuilder = Callable[..., nn.Module]

MODEL_REGISTRY: Registry[ModelBuilder] = Registry("Model")


def build_decoder(
    *,
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    max_seq_len: int = 512,
    intermediate_size: int | None = None,
    embedding_dropout_p: float = 0.1,
    attn_dropout_p: float = 0.1,
    mlp_dropout_p: float = 0.1,
    num_experts: int = 0,
    top_k: int = 0,
    num_kv_heads: int | None = None,
    use_glu: bool = False,
    attn_impl: str = "mha",
    mlp_impl: str = "mlp",
    norm_eps: float = 1e-5,
    norm_impl: str = "layer_norm",
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    **kwargs: Any,
) -> DecoderModel:
    """Construct a DecoderModel from explicit architecture kwargs."""
    return DecoderModel(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        intermediate_size=intermediate_size,
        embedding_dropout_p=embedding_dropout_p,
        attn_dropout_p=attn_dropout_p,
        mlp_dropout_p=mlp_dropout_p,
        num_experts=num_experts,
        top_k=top_k,
        num_kv_heads=num_kv_heads,
        use_glu=use_glu,
        attn_impl=attn_impl,
        mlp_impl=mlp_impl,
        norm_eps=norm_eps,
        norm_impl=norm_impl,
        device=device,
        dtype=dtype,
        **kwargs,
    )


def build_regression_mlp(
    *,
    hidden_size: int,
    intermediate_size: int | None = None,
    dropout_p: float = 0.1,
    use_glu: bool = False,
    **_: Any,
) -> nn.Module:
    """Construct a standalone MLP for the synthetic regression demo task."""
    from llm.core.mlp import MLP

    return MLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dropout_p=dropout_p,
        use_glu=use_glu,
    )


def decoder_kwargs_from_config(config: ModelConfig, **overrides: Any) -> dict[str, Any]:
    """Map a ModelConfig into DecoderModel constructor kwargs."""
    kwargs: dict[str, Any] = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_layers,
        "num_heads": config.num_heads,
        "max_seq_len": config.max_seq_len,
        "intermediate_size": config.intermediate_size,
        "embedding_dropout_p": config.dropout,
        "attn_dropout_p": config.dropout,
        "mlp_dropout_p": config.dropout,
        "num_experts": config.num_experts,
        "top_k": config.top_k,
        "num_kv_heads": config.num_kv_heads,
        "use_glu": config.use_glu,
        "attn_impl": config.attn_impl,
        "mlp_impl": config.mlp_impl,
        "norm_impl": config.norm_impl,
        "pos_encoding_learned": config.pos_encoding_learned,
        "mlp_activation": config.mlp_activation,
        "norm_first": config.norm_first,
        "qkv_bias": config.qkv_bias,
        "mlp_bias": config.mlp_bias,
        "lm_head_bias": config.lm_head_bias,
        "use_rope": config.use_rope,
        "rope_theta": config.rope_theta,
        "use_alibi": config.use_alibi,
        "window_size": config.window_size,
        "norm_eps": config.norm_eps,
        "padding_idx": config.padding_idx,
        "scale_embeddings": config.scale_embeddings,
        "attn_sparse": config.attn_sparse,
    }
    kwargs.update(overrides)
    return kwargs


class ModelFactory:
    """Resolve registered model builders from typed or raw configuration."""

    #: Parameter names that mark a builder as decoder-shaped (the model-family
    #: extension point). Such builders must receive the full decoder kwargs,
    #: not the 4 MLP fields.
    _DECODER_SHAPE_ARGS = ("vocab_size", "num_layers", "num_heads")

    @staticmethod
    def from_config(config: ModelConfig, *, model_type: str = "decoder", **overrides: Any) -> nn.Module:
        if model_type == "decoder":
            kwargs = decoder_kwargs_from_config(config, **overrides)
        else:
            # Shape the kwargs to the REGISTERED BUILDER's signature, not to a
            # hardcoded MLP shape: every non-decoder builder used to receive
            # only {hidden_size, intermediate_size, dropout_p, use_glu}, so a
            # third-party decoder-family plugin (MODEL_REGISTRY is the
            # llm.models entry-point extension point) got a confusing TypeError
            # or — with a ``**kwargs`` catch-all — a silently-broken model
            # built from the wrong fields.
            builder = MODEL_REGISTRY.get(model_type)
            params = inspect.signature(builder).parameters
            if all(arg in params for arg in ModelFactory._DECODER_SHAPE_ARGS):
                kwargs = decoder_kwargs_from_config(config, **overrides)
            else:
                kwargs = {
                    "hidden_size": config.hidden_size,
                    "intermediate_size": config.intermediate_size,
                    "dropout_p": config.dropout,
                    "use_glu": config.use_glu,
                }
                kwargs.update(overrides)
        return ModelFactory.build(model_type, **kwargs)

    @staticmethod
    def build(model_type: str = "decoder", **kwargs: Any) -> nn.Module:
        builder = MODEL_REGISTRY.get(model_type)
        return builder(**kwargs)
