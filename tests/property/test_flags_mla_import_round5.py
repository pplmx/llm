"""Property tests for model-defining flag mapping, MLA latents, and the runtime import contract.

Bugs:

* commit ``af9409c5`` — model-defining flags (RoPE, bias-free, norm order, learned
  PE, MLP activation) had no ``ModelConfig`` fields, so a checkpoint could not
  carry them: serving rebuilt the same shapes with a different function. The
  roundtrip starts in ``decoder_kwargs_from_config``, which must pass every flag
  through.
* commit ``fe20581e`` (unclassified) — MLA's latent projections had the wrong
  dimensions: ``latent_v_proj`` must project hidden → latent_dim and
  ``latent_output_proj`` latent_dim → hidden, or the latent attention cannot
  compress and the forward raises a shape error.
* commit ``5b419944`` (unclassified) — ``KVCache`` was imported only under
  ``TYPE_CHECKING`` in ``llm.models.decoder``, so code that reached for the name
  at runtime raised ``AttributeError`` even though the module annotates with it.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.attn.mla import MultiLatentAttention
from llm.core.kv_cache import KVCache
from llm.models.config import ModelConfig
from llm.runtime.model_factory import decoder_kwargs_from_config

_FLAG_NAMES = (
    "pos_encoding_learned",
    "norm_first",
    "qkv_bias",
    "mlp_bias",
    "lm_head_bias",
    "use_rope",
)


@settings(max_examples=40, deadline=None)
@given(
    flags=st.fixed_dictionaries({name: st.booleans() for name in _FLAG_NAMES}),
    activation=st.sampled_from(["gelu", "relu", "silu", "leaky_relu"]),
    rope_theta=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_every_model_defining_flag_reaches_the_decoder_kwargs(
    flags: dict[str, bool], activation: str, rope_theta: float
) -> None:
    config = ModelConfig(mlp_activation=activation, rope_theta=rope_theta, **flags)
    kwargs = decoder_kwargs_from_config(config)
    for name, value in flags.items():
        assert kwargs[name] is value, f"{name} was not carried into the decoder kwargs"
    assert kwargs["mlp_activation"] == activation
    assert kwargs["rope_theta"] == rope_theta


@settings(max_examples=20, deadline=None)
@given(
    head_dim=st.sampled_from([2, 4, 8]),
    num_heads=st.integers(min_value=1, max_value=4),
    latent_dim=st.integers(min_value=1, max_value=4),
    num_latents=st.integers(min_value=1, max_value=4),
)
def test_mla_latent_projections_compress_and_restore_the_hidden_size(
    head_dim: int, num_heads: int, latent_dim: int, num_latents: int
) -> None:
    hidden_size = head_dim * num_heads
    attention = MultiLatentAttention(
        hidden_size,
        num_heads=num_heads,
        num_latents=num_latents,
        latent_dim=latent_dim,
        include_norm_residual=False,
    )
    assert attention.latent_v_proj.weight.shape == (latent_dim, hidden_size)
    assert attention.latent_output_proj.weight.shape == (hidden_size, latent_dim)

    hidden = torch.randn(2, 3, hidden_size)
    output = attention(hidden)
    assert tuple(output.shape) == (2, 3, hidden_size)
    assert torch.isfinite(output).all()


def test_kv_cache_is_importable_at_runtime_from_the_decoder_module() -> None:
    import llm.models.decoder as decoder_module

    assert decoder_module.KVCache is KVCache
