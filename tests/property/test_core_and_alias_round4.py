"""Property tests for core device/dtype handling and the legacy config alias.

Bugs:

* commit ``4cbeaab5`` (unclassified) — ``MLP`` accepted a pre-created norm
  instance but never moved it to the requested device/dtype, so a caller passing
  a CPU ``nn.LayerNorm`` into a float64 model hit a dtype mismatch at the first
  forward.
* commit ``7288407c`` (unclassified) — ``TransformerBlock.forward(use_cache=True)``
  raised ``RuntimeError("use_cache=True requires the attention KV tuple")`` when
  the attention backend manages its own cache and returns ``None`` (MLA). The
  decoder ignores that second element, so the guard rejected a supported path.
* commit ``6a9325e4`` (unclassified) — ``TrainingConfig`` did not accept the
  legacy ``learning_rate`` spelling in config dicts, so older presets validated
  with the default 1e-3 instead of the configured value.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.mlp import MLP
from llm.core.transformer_block import TransformerBlock
from llm.training.core.config import TrainingConfig


@settings(max_examples=30, deadline=None)
@given(
    hidden=st.integers(min_value=2, max_value=8),
    dtype=st.sampled_from([torch.float32, torch.float64]),
)
def test_a_provided_norm_instance_is_moved_to_the_model_dtype(hidden: int, dtype: torch.dtype) -> None:
    """Every parameter of the MLP — including the caller's norm — shares one dtype."""
    norm = torch.nn.LayerNorm(hidden)  # created on CPU/float32 by the caller
    mlp = MLP(hidden, norm_type=norm, dtype=dtype)
    assert mlp.norm is not None
    for name, parameter in mlp.named_parameters():
        assert parameter.dtype == dtype, f"{name} stayed {parameter.dtype} while the model is {dtype}"
    # The norm actually produces a dtype-consistent tensor.
    out = mlp(torch.zeros(2, hidden, dtype=dtype))
    assert out.dtype == dtype


@settings(max_examples=15, deadline=None)
@given(batch=st.integers(min_value=1, max_value=2), seq=st.integers(min_value=1, max_value=4))
def test_a_backend_that_manages_its_own_cache_may_return_none(batch: int, seq: int) -> None:
    """MLA updates its cache in place and returns ``(output, None)``."""
    block = TransformerBlock(hidden_size=8, num_heads=2, attn_impl="mla", num_kv_heads=2)
    hidden = torch.zeros(batch, seq, 8)

    output, current_kv = block(hidden, use_cache=True)
    assert current_kv is None, "the MLA path is expected to return no KV tuple"
    assert tuple(output.shape) == (batch, seq, 8)
    assert torch.isfinite(output).all()

    no_cache = block(hidden, use_cache=False)
    assert isinstance(no_cache, torch.Tensor), "use_cache=False must return the bare output"


@settings(max_examples=20, deadline=None)
@given(lr=st.floats(min_value=1e-6, max_value=10.0, allow_nan=False, allow_infinity=False))
def test_the_legacy_learning_rate_spelling_survives_config_validation(lr: float) -> None:
    """Older preset dicts use ``learning_rate``; dropping it silently changes the run."""
    assert TrainingConfig.model_validate({"learning_rate": lr}).lr == pytest.approx(lr)
    assert TrainingConfig.model_validate({"lr": lr}).lr == pytest.approx(lr)
