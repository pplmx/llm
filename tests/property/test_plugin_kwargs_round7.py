"""Property test for third-party MLP factories registered in ``MLP_REGISTRY``.

Bug (commit ``b05bf008``): ``TransformerBlock`` passed the full built-in kwargs
map (``include_norm_residual`` / ``use_glu`` / ``norm_first`` and friends) to
whatever factory ``MLP_REGISTRY`` resolved. A third-party plugin declaring only
``hidden_size`` / ``intermediate_size`` — the registry exists as an extension
point — failed with "got an unexpected keyword argument
'include_norm_residual'", so the registry was not actually extensible.

The property: for any narrow factory registered under a name, a block builds and
runs, and the factory receives only the parameters it declares.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.registry import MLP_REGISTRY
from llm.core.transformer_block import TransformerBlock

_RECEIVED: dict[str, object] = {}


def _narrow_mlp(hidden_size: int, intermediate_size: int | None = None) -> torch.nn.Module:
    _RECEIVED["hidden_size"] = hidden_size
    _RECEIVED["intermediate_size"] = intermediate_size
    # A shape-preserving stand-in: the block only needs hidden -> hidden.
    return torch.nn.Identity()


@settings(max_examples=10, deadline=None)
@given(
    hidden_size=st.sampled_from([8, 16]),
    num_heads=st.sampled_from([1, 2]),
)
def test_a_narrow_mlp_plugin_builds_a_block(hidden_size: int, num_heads: int) -> None:
    name = "round7_narrow_mlp"
    try:
        MLP_REGISTRY.replace(name, _narrow_mlp)
        block = TransformerBlock(hidden_size=hidden_size, num_heads=num_heads, mlp_impl=name)
        hidden = torch.zeros(1, 2, hidden_size)
        output = block(hidden)
        assert tuple(output.shape) == (1, 2, hidden_size)
        assert _RECEIVED["hidden_size"] == hidden_size
        assert _RECEIVED["intermediate_size"] == 4 * hidden_size
    finally:
        MLP_REGISTRY._entries.pop(name, None)
