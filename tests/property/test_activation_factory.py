"""Property tests for the MLP activation factory's refusal of ``glu``.

Bug (guard ``glu-refused``, commit ``9eb668fe``): ``mlp_activation='glu'``
returned ``nn.GLU``, which halves its last dimension. The MLP places the
activation between two full-width projections, so construction and config
validation both succeeded and the first training/eval/serving forward failed
with ``mat1 and mat2 shapes cannot be multiplied`` — far from the cause.

The properties: every supported name resolves to a module class, and every
other name is refused at lookup time rather than at the first forward.
"""

from __future__ import annotations

import pytest
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.utils.common import get_activation_layer

_SUPPORTED = {"gelu", "relu", "silu", "swish", "leaky_relu"}


@settings(max_examples=60, deadline=None)
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz_ -", min_size=1, max_size=12))
def test_supported_names_resolve_and_everything_else_is_refused(name: str) -> None:
    normalized = name.lower()
    if normalized in _SUPPORTED:
        layer = get_activation_layer(name)
        assert issubclass(layer, nn.Module)
    else:
        try:
            get_activation_layer(name)
        except ValueError:
            return
        raise AssertionError(f"unsupported activation {name!r} was accepted instead of refused")


@settings(max_examples=10, deadline=None)
@given(st.sampled_from(sorted(_SUPPORTED)))
def test_supported_activations_preserve_the_mlp_width(name: str) -> None:
    layer = get_activation_layer(name)()
    tensor = nn.functional.linear(nn.Linear(4, 4).weight * 0, nn.Linear(4, 4).weight)
    assert layer(tensor).shape[-1] == 4, f"{name} changed the last dimension"


def test_glu_is_refused_with_an_actionable_message() -> None:
    """``nn.GLU`` halves the last dimension, so it cannot sit between the projections."""
    for spelling in ("glu", "GLU", "Glu"):
        with pytest.raises(ValueError, match="use_glu"):
            get_activation_layer(spelling)
