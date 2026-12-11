"""Property tests for repeated adapter disable/enable cycles.

Bug (guard ``disable-adapter-idempotent``, commit ``72c86e32``):
``disable_adapter`` snapshotted the up-projection unconditionally and then
zeroed it, so a second call saved the zeros written by the first;
``enable_adapter`` then restored those zeros and the trained adapter was gone,
with no error. Measured with a non-zero up-projection: ``disable -> disable ->
enable`` left the weight at **0 instead of 0.7**.

The property: for any trained up-projection and any nesting depth, a balanced
disable/enable sequence must return the layer to exactly its original function.
"""

from __future__ import annotations

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.adapter import AdapterLinear, disable_adapter, enable_adapter

_FLOATS = st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False)


@st.composite
def _trained_adapter(draw: st.DrawFn) -> tuple[torch.nn.Sequential, torch.Tensor, int]:
    hidden = draw(st.integers(min_value=2, max_value=4))
    bottleneck = draw(st.integers(min_value=1, max_value=3))
    disables = draw(st.integers(min_value=1, max_value=4))
    base = torch.nn.Linear(hidden, hidden)
    adapter = AdapterLinear(base, bottleneck)
    weight = torch.tensor(draw(st.lists(_FLOATS, min_size=bottleneck * hidden, max_size=bottleneck * hidden)))
    bias = torch.tensor(draw(st.lists(_FLOATS, min_size=hidden, max_size=hidden)))
    with torch.no_grad():
        adapter.up.weight.copy_(weight.reshape(hidden, bottleneck))
        adapter.up.bias.copy_(bias)
    model = torch.nn.Sequential(adapter)
    sample = torch.tensor(draw(st.lists(_FLOATS, min_size=hidden, max_size=hidden))).reshape(1, hidden)
    return model, sample, disables


@settings(max_examples=25, deadline=None)
@given(_trained_adapter())
def test_balanced_disable_enable_restores_the_trained_adapter(
    case: tuple[torch.nn.Sequential, torch.Tensor, int],
) -> None:
    model, sample, disables = case
    adapter = model[0]
    assert isinstance(adapter, AdapterLinear)
    trained_weight = adapter.up.weight.detach().clone()
    trained_bias = adapter.up.bias.detach().clone()
    reference_output = model(sample).detach().clone()

    for _ in range(disables):
        disable_adapter(model)
        assert torch.count_nonzero(adapter.up.weight) == 0, "a disabled adapter must contribute nothing"
        assert torch.count_nonzero(adapter.up.bias) == 0

    enable_adapter(model)
    torch.testing.assert_close(adapter.up.weight.detach(), trained_weight)
    torch.testing.assert_close(adapter.up.bias.detach(), trained_bias)
    torch.testing.assert_close(model(sample).detach(), reference_output)
