import pytest
import torch
import torch.nn as nn

from llm.utils.common import get_activation_layer, resolve_device


@pytest.mark.quick
def test_get_activation_layer_supported_activations():
    """Test that get_activation_layer returns the correct activation class for supported names."""
    # Test cases: (activation_name, expected_class)
    test_cases = [
        ("gelu", nn.GELU),
        ("GELU", nn.GELU),  # Test case-insensitivity
        ("relu", nn.ReLU),
        ("ReLU", nn.ReLU),
        ("silu", nn.SiLU),
        ("SiLU", nn.SiLU),
        ("swish", nn.SiLU),  # swish is an alias for SiLU
        ("SWISH", nn.SiLU),
        ("leaky_relu", nn.LeakyReLU),
        ("LEAKY_RELU", nn.LeakyReLU),
    ]

    for name, expected_class in test_cases:
        assert get_activation_layer(name) == expected_class


@pytest.mark.quick
def test_get_activation_layer_unsupported_activation():
    """Test that get_activation_layer raises ValueError for unsupported activation names."""
    with pytest.raises(
        ValueError, match="Unsupported activation function: unknown_activation"
    ):  # Updated error message
        get_activation_layer("unknown_activation")


@pytest.mark.quick
def test_get_activation_layer_case_insensitivity():
    """Test that get_activation_layer is case-insensitive."""
    assert get_activation_layer("GeLu") == nn.GELU
    assert get_activation_layer("ReLU") == nn.ReLU
    assert get_activation_layer("SiLu") == nn.SiLU
    assert get_activation_layer("SwIsH") == nn.SiLU
    assert get_activation_layer("LeAkY_ReLu") == nn.LeakyReLU


# --- resolve_device ---------------------------------------------------------
#
# Three components (CalibrationDataCollector.collect, PagedKVCache.__init__,
# ContinuousBatchingEngine.__init__) defaulted their ``device`` argument to the
# literal "cuda". On a CPU-only host that raised
# ``RuntimeError: Found no NVIDIA driver`` while merely CONSTRUCTING them —
# before a caller had any chance to pass an explicit device — so every
# GPU-less CI runner failed. These tests pin the resolver those defaults now
# use; the component-level regressions live beside each component.


@pytest.mark.quick
def test_resolve_device_auto_follows_the_host(monkeypatch):
    """``"auto"`` means "CUDA when present, otherwise CPU" — not "always CUDA"."""
    import llm.utils.common as common

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: False)
    assert common.resolve_device("auto") == torch.device("cpu")

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    assert common.resolve_device("auto") == torch.device("cuda")


@pytest.mark.quick
def test_resolve_device_none_is_the_same_as_auto(monkeypatch):
    """``None`` must not fall through to ``torch.device(None)``.

    ``None`` is the default at every call site, so treating it as a literal
    device spec would raise ``TypeError`` on every construction instead of
    selecting the host's device.
    """
    import llm.utils.common as common

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: False)
    assert common.resolve_device(None) == common.resolve_device("auto")


@pytest.mark.quick
def test_resolve_device_passes_explicit_devices_through(monkeypatch):
    """An explicit device is honoured even when CUDA is available."""
    import llm.utils.common as common

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    assert common.resolve_device("cpu") == torch.device("cpu")
    assert common.resolve_device(torch.device("cpu")) == torch.device("cpu")


@pytest.mark.quick
def test_resolve_device_returns_the_same_torch_device_object():
    """An already-built ``torch.device`` is returned as-is, not re-wrapped."""
    device = torch.device("cpu")
    assert resolve_device(device) is device


# --- "glu" is not a usable activation --------------------------------------
#
# `nn.GLU` halves its last dimension, but `MLP` sits it between
# `fc1: hidden->intermediate` and `fc2: intermediate->hidden`, so the tensor
# reaching `fc2` is half-width and the first forward raises
# "mat1 and mat2 shapes cannot be multiplied". Config validation and
# construction both succeeded, so the failure surfaced in the first training /
# eval / serving step instead. The supported gating path is `use_glu=True`.


@pytest.mark.quick
def test_glu_is_refused_with_a_pointer_to_use_glu():
    with pytest.raises(ValueError, match="use_glu=True"):
        get_activation_layer("glu")

    # Case-insensitive, like every other name.
    with pytest.raises(ValueError, match="use_glu=True"):
        get_activation_layer("GLU")


@pytest.mark.quick
def test_glu_is_not_advertised_as_supported():
    """The error message must not list a name it then refuses."""
    with pytest.raises(ValueError, match="Unsupported activation") as excinfo:
        get_activation_layer("not_an_activation")

    assert "glu" not in str(excinfo.value).replace("use_glu", "")


@pytest.mark.quick
def test_a_gated_mlp_is_available_through_use_glu_instead():
    """The supported route really works, so the error names a real alternative."""
    import torch

    from llm.core.mlp import MLP

    mlp = MLP(hidden_size=16, intermediate_size=32, use_glu=True, activation="silu").eval()
    with torch.no_grad():
        out = mlp(torch.randn(2, 3, 16))

    assert out.shape == (2, 3, 16)
