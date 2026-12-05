import math
from collections.abc import Callable
from typing import TypedDict

import torch
from torch import nn


class FactoryKwargs(TypedDict, total=False):
    """Factory keyword arguments for ``nn.Module`` constructors."""

    device: torch.device | str
    dtype: torch.dtype


def resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve a device specification, defaulting to whatever this host can run.

    ``None`` and the string ``"auto"`` both mean "use CUDA when this host has
    it, otherwise CPU". Every other value is passed through to
    :class:`torch.device` unchanged, including an already-built one.

    Components that allocate their own tensors used to hard-code
    ``device="cuda"`` as the default, so merely *constructing* them raised
    ``RuntimeError: Found no NVIDIA driver`` on a CPU-only host — before any
    caller had a chance to override the argument. Resolving through this helper
    keeps the convenience of a GPU default while making construction work
    everywhere.

    Args:
        device: ``None`` / ``"auto"`` for automatic selection, or any value
            :class:`torch.device` accepts.

    Returns:
        The resolved :class:`torch.device`.
    """
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device if isinstance(device, torch.device) else torch.device(device)


def make_factory_kwargs(
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> FactoryKwargs:
    """
    Create factory_kwargs dict for nn.Module constructors.

    Args:
        device: Target device.
        dtype: Target data type.

    Returns:
        Dict with device and dtype keys (only non-None values).
    """
    kwargs: FactoryKwargs = {}
    if device is not None:
        kwargs["device"] = device
    if dtype is not None:
        kwargs["dtype"] = dtype
    return kwargs


def get_activation_layer(activation_name: str) -> Callable:
    """Look up an activation layer class by name (case-insensitive).

    Args:
        activation_name: Name of the activation function.

    Returns:
        The corresponding activation module class.

    Raises:
        ValueError: When the requested activation name is not supported.
    """
    match activation_name.lower():
        case "gelu":
            return nn.GELU
        case "relu":
            return nn.ReLU
        case "silu" | "swish":  # swish is SiLU
            return nn.SiLU
        case "glu":
            # ``nn.GLU`` halves its last dimension, but ``MLP`` places the
            # activation between ``fc1: hidden->intermediate`` and
            # ``fc2: intermediate->hidden``, so the tensor reaching ``fc2``
            # would be half-width and the first forward raises
            # ``mat1 and mat2 shapes cannot be multiplied``. A config
            # validation and a successful construction therefore both passed
            # and the failure landed in the first training/eval/serving step.
            # Gating is supported through ``use_glu=True``, which adds a
            # ``gate_proj`` and keeps the widths consistent.
            raise ValueError(
                "mlp_activation='glu' is not usable as a plain activation: nn.GLU halves the "
                "last dimension, so it cannot sit between the MLP's two full-width projections. "
                "Use use_glu=True for a gated (SwiGLU-style) MLP, which adds a gate_proj instead."
            )
        case "leaky_relu":
            return nn.LeakyReLU
        case _:
            supported_activations = ["gelu", "relu", "silu", "swish", "leaky_relu"]
            raise ValueError(
                f"Unsupported activation function: {activation_name}. Supported activations are: {supported_activations}"
            )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """
    Counts the total and trainable parameters of a PyTorch model.

    Args:
        model (nn.Module): The model to inspect.

    Returns:
        tuple[int, int]: A tuple containing:
            - total_params (int): The total number of parameters.
            - trainable_params (int): The number of trainable parameters.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def init_lora_weights(lora_a: nn.Parameter, lora_b: nn.Parameter) -> None:
    """
    Initialize LoRA weights: A with Kaiming uniform, B with zeros.

    This ensures the LoRA adaptation starts at zero (output = base_output initially).

    Args:
        lora_a: LoRA A matrix (in_features x rank)
        lora_b: LoRA B matrix (rank x out_features)
    """
    nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
    nn.init.zeros_(lora_b)
