import numpy as np
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer Normalization over the trailing dimensions of the input.

    LayerNorm normalises each sample's features independently, so — unlike
    Batch Normalization — it has no dependence on the batch size and applies
    unchanged to sequence models (RNN, Transformer).

    For one element ``x_i`` of a sample, over the normalised dimensions H:

        mean = (1/H) * sum(x_i)
        var  = (1/H) * sum((x_i - mean)^2)
        x_normalized = (x - mean) / sqrt(var + eps)
        output = gamma * x_normalized + beta

    Args:
        normalized_shape: Trailing-dimension shape over which to normalise.
            For an input of shape ``(N, C, H, W)``, passing ``(H, W)``
            normalises the last two dimensions; passing an int such as ``W``
            normalises only the last one.
        eps: Small constant added to the variance before the square root, so
            a constant slice does not divide by zero. Defaults to 1e-5.
        elementwise_affine: When True, register learnable ``gamma`` (weight,
            initialised to 1) and ``beta`` (bias, initialised to 0) shaped
            like ``normalized_shape``. Defaults to True.
    """

    def __init__(
        self,
        normalized_shape: int | list[int] | tuple[int, ...],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ):
        super().__init__()

        # Normalise every accepted spelling to a tuple.
        if isinstance(normalized_shape, int):
            self.normalized_shape: tuple[int, ...] = (normalized_shape,)
        else:
            self.normalized_shape = tuple(normalized_shape)

        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            # Scale (gamma) and shift (beta), shaped like the normalised dims.
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))  # gamma
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))  # beta
        else:
            # No affine transform: register both as None, the standard spelling.
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalise ``hidden_states`` and apply the affine transform.

        Args:
            hidden_states: Input whose trailing dimensions match
                ``normalized_shape``, e.g. ``[batch_size, ..., *normalized_shape]``.

        Returns:
            The normalised tensor, shaped like the input.
        """
        # 1. Which dimensions hold the statistics: the last len(normalized_shape)
        # of them. For (N, C, H, W) with normalized_shape=(H, W) that is (-2, -1).
        num_normalized_dims = len(self.normalized_shape)
        dims_to_normalize = tuple(range(hidden_states.ndim - num_normalized_dims, hidden_states.ndim))

        # 2. Mean and variance over those dims, keeping them for broadcasting.
        # variance uses unbiased=False, matching PyTorch's own implementation.
        mean = torch.mean(hidden_states, dim=dims_to_normalize, keepdim=True)
        # Equivalent shorthand: torch.var(..., unbiased=False). Computed from the
        # definition here so the formula in the class docstring is auditable.
        var = ((hidden_states - mean) ** 2).mean(dim=dims_to_normalize, keepdim=True)

        # 3. Normalise: (x - mean) / sqrt(var + eps)
        x_normalized = (hidden_states - mean) / torch.sqrt(var + self.eps)

        # 4. Affine transform: gamma * x_normalized + beta. Both parameters are
        # shaped like normalized_shape, so PyTorch broadcasts them over the input.
        if self.elementwise_affine:
            return self.weight * x_normalized + self.bias
        else:
            return x_normalized

    def extra_repr(self) -> str:
        # Keeps repr(module) close to the built-in nn.LayerNorm's.
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


# NumPy reference implementation, for reading the maths without a tensor graph.
# Simplified: it always normalises over the last axis (axis=-1).
def layer_norm_numpy(
    x: np.ndarray, gamma: np.ndarray | None = None, beta: np.ndarray | None = None, eps: float = 1e-5
) -> np.ndarray:
    """Layer-normalise ``x`` over its last axis, in NumPy.

    Deliberately minimal — it exists to show the core computation steps, so it
    fixes the normalised axis at ``-1`` instead of taking a shape.

    Args:
        x: Input array, e.g. shaped ``[batch_size, ..., feature_dim]``.
        gamma: Optional scale, shaped ``[feature_dim]``.
        beta: Optional shift, shaped ``[feature_dim]``.
        eps: Constant added to the variance to avoid dividing by zero.

    Returns:
        The normalised array, shaped like ``x``.
    """
    # 1. Mean over the last axis.
    mean = np.mean(x, axis=-1, keepdims=True)

    # 2. Variance over the last axis.
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)

    # 3. Normalise.
    x_normalized = (x - mean) / np.sqrt(var + eps)

    # 4. Affine transform.
    if gamma is not None and beta is not None:
        return gamma * x_normalized + beta
    else:
        return x_normalized
