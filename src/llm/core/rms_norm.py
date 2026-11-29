import numpy as np
import torch
import torch.nn as nn

from llm.utils.common import make_factory_kwargs


class RMSNorm(nn.Module):
    """Root Mean Square Normalization (RMSNorm).

    A simplified LayerNorm: it normalises by the root mean square of the
    activations without centring them (no mean subtraction), so it needs only
    a learnable scale (gamma) and no learnable bias (beta).

    Reference: Zhang & Sennrich, "Root mean square layer normalization",
    NeurIPS 32 (2019). https://arxiv.org/abs/1910.07467

    For a feature vector x over the normalised dimensions H:

        RMS(x) = sqrt((1/H) * sum(x_i^2) + eps)
        x_normalized = x / RMS(x)
        output = gamma * x_normalized

    Args:
        normalized_shape: Trailing-dimension shape over which to normalise,
            interpreted exactly as in :class:`LayerNorm`.
        eps: Small constant inside the square root, so a zero activation
            vector does not divide by zero. Defaults to 1e-6, the value the
            RMSNorm literature uses.
        elementwise_affine: When True, register learnable ``gamma`` (weight,
            initialised to 1) shaped like ``normalized_shape``. RMSNorm has no
            bias term. Defaults to True.
        device: Device for the scale parameter; ``None`` / ``"auto"`` resolves
            through :func:`llm.utils.common.resolve_device`.
        dtype: Dtype for the scale parameter.
    """

    def __init__(
        self,
        normalized_shape: int | list[int] | tuple[int, ...],
        eps: float = 1e-6,  # the RMSNorm literature's usual eps
        elementwise_affine: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        # Normalise every accepted spelling to a tuple.
        if isinstance(normalized_shape, int):
            self.normalized_shape: tuple[int, ...] = (normalized_shape,)
        else:
            self.normalized_shape = tuple(normalized_shape)

        self.eps = eps
        self.elementwise_affine = elementwise_affine

        factory_kwargs = make_factory_kwargs(device, dtype)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape, **factory_kwargs))  # gamma
        else:
            # No affine transform: register the scale as None, the standard spelling.
            self.register_parameter("weight", None)

        # RMSNorm has no bias (beta), by construction.

    def _compute_rms(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Root mean square over the normalised dimensions, in fp32."""
        # The normalised dimensions are the last len(normalized_shape) of them.
        num_normalized_dims = len(self.normalized_shape)
        dims_to_normalize = tuple(range(hidden_states.ndim - num_normalized_dims, hidden_states.ndim))

        # mean(x^2), i.e. the variance without the centring step.
        #
        # ``x.pow(2)`` in the host dtype overflows past |x| > ~256 for fp16
        # (max 65504), and the effective bf16 range is lower still — the
        # mean-square then goes inf and the layer collapses to all-zeros.
        # Accumulate in fp32 (standard RMSNorm practice) and keep the RMS in
        # fp32: the subsequent ``hidden_states / rms`` division upcasts the
        # numerator anyway, so fp32 RMS is both correct and free.
        mean_square = torch.mean(hidden_states.float().pow(2), dim=dims_to_normalize, keepdim=True)

        # RMS: sqrt(mean(x^2) + eps)
        rms = torch.sqrt(mean_square + self.eps)
        return rms

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalise ``hidden_states`` and apply the learned scale.

        Args:
            hidden_states: Input whose trailing dimensions match
                ``normalized_shape``, e.g. ``[batch_size, ..., *normalized_shape]``.

        Returns:
            The normalised tensor, shaped like the input.
        """
        # 1. Root mean square.
        rms = self._compute_rms(hidden_states)

        # 2. Normalise: x / RMS(x)
        x_normalized = hidden_states / rms

        # 3. Apply the scale (gamma) when the module has one.
        if self.elementwise_affine:
            return self.weight * x_normalized
        else:
            return x_normalized

    def extra_repr(self) -> str:
        # Keeps repr(module) close to the built-in nn.LayerNorm's.
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


# NumPy reference implementation, for reading the maths without a tensor graph.
# Simplified: it always normalises over the last axis (axis=-1) and has no bias.
def rms_norm_numpy(x: np.ndarray, gamma: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """RMS-normalise ``x`` over its last axis, in NumPy.

    Deliberately minimal — it exists to show the core computation steps, so it
    fixes the normalised axis at ``-1`` instead of taking a shape. No bias term.

    Args:
        x: Input array, e.g. shaped ``[batch_size, ..., feature_dim]``.
        gamma: Optional scale, shaped ``[feature_dim]``.
        eps: Constant added inside the square root to avoid dividing by zero.

    Returns:
        The normalised array, shaped like ``x``.
    """
    # 1. Mean square over the last axis.
    mean_square = np.mean(np.square(x), axis=-1, keepdims=True)

    # 2. Root mean square.
    rms = np.sqrt(mean_square + eps)

    # 3. Normalise.
    x_normalized = x / rms

    # 4. Apply the scale.
    if gamma is not None:
        return gamma * x_normalized
    else:
        return x_normalized
