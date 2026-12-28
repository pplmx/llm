"""
LoRA (Low-Rank Adaptation) Module.

Implements parameter-efficient fine-tuning by adding trainable low-rank
matrices to frozen linear layers.

Reference: https://arxiv.org/abs/2106.09685
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn

from llm.core.peft.types import reject_blank_target_patterns
from llm.utils.common import init_lora_weights


class LoRALinear(nn.Module):
    """
    LoRA-adapted linear layer.

    Wraps a frozen nn.Linear and adds trainable low-rank matrices A and B.
    Output: base_output + (input @ A) @ B * scaling

    _original_scaling: Snapshot of ``scaling``, set by
        :func:`disable_lora`, cleared by :func:`enable_lora`.

    Args:
        base_layer: The original nn.Linear layer to adapt (will be frozen)
        rank: Rank of the low-rank matrices (default: 8)
        alpha: Scaling factor (default: 16.0)
        dropout: Dropout probability for LoRA path (default: 0.0)
    """

    _original_scaling: float | None
    # Set only by ``merge_weights`` (and read/cleared by ``unmerge_weights``);
    # declared here so static analysis sees a float, not an inferred union.
    _merged_scaling: float | None = None

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        # LoRA matrices (same device/dtype as base)
        self.lora_A = nn.Parameter(torch.empty(in_features, rank, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.empty(rank, out_features, device=device, dtype=dtype))

        # Dropout for regularization
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Initialize
        self._init_lora_weights()

        # Freeze base layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

    def _init_lora_weights(self) -> None:
        """Initialize LoRA weights: A with Kaiming, B with zeros."""
        init_lora_weights(self.lora_A, self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: frozen base + LoRA adaptation."""
        base_output = self.base_layer(x)
        lora_output = self.lora_dropout(x) @ self.lora_A @ self.lora_B
        return base_output + lora_output * self.scaling

    def merge_weights(self) -> None:
        """Merge LoRA weights into the base layer for efficient inference.

        Folds ``ΔW · scaling`` into ``base_layer.weight`` and then
        disables the adapter path (``scaling`` → 0) so that
        :meth:`forward` continues to produce the **same** output as
        before merging — the wrapper becomes a pure pass-through to the
        already-merged base.  Without disabling the path the adapter
        would be double-counted on every forward (a roughly 2x-strength
        model at serve time).

        :meth:`unmerge_weights` restores both the original base weight
        and this scaling snapshot.

        Idempotent: a second call while already merged is a no-op. Re-running
        the fold would re-store ``_merged_scaling = self.scaling`` where
        ``scaling`` is already 0 (post first merge), so the re-fold no-ops
        AND the snapshot becomes 0 — the later ``unmerge_weights`` then
        restores scaling=0 and leaves the base permanently folded at 2x
        adapter strength.
        """
        if self._merged_scaling is not None:
            return
        if getattr(self, "_original_scaling", None) is not None:
            # A disabled adapter contributes nothing, so there is no active
            # delta to fold. Treat merge as a no-op and keep the disable
            # snapshot intact for a later enable.
            return
        with torch.no_grad():
            self._merged_scaling = self.scaling
            delta_w = (self.lora_A @ self.lora_B) * self.scaling
            self.base_layer.weight.add_(delta_w.T)
            self.scaling = 0.0

    def unmerge_weights(self) -> None:
        """Unmerge LoRA weights from the base layer.

        Restores the pre-merge base weight and re-enables the adapter
        path.  No-op if :meth:`merge_weights` was never called.
        """
        with torch.no_grad():
            merged_scaling = self._merged_scaling
            if merged_scaling is None:
                return
            delta_w = (self.lora_A @ self.lora_B) * merged_scaling
            self.base_layer.weight.sub_(delta_w.T)
            self.scaling = merged_scaling
            self._merged_scaling = None

    @property
    def trainable_parameters(self) -> int:
        """Number of trainable LoRA parameters."""
        return self.lora_A.numel() + self.lora_B.numel()

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}"


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: list[str] | None = None,
) -> nn.Module:
    """
    Apply LoRA to specified linear layers in a model.

    Args:
        model: The model to adapt
        rank: LoRA rank
        alpha: LoRA alpha (scaling = alpha / rank)
        dropout: Dropout probability for LoRA path
        target_modules: List of module name patterns to target.
                        If None, targets all nn.Linear layers.

    Returns:
        The model with LoRA applied (modified in-place), or the new
        ``LoRALinear`` wrapper when ``model`` itself is the targeted layer.
    """
    if target_modules is None:
        target_modules = []
    reject_blank_target_patterns(target_modules, "LoRA")

    def should_apply(name: str) -> bool:
        if not target_modules:
            return True
        return any(pattern in name for pattern in target_modules)

    # Collect modules to replace
    replacements = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and should_apply(name):
            replacements.append((name, module))

    # Apply replacements
    result: nn.Module = model
    for name, module in replacements:
        lora_layer = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        if not name:
            # The root module has no parent to hold the replacement; return
            # the wrapper instead of nesting it under an empty attribute name.
            result = lora_layer
            continue

        # Navigate to parent and replace
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], lora_layer)

    return result


def merge_lora(model: nn.Module) -> nn.Module:
    """
    Merge all LoRA weights into base layers for efficient inference.

    Args:
        model: Model with LoRA layers

    Returns:
        The model with merged weights (modified in-place)
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge_weights()
    return model


def unmerge_lora(model: nn.Module) -> nn.Module:
    """
    Unmerge all LoRA weights from base layers.

    Args:
        model: Model with merged LoRA layers

    Returns:
        The model with unmerged weights (modified in-place)
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge_weights()
    return model


def get_lora_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """
    Get only LoRA parameters for optimizer.

    Args:
        model: Model with LoRA layers

    Yields:
        LoRA parameters (lora_A and lora_B)
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module.lora_A
            yield module.lora_B


def count_lora_parameters(model: nn.Module) -> tuple[int, int]:
    """
    Count trainable and total parameters in a model with LoRA.

    Args:
        model: Model with LoRA layers

    Returns:
        Tuple of (trainable_params, total_params)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def disable_lora(model: nn.Module) -> None:
    """Disable LoRA by setting scaling to 0.

    Records the scaling to restore in ``_original_scaling``. Two guards:

    * A MERGED layer is already a pure pass-through (``merge_weights`` folded the
      delta into the base and set ``scaling = 0``). Recording that 0 would make
      a later ``enable_lora`` restore 0 — the adapter would be gone for good.
      Such a layer keeps its merge snapshot and is left alone: disabling an
      already-inert adapter is a no-op.
    * Already-disabled layers keep their first snapshot. Re-recording would
      store 0 over the real value, so ``disable`` twice then ``enable`` would
      lose the adapter.
    """
    for module in model.modules():
        if not isinstance(module, LoRALinear):
            continue
        if module._merged_scaling is not None:
            continue  # merged: the adapter is already inert, keep the snapshot
        if getattr(module, "_original_scaling", None) is not None:
            continue  # already disabled: keep the first snapshot
        module._original_scaling = module.scaling
        module.scaling = 0.0


def enable_lora(model: nn.Module) -> None:
    """Re-enable LoRA after disabling."""
    for module in model.modules():
        if not isinstance(module, LoRALinear):
            continue
        if module._merged_scaling is not None:
            continue  # merged: enable must not reactivate the adapter path
        orig = getattr(module, "_original_scaling", None)
        if orig is None:
            continue
        module.scaling = orig
        module._original_scaling = None
