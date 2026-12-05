"""Discrete image tokenizer: continuous image tokens -> vocabulary ids.

``preprocess.py`` produces *continuous* image tokens (``[B, N, embed_dim]``).
A multimodal backbone that shares one vocab with text needs *discrete* ones, so
this module adds the missing quantization step: a vector-quantization codebook
that maps every image token to the index of its nearest codebook entry
(VQ-VAE, van den Oord et al. 2017), plus the decode path back to embeddings.

What this is and is not:

* It is a **tokenizer** in the sense that matters for a multimodal vocabulary:
  it defines a finite set of image tokens (``codebook_size`` of them), assigns
  an integer id to each, and can turn ids back into the embeddings the model
  consumes. Those ids can be offset past a text vocabulary to share one id
  space (:meth:`DiscreteImageTokenizer.to_vocabulary_ids`).
* It is **not** trained here — there is no encoder/decoder network or
  reconstruction loss. The codebook is initialized (k-means on a sample, or a
  seeded normal) and optionally updated by
  :meth:`DiscreteImageTokenizer.update_codebook`. A learned VQ-VAE is a
  follow-up, exactly as the pre-training data pipeline is in 12.1.

Design notes:

* The nearest-neighbour search is exact and in float64 for the distance
  computation: comparing squared distances in the input dtype overflows/
  saturates for large ``embed_dim`` (a 768-dim token at float16 exceeds the
  5.9e4 limit of float16 squared sums), which silently picks the wrong code.
* ``straight_through`` detaches the quantization the way VQ-VAE's estimator
  does, so gradients flow to the encoder while the forward value stays the
  nearest codebook entry.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["DiscreteImageTokenizer", "quantize_nearest"]


def _random_index(upper: int, generator: torch.Generator) -> int:
    """A reproducible index in ``[0, upper)``.

    Wrapped so the ``.item()`` result is narrowed to ``int`` at one place: the
    tensor ``__getitem__`` overloads do not accept the float type ty infers from
    an unannotated ``.item()``, and an index is an int by construction here.
    """
    return int(torch.randint(0, upper, (1,), generator=generator).item())


def quantize_nearest(tokens: Tensor, codebook: Tensor) -> tuple[Tensor, Tensor]:
    """Assign each token to its nearest codebook entry.

    Args:
        tokens: ``[..., embed_dim]`` continuous tokens.
        codebook: ``[codebook_size, embed_dim]`` code vectors.

    Returns:
        ``(indices, distances)`` of shape ``(...)`` — the argmin per token and
        the squared distance to it.

    The distance is computed in float64 on purpose. A squared L2 distance is a
    sum of ``embed_dim`` squared terms; at ``embed_dim=768`` with float16
    (max 65504) or even float32 for wide tokens, that sum loses the small
    differences between neighbouring codes and the argmin becomes arbitrary.
    """
    if tokens.shape[-1] != codebook.shape[-1]:
        raise ValueError(
            f"tokens have dim {tokens.shape[-1]} but the codebook has {codebook.shape[-1]}; they must match"
        )
    flat = tokens.reshape(-1, tokens.shape[-1]).double()
    codes = codebook.double()
    # ||a - b||^2 = ||a||^2 - 2 a·b + ||b||^2, expanded so the search is one GEMM.
    distances = flat.pow(2).sum(dim=1, keepdim=True) - 2.0 * (flat @ codes.t()) + codes.pow(2).sum(dim=1).unsqueeze(0)
    # Floating-point error can make an identical vector's distance very slightly
    # negative; clamp so the reported number is a real squared distance.
    distances = distances.clamp_min(0.0)
    best = distances.argmin(dim=1)
    chosen = distances.gather(1, best.unsqueeze(1)).squeeze(1)
    return best.reshape(tokens.shape[:-1]), chosen.reshape(tokens.shape[:-1]).to(tokens.dtype)


class DiscreteImageTokenizer(nn.Module):
    """Map continuous image tokens to vocabulary ids and back.

    Args:
        codebook_size: Number of discrete image tokens — the size of the image
            vocabulary this tokenizer contributes.
        embed_dim: Token embedding dimension; must match the codebook width.
        vocabulary_offset: Added to every id by
            :meth:`to_vocabulary_ids` so image tokens can live in one id space
            with a text vocabulary. Defaults to 0.
        straight_through: Apply VQ-VAE's straight-through estimator in
            :meth:`forward` (gradients pass through the quantization). Set False
            to get a hard, non-differentiable quantization.

    Attributes:
        codebook: ``[codebook_size, embed_dim]`` registered as a parameter so it
            can be trained, saved and loaded with the tokenizer.
    """

    def __init__(
        self,
        *,
        codebook_size: int,
        embed_dim: int,
        vocabulary_offset: int = 0,
        straight_through: bool = True,
    ) -> None:
        super().__init__()
        if codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive, got {codebook_size}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        if vocabulary_offset < 0:
            raise ValueError(f"vocabulary_offset must be non-negative, got {vocabulary_offset}")

        self.codebook_size = codebook_size
        self.embed_dim = embed_dim
        self.vocabulary_offset = vocabulary_offset
        self.straight_through = straight_through
        self.codebook = nn.Parameter(torch.empty(codebook_size, embed_dim))
        nn.init.normal_(self.codebook, std=1.0 / math.sqrt(embed_dim))

    # --- encode / decode ---------------------------------------------------

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Quantize ``[..., embed_dim]`` tokens.

        Returns:
            ``(quantized, indices)``: the nearest codebook vectors with the
            input's shape (differentiable through ``tokens`` when
            ``straight_through``), and the ``(...)`` integer ids.
        """
        indices, _ = quantize_nearest(tokens, self.codebook)
        quantized = self.codebook[indices]
        if self.straight_through:
            # Forward value = the codebook entry; gradient = d/d tokens.
            quantized = tokens + (quantized - tokens).detach()
        return quantized, indices

    def encode(self, tokens: Tensor) -> Tensor:
        """``[..., embed_dim]`` -> ``(...)`` codebook indices."""
        indices, _ = quantize_nearest(tokens, self.codebook)
        return indices

    def decode(self, indices: Tensor) -> Tensor:
        """``(...)`` codebook indices -> ``(..., embed_dim)`` embeddings."""
        if indices.numel() and (indices.min() < 0 or indices.max() >= self.codebook_size):
            raise ValueError(
                f"codebook indices must be in [0, {self.codebook_size}), "
                f"got [{int(indices.min())}, {int(indices.max())}]"
            )
        return self.codebook[indices.long()]

    def to_vocabulary_ids(self, indices: Tensor) -> Tensor:
        """Shift codebook indices into the shared vocabulary's id space."""
        return indices + self.vocabulary_offset

    def from_vocabulary_ids(self, ids: Tensor) -> Tensor:
        """Inverse of :meth:`to_vocabulary_ids`."""
        lowered = ids - self.vocabulary_offset
        if lowered.numel() and (lowered.min() < 0 or lowered.max() >= self.codebook_size):
            raise ValueError(
                f"vocabulary ids must be in [{self.vocabulary_offset}, "
                f"{self.vocabulary_offset + self.codebook_size}), got "
                f"[{int(ids.min())}, {int(ids.max())}]"
            )
        return lowered

    # --- codebook construction / updates ------------------------------------

    @torch.no_grad()
    def initialize_with_kmeans(self, tokens: Tensor, *, iterations: int = 20, seed: int = 0) -> None:
        """Seed the codebook with k-means over a sample of real tokens.

        An empty codebook entry never gets selected, so it stays at its random
        init and wastes vocabulary space; seeding from data (the usual VQ-VAE
        initialization) avoids that. Falls back to k-means++-style seeding when
        fewer distinct tokens than codes are supplied.

        Args:
            tokens: ``[N, embed_dim]`` or ``[..., embed_dim]`` sample of tokens
                produced by the encoder this tokenizer will quantize.
            iterations: Lloyd iterations to run.
            seed: Seed for the initial pick, so the result is reproducible.
        """
        sample = tokens.reshape(-1, tokens.shape[-1]).double()
        if sample.shape[0] == 0:
            raise ValueError("cannot initialize a codebook from an empty token sample")
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # k-means++ seeding: first centre at random, then pick each subsequent
        # one with probability proportional to its squared distance from the
        # nearest chosen centre. Plain random init leaves duplicate centres on
        # clustered data, which k-means then cannot separate.
        centres = [sample[_random_index(sample.shape[0], generator)]]
        for _ in range(1, self.codebook_size):
            stacked = torch.stack(centres)
            d = ((sample.unsqueeze(1) - stacked.unsqueeze(0)).pow(2).sum(dim=-1)).min(dim=1).values
            total = d.sum()
            if total <= 0:
                # Fewer distinct points than codes: repeat an existing centre.
                centres.append(sample[_random_index(sample.shape[0], generator)])
                continue
            pick = int(torch.multinomial((d / total).clamp_min(0.0), 1, generator=generator).item())
            centres.append(sample[pick])
        centre_matrix = torch.stack(centres)

        for _ in range(iterations):
            assignment = torch.cdist(sample, centre_matrix).argmin(dim=1)
            for index in range(self.codebook_size):
                members = sample[assignment == index]
                if members.shape[0] > 0:
                    centre_matrix[index] = members.mean(dim=0)

        self.codebook.copy_(centre_matrix.to(self.codebook.dtype).to(self.codebook.device))

    @torch.no_grad()
    def update_codebook(self, tokens: Tensor) -> dict[str, float]:
        """Re-estimate the codebook from a batch, returning per-batch diagnostics.

        One Lloyd step over ``tokens``, plus the two numbers a VQ user actually
        watches: the mean quantization error (how far tokens sit from their
        code) and how many codes the batch used. A codebook whose usage covers
        only a small fraction of its entries has collapsed.

        Args:
            tokens: ``[..., embed_dim]`` tokens to learn from.

        Returns:
            ``{"quantization_error": float, "usage_fraction": float,
            "perplexity": float}``. ``perplexity`` is the exponentiated
            entropy of the usage distribution — the standard VQ-VAE collapse
            metric: equal use of all ``K`` codes gives ``K``, one code used
            exclusively gives ``1``.
        """
        sample = tokens.reshape(-1, tokens.shape[-1])
        if sample.shape[0] == 0:
            raise ValueError("cannot update a codebook from an empty token batch")
        indices, distances = quantize_nearest(sample, self.codebook)

        counts = torch.bincount(indices.long(), minlength=self.codebook_size).to(sample.device)
        updated = self.codebook.clone()
        for index in torch.nonzero(counts, as_tuple=False).flatten():
            members = sample[indices == index]
            updated[index] = members.mean(dim=0)
        self.codebook.copy_(updated)

        probabilities = counts.double() / counts.sum()
        nonzero = probabilities[probabilities > 0]
        perplexity = float(torch.exp(-(nonzero * nonzero.log()).sum()))
        return {
            "quantization_error": float(distances.mean()),
            "usage_fraction": float((counts > 0).double().mean()),
            "perplexity": perplexity,
        }
