"""Round-13 coverage audit: compat weight mapping, evaluation metrics and
multimodal preprocess/alignment boundaries.

Evidence for COMPAT-1/2, EVAL-1/2 and MM-1/2 in
``docs/verification/invariants.md``. All are bounded CPU checks (tested), not
proofs.

Run with::

    uv run --frozen pytest tests/verification/test_coverage_round13.py -q
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as functional

from llm.compat.weight_mapping import (
    convert_gguf_weights,
    expand_layer_mapping,
    get_weight_mapping,
)
from llm.evaluation.metrics.accuracy import AccuracyMetric, F1Metric
from llm.evaluation.metrics.perplexity import PerplexityMetric
from llm.multimodal.alignment import contrastive_loss
from llm.multimodal.preprocess import ImagePatchPreprocessor, patchify

pytestmark = pytest.mark.quick


# ---------------------------------------------------------------------------
# COMPAT-1: HF mapping expansion is injective and role-correct
# ---------------------------------------------------------------------------


def test_compat_1_hf_mapping_expansion_is_injective_and_covers_every_layer():
    """COMPAT-1: expanded HF mappings have unique values and full layer coverage.

    For every supported architecture and 1..4 layers: every ``{layer}``
    placeholder is expanded for every layer index, no placeholder remains, and
    no two HF names map to the same internal name (a collision would silently
    overwrite one weight). The Llama MLP role split is also pinned: HF
    ``gate_proj`` -> internal ``fc1`` (activated) and HF ``up_proj`` -> internal
    ``gate_proj`` (raw multiplier), not a name-for-name swap. Unknown/MoE
    architectures are rejected by ``get_weight_mapping`` rather than mapped
    through the dense Llama rules.
    """
    for architecture in ("llama", "mistral", "qwen", "qwen2"):
        base = get_weight_mapping(architecture)
        for num_layers in (1, 2, 4):
            expanded = expand_layer_mapping(base, num_layers)
            assert len(set(expanded.values())) == len(expanded), "mapping collision"
            assert all("{layer}" not in key and "{layer}" not in value for key, value in expanded.items())
            layer_keys = sum(1 for key in base if "{layer}" in key)
            assert len(expanded) == len(base) - layer_keys + layer_keys * num_layers

    llama = get_weight_mapping("llama")
    assert llama["model.layers.{layer}.mlp.gate_proj.weight"] == "transformer_blocks.{layer}.mlp.fc1.weight"
    assert llama["model.layers.{layer}.mlp.up_proj.weight"] == "transformer_blocks.{layer}.mlp.gate_proj.weight"
    assert (
        llama["model.layers.{layer}.self_attn.o_proj.weight"] == "transformer_blocks.{layer}.self_attn.out_proj.weight"
    )

    for unsupported in ("unknown", "mixtral"):
        with pytest.raises(KeyError, match="no weight mapping"):
            get_weight_mapping(unsupported)


# ---------------------------------------------------------------------------
# COMPAT-2: GGUF conversion reports every unmapped tensor
# ---------------------------------------------------------------------------


def test_compat_2_gguf_conversion_never_silently_drops_tensors():
    """COMPAT-2: known GGUF names map; every unknown name is returned.

    A known embedding and a per-layer ``blk.1.attn_q.weight`` map; an unknown
    tensor appears in the ``unmapped`` list (no silent drop). An empty dict
    returns ``({}, [])``; the layer placeholder expands for every requested
    layer.
    """
    converted, unmapped = convert_gguf_weights(
        {
            "token_embd.weight": torch.ones(2, 2),
            "blk.1.attn_q.weight": torch.ones(2, 2),
            "unknown.extra": torch.ones(1),
        },
        num_layers=2,
    )
    assert set(converted) == {
        "embedding_layer.token_embeddings.weight",
        "transformer_blocks.1.self_attn.q_proj.weight",
    }
    assert unmapped == ["unknown.extra"]

    empty, empty_unmapped = convert_gguf_weights({}, num_layers=2)
    assert empty == {}
    assert empty_unmapped == []

    two_layers, _ = convert_gguf_weights(
        {"blk.0.attn_k.weight": torch.ones(1), "blk.1.attn_k.weight": torch.ones(2)},
        num_layers=2,
    )
    assert set(two_layers) == {
        "transformer_blocks.0.self_attn.k_proj.weight",
        "transformer_blocks.1.self_attn.k_proj.weight",
    }


# ---------------------------------------------------------------------------
# EVAL-1: perplexity's empty/all-ignored/single-token contract
# ---------------------------------------------------------------------------


def test_eval_1_perplexity_undefined_cases_are_inf_not_nan():
    """EVAL-1: empty, all-ignored and single-token inputs report ``inf``.

    An empty list, a zero-size tensor, an all-``-100`` label tensor (no scored
    position) and ``seq == 1`` (no next-token shift) all return the documented
    ``inf``, never NaN. A normal batch reports a finite positive perplexity.
    """
    metric = PerplexityMetric()
    assert metric.compute([], []) == {"perplexity": float("inf")}
    assert metric.compute(torch.zeros(0, 3, 5), torch.zeros(0, 3, dtype=torch.long)) == {"perplexity": float("inf")}
    assert metric.compute(torch.randn(1, 2, 5), torch.full((1, 2), -100)) == {"perplexity": float("inf")}
    assert metric.compute(torch.randn(1, 1, 5), torch.tensor([[3]])) == {"perplexity": float("inf")}

    normal = metric.compute(torch.randn(2, 3, 5), torch.tensor([[1, 2, 3], [0, 1, 2]]))
    assert math.isfinite(normal["perplexity"])
    assert normal["perplexity"] > 0


# ---------------------------------------------------------------------------
# EVAL-2: classification metrics' empty/misaligned/tensor contract
# ---------------------------------------------------------------------------


def test_eval_2_classification_metrics_empty_and_misaligned_inputs():
    """EVAL-2: empty batches score 0.0; misalignment/tensors fail loud.

    Accuracy and F1 return 0.0 for empty inputs (no ZeroDivisionError/NaN),
    a length mismatch raises a metric-level ``ValueError`` naming the sizes,
    and a torch.Tensor passed to the label-comparing metrics raises
    ``TypeError`` instead of the ambiguous-boolean error.
    """
    assert AccuracyMetric().compute([], []) == {"accuracy": 0.0}
    assert AccuracyMetric().compute([1, 2, 3], [1, 0, 3]) == {"accuracy": pytest.approx(2 / 3)}
    assert F1Metric().compute([], []) == {"f1": 0.0}

    with pytest.raises(ValueError, match="one reference per prediction"):
        AccuracyMetric().compute([1], [1, 2])
    with pytest.raises(TypeError, match=r"not a torch\.Tensor"):
        AccuracyMetric().compute(torch.tensor([1]), torch.tensor([1]))
    with pytest.raises(TypeError, match=r"not a torch\.Tensor"):
        F1Metric().compute(torch.tensor([1]), torch.tensor([1]))


# ---------------------------------------------------------------------------
# MM-1: patchify tiling / empty batch / divisibility
# ---------------------------------------------------------------------------


def test_mm_1_patchify_tiles_exactly_and_validates_shapes():
    """MM-1: patches equal a manual tiling reference; invalid shapes fail.

    For a ``[B, C, H, W]`` image with ``H, W`` divisible by ``p``, ``patchify``
    returns ``[B, (H/p)*(W/p), C*p*p]`` whose entries match an explicit
    ``reshape/permute`` reference, and an empty batch stays empty. A
    non-divisible image or non-positive patch size raises; the preprocessor
    rejects a forward image with more patches than positional slots.
    """
    image = torch.arange(2 * 2 * 4 * 6, dtype=torch.float32).reshape(2, 2, 4, 6)
    patches = patchify(image, patch_size=2)
    assert patches.shape == (2, 6, 8)

    expected = image.reshape(2, 2, 2, 2, 3, 2).permute(0, 2, 4, 1, 3, 5).reshape(2, 6, 8)
    assert torch.equal(patches, expected)

    empty = patchify(torch.zeros(0, 3, 4, 4), patch_size=2)
    assert empty.shape == (0, 4, 12)

    with pytest.raises(ValueError, match="patch_size must be >= 1"):
        patchify(image, patch_size=0)
    with pytest.raises(ValueError, match="not divisible"):
        patchify(torch.zeros(1, 3, 5, 4), patch_size=2)

    preprocessor = ImagePatchPreprocessor(in_channels=3, patch_size=2, embed_dim=4, image_h=4, image_w=4)
    with pytest.raises(ValueError, match="positional embedding"):
        preprocessor(torch.zeros(1, 3, 8, 8))


# ---------------------------------------------------------------------------
# MM-2: contrastive loss shape/reference and empty-batch precondition
# ---------------------------------------------------------------------------


def test_mm_2_contrastive_loss_matches_symmetric_ce_and_checks_square():
    """MM-2: non-empty contrastive loss equals the two-direction CE reference.

    For ``B=3`` the output equals ``(CE(logits, arange) +
    CE(logits.T, arange)) / 2``; ``B=1`` is exactly 0; the sigmoid variant is
    finite; non-square input raises. An empty batch (``[0, 0]``) is NOT a valid
    training batch and returns NaN — pinned as a precondition here and recorded
    in LIMIT-MM-1, not as a supported invariant.
    """
    torch.manual_seed(7)
    for batch in (1, 3):
        logits = torch.randn(batch, batch)
        labels = torch.arange(batch)
        expected = (functional.cross_entropy(logits, labels) + functional.cross_entropy(logits.t(), labels)) / 2
        assert torch.allclose(contrastive_loss(logits), expected)
    assert contrastive_loss(torch.zeros(1, 1)) == 0
    assert torch.isfinite(contrastive_loss(torch.randn(2, 2), sigmoid=True))

    with pytest.raises(ValueError, match="square"):
        contrastive_loss(torch.randn(2, 3))

    empty = contrastive_loss(torch.empty(0, 0))
    assert torch.isnan(empty), "empty batch is a documented precondition (LIMIT-MM-1)"
