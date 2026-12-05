"""Tests for the discrete image tokenizer (ROADMAP 12.3: multimodal tokenizer).

The tokenizer's job is to define a finite image vocabulary and assign ids. What
can go wrong is not visible from a round trip alone (encode then decode always
agrees with itself), so these tests check the properties against independent
references:

* nearest-neighbour assignment against brute-force distances;
* k-means initialization covering the vocabulary instead of leaving codes dead;
* the collapse metrics (usage fraction, perplexity) having their documented
  bounds at both extremes;
* dtype behaviour: the distance search must not lose the argmin to float16
  overflow, which a same-dtype check would never reveal.
"""

from __future__ import annotations

import pytest
import torch

from llm.multimodal.tokenizer import DiscreteImageTokenizer, quantize_nearest

pytestmark = pytest.mark.quick


# --- nearest-neighbour assignment ------------------------------------------


def test_assignment_matches_a_brute_force_reference():
    """The GEMM-expanded distance must agree with explicit per-code differences.

    The implementation computes ``||a||² - 2a·b + ||b||²`` for speed; the
    reference subtracts every code from every token directly. An error in the
    expansion (a sign, a missing ``||b||²``, a transposed product) picks a
    different code while still producing plausible-looking ids.
    """
    torch.manual_seed(0)
    codebook = torch.randn(16, 8, dtype=torch.float64)
    tokens = torch.randn(37, 8, dtype=torch.float64)

    indices, distances = quantize_nearest(tokens, codebook)

    reference = ((tokens.unsqueeze(1) - codebook.unsqueeze(0)) ** 2).sum(dim=-1)
    assert torch.equal(indices, reference.argmin(dim=1))
    expected_distance = reference.gather(1, indices.unsqueeze(1)).squeeze(1)
    assert torch.allclose(distances.double(), expected_distance, atol=1e-9)


def test_a_token_equal_to_a_code_is_assigned_to_it_with_zero_distance():
    codebook = torch.eye(4, dtype=torch.float64)
    indices, distances = quantize_nearest(codebook.clone(), codebook)

    assert indices.tolist() == [0, 1, 2, 3]
    assert torch.allclose(distances.double(), torch.zeros(4, dtype=torch.float64))


def test_mismatched_dimensions_are_refused():
    with pytest.raises(ValueError, match="must match"):
        quantize_nearest(torch.zeros(3, 5), torch.zeros(4, 6))


def test_the_search_survives_a_dtype_whose_squares_would_overflow():
    """float16 squares overflow at 65504; the sum for a 768-dim token is far past it.

    Computing the squared distance in the token's own dtype saturates to ``inf``
    for every code, so ``argmin`` returns index 0 regardless of the data — a
    silent, data-independent answer. The implementation searches in float64.
    """
    embed_dim = 768
    torch.manual_seed(0)
    codebook = torch.randn(8, embed_dim, dtype=torch.float16)
    tokens = torch.randn(3, embed_dim, dtype=torch.float16)

    indices, _ = quantize_nearest(tokens, codebook)

    # The same search in float64 is the ground truth.
    reference = ((tokens.double().unsqueeze(1) - codebook.double().unsqueeze(0)) ** 2).sum(dim=-1)
    assert indices.tolist() == reference.argmin(dim=1).tolist()


# --- encode / decode -------------------------------------------------------


def test_encode_decode_round_trips_through_the_codebook():
    torch.manual_seed(0)
    tokenizer = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    tokens = torch.randn(2, 5, 4)

    quantized, indices = tokenizer(tokens)

    assert indices.shape == (2, 5)
    assert quantized.shape == tokens.shape
    # ``forward`` returns the straight-through tensor, which is numerically
    # the codebook entry but carries a grad_fn; compare values.
    assert torch.allclose(tokenizer.decode(indices).detach(), quantized.detach())
    assert torch.equal(tokenizer.encode(tokens), indices)


def test_quantization_is_idempotent_on_its_own_output():
    """Re-quantizing a quantized token must not move it to another code."""
    torch.manual_seed(0)
    tokenizer = DiscreteImageTokenizer(codebook_size=16, embed_dim=6)
    tokens = torch.randn(20, 6)

    quantized, first = tokenizer(tokens)
    second = tokenizer.encode(quantized)

    assert torch.equal(first, second)


def test_vocabulary_ids_shift_into_a_shared_space():
    tokenizer = DiscreteImageTokenizer(codebook_size=8, embed_dim=4, vocabulary_offset=100)
    indices = torch.tensor([[0, 7], [3, 5]])

    shifted = tokenizer.to_vocabulary_ids(indices)

    assert int(shifted.min()) >= 100
    assert int(shifted.max()) < 108
    assert torch.equal(tokenizer.from_vocabulary_ids(shifted), indices)


def test_out_of_range_ids_are_refused_in_both_directions():
    tokenizer = DiscreteImageTokenizer(codebook_size=4, embed_dim=2, vocabulary_offset=10)

    with pytest.raises(ValueError, match=r"must be in \[0, 4\)"):
        tokenizer.decode(torch.tensor([0, 4]))

    with pytest.raises(ValueError, match=r"must be in \[10, 14\)"):
        tokenizer.from_vocabulary_ids(torch.tensor([9, 14]))


def test_straight_through_passes_gradient_to_the_encoder_output():
    """VQ-VAE's estimator: forward is the code vector, gradient is the identity."""
    tokenizer = DiscreteImageTokenizer(codebook_size=4, embed_dim=3)
    tokens = torch.randn(2, 3, requires_grad=True)

    quantized, _ = tokenizer(tokens)
    quantized.sum().backward()

    assert tokens.grad is not None
    # d(sum(quantized))/d(tokens) == 1 with the straight-through estimator: the
    # forward value came from the codebook, so an ordinary backward would give 0.
    assert torch.allclose(tokens.grad, torch.ones_like(tokens))


def test_quantization_is_not_differentiable_when_straight_through_is_off():
    tokenizer = DiscreteImageTokenizer(codebook_size=4, embed_dim=3, straight_through=False)
    tokens = torch.randn(2, 3, requires_grad=True)

    quantized, _ = tokenizer(tokens)
    quantized.sum().backward()

    assert tokens.grad is None or torch.allclose(tokens.grad, torch.zeros_like(tokens))


# --- codebook construction -------------------------------------------------


def test_kmeans_initialization_uses_the_whole_vocabulary_on_clustered_data():
    """Random init leaves codes dead on clustered data; k-means does not.

    This is the reason the method exists: an unselected code stays at its random
    init and contributes nothing, so the vocabulary is smaller than advertised.
    """
    torch.manual_seed(0)
    tokenizer = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    clustered = torch.randn(200, 4) * 0.1 + torch.tensor([5.0, 2.0, -3.0, 0.5])

    tokenizer.initialize_with_kmeans(clustered, iterations=15)

    stats = tokenizer.update_codebook(clustered)
    assert stats["usage_fraction"] == 1.0, f"only {stats['usage_fraction']:.0%} of the codes are reachable"


def test_kmeans_initialization_is_deterministic_for_a_seed():
    """Same seed -> same codebook; different seed -> a different one.

    Both halves matter. Without the second, an implementation that ignored the
    seed entirely (or used the global RNG) would still pass: k-means converges
    to a similar arrangement from any initialization on well-separated data, so
    "same seed gives the same result" alone does not prove the seed is used.
    """
    torch.manual_seed(0)
    sample = torch.randn(100, 4)
    first = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    second = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    other = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)

    first.initialize_with_kmeans(sample, seed=7)
    second.initialize_with_kmeans(sample, seed=7)
    other.initialize_with_kmeans(sample, seed=99)

    assert torch.allclose(first.codebook, second.codebook)
    assert not torch.allclose(first.codebook, other.codebook), "the seed did not affect the result"


def test_kmeans_initialization_handles_fewer_distinct_points_than_codes():
    """Not enough distinct points to fill the vocabulary must not raise."""
    tokenizer = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    sample = torch.zeros(3, 4)  # three identical points, eight codes

    tokenizer.initialize_with_kmeans(sample, iterations=5)

    assert bool(torch.isfinite(tokenizer.codebook).all())


def test_an_empty_sample_is_refused():
    tokenizer = DiscreteImageTokenizer(codebook_size=4, embed_dim=2)

    with pytest.raises(ValueError, match="empty token sample"):
        tokenizer.initialize_with_kmeans(torch.zeros(0, 2))

    with pytest.raises(ValueError, match="empty token batch"):
        tokenizer.update_codebook(torch.zeros(0, 2))


# --- collapse metrics ------------------------------------------------------


def test_usage_and_perplexity_hit_their_bounds_at_both_extremes():
    """Perplexity is ``exp(entropy)``: ``K`` for uniform use, ``1`` for one code."""
    uniform = DiscreteImageTokenizer(codebook_size=4, embed_dim=2)
    # Place the codebook on a line so four distinct tokens map one-to-one.
    with torch.no_grad():
        uniform.codebook.copy_(torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]))
    spread = torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]] * 5)
    stats = uniform.update_codebook(spread)

    assert stats["usage_fraction"] == 1.0
    assert stats["perplexity"] == pytest.approx(4.0, abs=1e-6)

    collapsed = DiscreteImageTokenizer(codebook_size=4, embed_dim=2)
    with torch.no_grad():
        collapsed.codebook.copy_(torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]))
    # Every token lands on the first code.
    one_cluster = torch.zeros(20, 2)
    stats = collapsed.update_codebook(one_cluster)

    assert stats["usage_fraction"] == pytest.approx(0.25)
    assert stats["perplexity"] == pytest.approx(1.0, abs=1e-6)


def test_quantization_error_is_zero_when_tokens_sit_on_codes():
    tokenizer = DiscreteImageTokenizer(codebook_size=4, embed_dim=2)
    with torch.no_grad():
        tokenizer.codebook.copy_(torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))

    stats = tokenizer.update_codebook(tokenizer.codebook.detach().clone())

    assert stats["quantization_error"] == pytest.approx(0.0, abs=1e-9)


def test_update_codebook_only_moves_used_codes():
    """An unused code must keep its value — moving it would be inventing data."""
    tokenizer = DiscreteImageTokenizer(codebook_size=4, embed_dim=2)
    with torch.no_grad():
        tokenizer.codebook.copy_(torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]))
    untouched = tokenizer.codebook[3].clone()

    tokenizer.update_codebook(torch.tensor([[0.0, 0.0], [0.5, 0.0]]))

    assert torch.allclose(tokenizer.codebook[3], untouched)


# --- construction guards ---------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"codebook_size": 0, "embed_dim": 4}, "codebook_size"),
        ({"codebook_size": -1, "embed_dim": 4}, "codebook_size"),
        ({"codebook_size": 4, "embed_dim": 0}, "embed_dim"),
        ({"codebook_size": 4, "embed_dim": 4, "vocabulary_offset": -1}, "vocabulary_offset"),
    ],
)
def test_invalid_construction_is_refused(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        DiscreteImageTokenizer(**kwargs)


def test_the_codebook_is_a_parameter_so_it_travels_with_the_tokenizer():
    """The vocabulary is model state: it must save, load and train like one."""
    tokenizer = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    names = dict(tokenizer.named_parameters())

    assert "codebook" in names
    assert names["codebook"].shape == (8, 4)

    clone = DiscreteImageTokenizer(codebook_size=8, embed_dim=4)
    clone.load_state_dict(tokenizer.state_dict())
    assert torch.equal(clone.codebook, tokenizer.codebook)
