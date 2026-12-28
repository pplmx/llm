"""Property tests for sampling validation, 4-bit odd weights and MLA latent causality.

Bugs (all ``example-guard`` records converted in round 27):

* ``dd477212`` — ``sampling_probs`` accepted ``top_k <= 0`` and
  ``apply_repetition_penalty`` accepted ``repetition_penalty <= 0``, so a bad
  caller crashed inside ``torch.topk`` or silently inverted/NaN'd logits. Both
  helpers now raise a clear ``ValueError``.
* ``fcb7fc25`` — ``top_p <= 0`` (and ``top_p == 0``) passed the
  ``0.0 < top_p < 1.0`` filter guard and silently drew from the full
  distribution; the ``repetition_penalty <= 0`` guard also sat after the
  empty-history early return. ``top_p <= 0`` is rejected and the repetition
  guard runs unconditionally.
* ``ea019442`` — ``top_p = nan`` failed every comparison, passed the range
  check and skipped nucleus filtering, so a caller who requested nucleus
  sampling got the untruncated distribution. NaN is now rejected explicitly.
* ``2da659df`` — GPTQ/AWQ 4-bit packing requires an even total weight count;
  odd ``out_features * in_features`` crashed late in ``_pack_4bit`` (GPTQ
  after Hessian accumulate, AWQ after scale search). Both quantizers reject it
  up front.
* ``74107e2b`` — MLA's latent query axis is a fixed ``num_latents`` pool, not
  sequence positions; forwarding ``is_causal=True`` to SDPA auto-causal masked
  keys past ``num_latents`` so later sequence tokens were invisible. Latent
  attention now always sees the full row (any ``attn_mask`` still restricts).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=20, deadline=None)
@given(
    top_k=st.integers(min_value=-3, max_value=0),
    temperature=st.floats(
        min_value=0.1,
        max_value=2.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_sampling_probs_rejects_nonpositive_top_k(top_k: int, temperature: float) -> None:
    """A non-positive top_k cannot ask torch.topk for a valid k."""
    from llm.generation.sampling import sampling_probs

    logits = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    with pytest.raises(ValueError, match="top_k"):
        sampling_probs(logits, temperature=temperature, top_k=top_k)


@settings(max_examples=20, deadline=None)
@given(
    penalty=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    token_ids=st.lists(
        st.integers(min_value=0, max_value=3),
        max_size=4,
    ),
)
def test_apply_repetition_penalty_rejects_nonpositive_even_with_empty_history(
    penalty: float,
    token_ids: list[int],
) -> None:
    """The guard must run before the empty-history early return."""
    from llm.generation.sampling import apply_repetition_penalty

    logits = torch.randn(4)
    with pytest.raises(ValueError, match="repetition_penalty"):
        apply_repetition_penalty(logits, [], penalty)
    if token_ids:
        with pytest.raises(ValueError, match="repetition_penalty"):
            apply_repetition_penalty(logits, token_ids, penalty)


@settings(max_examples=25, deadline=None)
@given(
    top_p=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    vocab_size=st.integers(min_value=2, max_value=16),
)
def test_sampling_probs_rejects_nonpositive_top_p(top_p: float, vocab_size: int) -> None:
    """top_p <= 0 silently skipped the nucleus filter before this fix."""
    from llm.generation.sampling import sampling_probs

    logits = torch.randn(vocab_size)
    with pytest.raises(ValueError, match="top_p"):
        sampling_probs(logits, temperature=1.0, top_p=top_p)


def test_sampling_probs_rejects_nan_top_p() -> None:
    """NaN top_p passed all comparisons and left the full distribution open."""
    from llm.generation.sampling import sampling_probs

    logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="top_p"):
        sampling_probs(logits, temperature=1.0, top_p=float("nan"))


@settings(max_examples=15, deadline=None)
@given(
    in_features=st.integers(min_value=1, max_value=15),
    out_features=st.integers(min_value=1, max_value=15),
    group_size=st.sampled_from([-1, 1, 3]),
)
def test_gptq_and_awq_reject_odd_4bit_weight_counts(in_features: int, out_features: int, group_size: int) -> None:
    """4-bit packing rejects an odd total weight count before heavy setup."""
    from llm.quantization.awq import AWQConfig, AWQQuantizer
    from llm.quantization.gptq import GPTQConfig, GPTQQuantizer

    if (in_features * out_features) % 2 == 0:
        return
    if group_size != -1 and in_features % min(group_size, in_features) != 0:
        return
    if group_size != -1 and group_size > in_features:
        return

    layer = nn.Linear(in_features, out_features)
    with pytest.raises(ValueError, match="even total weight count"):
        GPTQQuantizer(
            layer,
            GPTQConfig(
                bits=4,
                group_size=group_size,
                blocksize=max(1, min(128, group_size if group_size > 0 else 128)),
            ),
        )
    quantizer = AWQQuantizer(layer, AWQConfig(bits=4, group_size=group_size))
    scale = torch.ones(in_features)
    with pytest.raises(ValueError, match="even total weight count"):
        quantizer.quantize(scale)


@settings(max_examples=8, deadline=None)
@given(
    seq_len=st.integers(min_value=1, max_value=4),
    batch=st.integers(min_value=1, max_value=2),
)
def test_mla_latent_attention_ignores_is_causal_flag(seq_len: int, batch: int) -> None:
    """Causal and maskless full attention must match for MLA latent pools."""
    from llm.core.attn.mla import MultiLatentAttention

    torch.manual_seed(0)
    mla = MultiLatentAttention(
        hidden_size=32,
        num_heads=4,
        num_latents=8,
        is_causal=True,
        include_norm_residual=False,
    ).eval()
    x = torch.randn(batch, seq_len, 32)
    with torch.no_grad():
        out_causal = mla(x)
    mla.is_causal = False
    with torch.no_grad():
        out_full = mla(x)
    torch.testing.assert_close(out_causal, out_full, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(out_causal).all()


@pytest.mark.parametrize("num_latents", [2, 4])
def test_mla_causal_latent_attention_sees_keys_past_latent_count(num_latents: int) -> None:
    """Perturbing keys beyond num_latents must move the latent attention output."""
    from llm.core.attn.mla import MultiLatentAttention

    torch.manual_seed(0)
    mla = MultiLatentAttention(
        hidden_size=32,
        num_heads=4,
        num_latents=num_latents,
        is_causal=True,
        include_norm_residual=False,
    ).eval()
    seq_len = num_latents * 2 + 1
    x = torch.randn(1, seq_len, 32)
    x_pert = x.clone()
    x_pert[..., num_latents:, :] += 10.0
    with torch.no_grad():
        base = mla(x)
        pert = mla(x_pert)
    assert (base - pert).abs().max().item() > 1e-3
