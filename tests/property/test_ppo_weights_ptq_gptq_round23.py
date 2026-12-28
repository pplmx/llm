"""Property tests for PPO objective bounds, simple-PTQ bit checks and GPTQ act-order scales.

Bugs (all ``example-guard`` records converted in round 23):

* ``23322dbd`` — ``PPOConfig.clip_epsilon`` / ``kl_coef`` / ``value_coef`` /
  ``entropy_coef`` were unconstrained floats: a zero or negative ``clip_epsilon``
  collapsed/inverted the surrogate clamp, and negative weights paid the policy to
  diverge from the reference or looked configured while their ``> 0`` call-site
  guard skipped them. ``clip_epsilon`` is now ``gt=0`` and the other three
  ``ge=0``, all rejecting non-finite values.
* ``297589ee`` — the last three PPO loop knobs were unconstrained:
  ``target_kl`` <= 0 fired on the first update of every step (degenerating PPO to
  one epoch per step), a negative ``ppo_epochs`` was silently identical to 0,
  and a negative ``max_grad_norm`` looked like a bound while disabling clipping.
  They are now ``target_kl`` > 0 (None still disables), ``ppo_epochs`` >= 0 and
  ``max_grad_norm`` >= 0 finite.
* ``32de31f3`` — simple PTQ accepted ``bits=4`` and stored the 4-bit grid as
  full int8 weights, advertising 4-bit with no packing or memory saving. It now
  raises ``NotImplementedError`` pointing at the packed GPTQ/AWQ paths.
* ``1c1da0ef`` — ``GPTQQuantizedLinear.forward`` silently ignored ``sym=False``
  and produced wrong output; it now raises ``NotImplementedError``.
* ``f1c35508`` — under ``act_order`` GPTQ quantized in permuted column order but
  derived the returned per-group scales from the still-permuted ``w``, so the
  consumer applied the wrong group's scale to columns whose permutation crossed
  a group boundary. Scales are now gathered per-column through the inverse
  permutation.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError


@settings(max_examples=30, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=0.0, min_value=-10.0, allow_nan=False, allow_infinity=False),
        st.just(float("inf")),
        st.just(float("nan")),
    ),
)
def test_ppo_clip_epsilon_must_be_positive_and_finite(bad: float) -> None:
    from llm.training.core.config import PPOConfig

    with pytest.raises(ValidationError, match="clip_epsilon"):
        PPOConfig(clip_epsilon=bad)


@settings(max_examples=30, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-9, min_value=-10.0, allow_nan=False, allow_infinity=False),
        st.just(float("inf")),
        st.just(float("nan")),
    ),
    field=st.sampled_from(["kl_coef", "value_coef", "entropy_coef"]),
)
def test_ppo_objective_weights_must_be_non_negative_and_finite(bad: float, field: str) -> None:
    from llm.training.core.config import PPOConfig

    with pytest.raises(ValidationError, match=field):
        PPOConfig(**{field: bad})


@settings(max_examples=20, deadline=None)
@given(field=st.sampled_from(["kl_coef", "value_coef", "entropy_coef"]))
def test_ppo_objective_weights_accept_zero(field: str) -> None:
    """0 is a documented 'disable this term' setting for the three weights."""
    from llm.training.core.config import PPOConfig

    assert getattr(PPOConfig(**{field: 0.0}), field) == 0.0


@settings(max_examples=30, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-9, min_value=-10.0, allow_nan=False, allow_infinity=False),
        st.just(float("inf")),
        st.just(float("nan")),
    ),
)
def test_ppo_target_kl_must_be_positive_and_finite(bad: float) -> None:
    from llm.training.core.config import PPOConfig

    with pytest.raises(ValidationError, match="target_kl"):
        PPOConfig(target_kl=bad)


@settings(max_examples=20, deadline=None)
@given(epochs=st.integers(min_value=0, max_value=16))
def test_ppo_epochs_accepts_zero_but_not_negative(epochs: int) -> None:
    from llm.training.core.config import PPOConfig

    assert PPOConfig(ppo_epochs=epochs).ppo_epochs == epochs
    with pytest.raises(ValidationError, match="ppo_epochs"):
        PPOConfig(ppo_epochs=-1)


@settings(max_examples=30, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-9, min_value=-10.0, allow_nan=False, allow_infinity=False),
        st.just(float("nan")),
    ),
)
def test_ppo_max_grad_norm_must_be_non_negative_and_finite(bad: float) -> None:
    from llm.training.core.config import PPOConfig

    with pytest.raises(ValidationError, match="max_grad_norm"):
        PPOConfig(max_grad_norm=bad)


@settings(max_examples=20, deadline=None)
@given(bits=st.integers(min_value=1, max_value=16).filter(lambda value: value != 8))
def test_simple_ptq_rejects_a_non_8_bit_config(bits: int) -> None:
    """Simple PTQ only stores int8; any other bit width must fail fast."""
    from llm.quantization.ptq import QuantConfig, QuantizedLinear

    config = QuantConfig(bits=bits) if bits in (4, 8) else None
    if config is None:
        # QuantConfig itself only admits 4/8; force the attribute for others.
        config = QuantConfig(bits=8)
        config.bits = bits
    linear = torch.nn.Linear(8, 4)
    with pytest.raises(NotImplementedError, match="bits=8"):
        QuantizedLinear.from_linear(linear, config)


@settings(max_examples=20, deadline=None)
@given(
    in_features=st.integers(min_value=2, max_value=8),
    out_features=st.integers(min_value=2, max_value=8),
)
def test_gptq_layer_forward_rejects_asymmetric(in_features: int, out_features: int) -> None:
    """A GPTQ layer with sym=False must raise, never silently return output."""
    from llm.quantization._gptq_layer import GPTQQuantizedLinear

    numel = in_features * out_features
    packed = torch.zeros(max(1, (numel + 1) // 2), dtype=torch.int8)
    layer = GPTQQuantizedLinear(
        in_features=in_features,
        out_features=out_features,
        bias=False,
        weight_packed=packed,
        scales=torch.ones(out_features, 1, dtype=torch.float16),
        zeros=None,
        bits=4,
        group_size=-1,
        sym=False,
    )
    with pytest.raises(NotImplementedError, match="Asymmetric"):
        layer(torch.zeros(1, in_features))


@settings(max_examples=15, deadline=None)
@given(
    in_f=st.integers(min_value=8, max_value=24),
    gs=st.sampled_from([2, 4]),
    seed=st.integers(min_value=0, max_value=50),
)
def test_gptq_act_order_scales_reconstruct_weights(in_f: int, gs: int, seed: int) -> None:
    """Under act_order the per-column scales must align with original columns."""
    from llm.quantization.gptq import GPTQConfig, GPTQQuantizer

    if in_f % gs != 0:
        return
    torch.manual_seed(seed)
    out_f = 4
    layer = torch.nn.Linear(in_f, out_f, bias=False)
    with torch.no_grad():
        torch.nn.init.normal_(layer.weight, std=0.4)
    calib = torch.randn(64, in_f)
    calib[:, 5 % in_f] *= 6.0
    cfg = GPTQConfig(bits=8, group_size=gs, sym=True, act_order=True, percdamp=0.01, blocksize=gs)
    quantizer = GPTQQuantizer(layer, cfg)
    quantizer.add_batch(calib)
    w_q, scales, _ = quantizer.quantize()
    assert scales.shape == (out_f, in_f)
    recon = w_q * scales
    mean_abs_err = (recon - layer.weight.data).abs().mean().item()
    assert math.isfinite(mean_abs_err)
    assert mean_abs_err < layer.weight.data.abs().mean().item(), (
        "misaligned act_order scales reconstruct worse than the weight magnitude"
    )
