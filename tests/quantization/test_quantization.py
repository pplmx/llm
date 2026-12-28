"""Tests for Quantization module."""

import pytest
import torch
import torch.nn as nn

from llm.quantization.calibration import ActivationStats, CalibrationDataCollector
from llm.quantization.ptq import (
    QuantConfig,
    QuantizedLinear,
    compute_model_size,
    quantize_model,
)


class TestCalibrationInputContract:
    """Calibration batches must be MODEL INPUTS (token ids), not hidden states.

    ``docs/guides/quantization.md`` used to show
    ``calib = [torch.randn(4, 16, 128)]`` — a ``[batch, seq, hidden]`` tensor.
    ``DecoderModel.forward`` takes token ids, so every forward failed, and the
    algorithm silently degraded to feeding the raw batches straight to each
    target layer ("only valid when those tensors ARE the layers' activations").
    For a real decoder that produces garbage weights behind a warning.

    These tests pin the input shape the guide must show, so the example cannot
    regress to something that runs without error but quantizes to nonsense.
    """

    @staticmethod
    def _tiny_model(hidden_size: int = 128):
        from llm.models.decoder import DecoderModel

        return DecoderModel(vocab_size=64, hidden_size=hidden_size, num_layers=1, num_heads=4, max_seq_len=16)

    def test_gptq_accepts_token_ids(self):
        from llm.quantization import GPTQConfig, quantize_model_gptq

        model = self._tiny_model()
        calib = [torch.randint(0, 64, (1, 12))]
        out = quantize_model_gptq(model, iter(calib), config=GPTQConfig(bits=4, group_size=128))
        from llm.quantization import GPTQQuantizedLinear

        assert any(isinstance(m, GPTQQuantizedLinear) for m in out.modules())

    def test_gptq_rejects_hidden_state_batches(self):
        """The documented-before shape must NOT quietly 'work'."""
        from llm.quantization import GPTQConfig, quantize_model_gptq

        model = self._tiny_model()
        # [batch, seq, hidden] — the old, wrong example shape.
        calib = [torch.randn(4, 16, 128)]
        with pytest.raises((RuntimeError, ValueError)):
            quantize_model_gptq(model, iter(calib), config=GPTQConfig(bits=4, group_size=128))


class TestNoLinearContract:
    """Every quantization entry point must refuse a Linear-free model.

    ``quantize_model`` (simple PTQ) was the one method that did NOT: it logged
    "Quantized 0 linear layers" and returned an unquantized COPY, so a caller
    who passed the wrong module tree got a silent no-op that surfaced only as
    an unchanged output file size. The sibling methods (gptq / awq /
    smoothquant / fp8) already raised, and ``docs/guides/quantization.md``
    documents the shared behaviour.
    """

    def test_ptq_rejects_a_model_with_no_linear(self):
        class NoLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(4, 4)

            def forward(self, x):
                return self.emb(x)

        with pytest.raises(ValueError, match=r"no nn\.Linear"):
            quantize_model(NoLinear(), QuantConfig())

    def test_ptq_error_matches_the_sibling_wording(self):
        """Same message as gptq/awq/smooth/fp8, so callers can catch one string."""

        class NoLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(4, 4)

            def forward(self, x):
                return self.emb(x)

        with pytest.raises(ValueError, match="nothing to quantize") as exc:
            quantize_model(NoLinear(), QuantConfig())
        assert str(exc.value) == "model has no nn.Linear modules; nothing to quantize."

    def test_ptq_still_quantizes_when_a_linear_exists(self):
        """The guard must not fire on the normal path."""
        model = nn.Sequential(nn.Linear(8, 8, bias=False))
        out = quantize_model(model, QuantConfig())
        assert any(isinstance(m, QuantizedLinear) for m in out.modules())


class TestActivationStats:
    """Tests for ActivationStats."""

    def test_update_single(self):
        """Test stats update with single tensor."""
        stats = ActivationStats(name="test")

        tensor = torch.randn(10, 20)
        stats.update(tensor)

        assert stats.num_samples == 200
        assert stats.min_val <= tensor.min().item()
        assert stats.max_val >= tensor.max().item()

    def test_update_multiple(self):
        """Test stats update with multiple tensors."""
        stats = ActivationStats(name="test")

        for _ in range(5):
            stats.update(torch.randn(10, 20))

        assert stats.num_samples == 1000

    def test_compute_scale_symmetric(self):
        """Test symmetric scale computation."""
        stats = ActivationStats(name="test")
        stats.abs_max = 127.0

        scale = stats.compute_scale(bits=8, symmetric=True)

        assert scale == pytest.approx(1.0, rel=0.01)

    def test_compute_scale_asymmetric(self):
        """Test asymmetric scale computation."""
        stats = ActivationStats(name="test")
        stats.min_val = 0.0
        stats.max_val = 255.0

        scale = stats.compute_scale(bits=8, symmetric=False)

        assert scale == pytest.approx(1.0, rel=0.01)


class TestCalibrationDataCollector:
    """Tests for CalibrationDataCollector."""

    def test_register_hooks(self):
        """Test hook registration."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        )

        collector = CalibrationDataCollector(model)
        collector.register_hooks()

        assert len(collector.hooks) == 2  # Two Linear layers
        assert "0" in collector.stats
        assert "2" in collector.stats

        collector.remove_hooks()

    def test_collect_stats(self):
        """Test statistics collection."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5),
        )

        collector = CalibrationDataCollector(model)
        collector.register_hooks()

        # Simulate forward pass
        x = torch.randn(4, 10)
        model(x)

        assert collector.stats["0"].num_samples > 0
        assert collector.stats["2"].num_samples > 0

        collector.remove_hooks()

    def test_context_manager(self):
        """Test context manager usage."""
        model = nn.Linear(10, 10)

        with CalibrationDataCollector(model) as collector:
            collector.register_hooks()
            model(torch.randn(4, 10))

        # Hooks should be removed
        assert len(collector.hooks) == 0


class TestQuantConfig:
    """Tests for QuantConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = QuantConfig()

        assert config.bits == 8
        assert config.symmetric is True
        assert config.per_channel is False

    def test_invalid_bits(self):
        """Test that invalid bits raise error."""
        with pytest.raises(ValueError, match="Unsupported bit width"):
            QuantConfig(bits=16)


class TestQuantizedLinear:
    """Tests for QuantizedLinear."""

    def test_from_linear(self):
        """Test conversion from Linear."""
        linear = nn.Linear(10, 20)
        quant_linear = QuantizedLinear.from_linear(linear)

        assert quant_linear.in_features == 10
        assert quant_linear.out_features == 20
        assert quant_linear.weight_quantized.dtype == torch.int8

    def test_forward_pass(self):
        """Test forward pass produces output."""
        linear = nn.Linear(10, 20)
        quant_linear = QuantizedLinear.from_linear(linear)

        x = torch.randn(4, 10)
        output = quant_linear(x)

        assert output.shape == (4, 20)

    def test_per_channel_quantization(self):
        """Test per-channel quantization."""
        config = QuantConfig(per_channel=True)
        linear = nn.Linear(10, 20)
        quant_linear = QuantizedLinear.from_linear(linear, config)

        assert quant_linear.weight_scale.shape == (20,)

    def test_per_channel_rejects_scalar_scale(self):
        """per_channel=True with a scalar scale silently became
        PER-TENSOR dequantization (a 0-dim as_tensor broadcasts to every row,
        all rows share one scale). The caller must provide a per-row tensor;
        a scalar is rejected instead of silently mis-scaling."""
        config = QuantConfig(per_channel=True)
        linear = nn.Linear(10, 20)
        with pytest.raises(ValueError, match="per_channel"):
            QuantizedLinear.from_linear(linear, config, scale=3.14)

    def test_per_channel_accepts_per_row_scale_tensor(self):
        """a per-row scale tensor (one per output channel) is
        honored — each row keeps its own scale in dequantization."""
        config = QuantConfig(per_channel=True)
        linear = nn.Linear(10, 20)
        per_row = torch.linspace(0.1, 2.0, 20)
        quant_linear = QuantizedLinear.from_linear(linear, config, scale=per_row)
        assert quant_linear.weight_scale.shape == (20,)
        assert torch.equal(quant_linear.weight_scale, per_row.to(quant_linear.weight_scale.dtype))

    def test_per_channel_rejects_wrong_length_scale(self):
        """A per-channel scale with the wrong number of rows must be rejected,
        not broadcast into a shape mismatch."""
        config = QuantConfig(per_channel=True)
        linear = nn.Linear(10, 20)
        with pytest.raises(ValueError, match="per output channel"):
            QuantizedLinear.from_linear(linear, config, scale=torch.ones(5))

    def test_per_tensor_quantization(self):
        """Test per-tensor quantization."""
        config = QuantConfig(per_channel=False)
        linear = nn.Linear(10, 20)
        quant_linear = QuantizedLinear.from_linear(linear, config)

        assert quant_linear.weight_scale.shape == (1,)

    def test_forward_accepts_fp16_bf16_input(self):
        """fp16/bf16 inputs must not crash (regression for)."""
        linear = nn.Linear(10, 20)
        quant_linear = QuantizedLinear.from_linear(linear)

        x32 = torch.randn(4, 10)
        ref = quant_linear(x32)
        for x in (x32.half(), x32.bfloat16()):
            out = quant_linear(x)
            assert out.dtype == torch.float32
            assert torch.allclose(out, ref, atol=1e-1)

    def test_forward_after_fp16_cast_matches(self):
        """Post-quant fp16 cast (serving engine default) must not crash and
        must feed half-precision downstream linears (
        quant deep-dive F1).

        ``model.to(device, dtype=torch.float16)`` converts the fp32 ``bias``
        to half, so the old forward's ``F.linear(x_f32, w_f32, bias_f16)``
        raised a dtype-mismatch RuntimeError on the first forward of a
        quantized model under the serving engine."""
        for with_bias in (True, False):
            layer = QuantizedLinear.from_linear(nn.Linear(8, 4, bias=with_bias))
            x32 = torch.randn(2, 8)
            ref = layer(x32)  # fp32 baseline

            layer.half()  # what batch_engine.py's model.to(device, dtype=float16) does
            out16 = layer(x32.half())  # must not raise
            assert out16.dtype == torch.float16
            assert torch.allclose(out16.float(), ref, atol=1e-2)

            residual = nn.Linear(4, 4).half()
            assert residual(out16).dtype == torch.float16


class TestQuantizeModel:
    """Tests for model quantization."""

    def test_quantize_model(self):
        """Test full model quantization."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
        )

        quant_model = quantize_model(model)

        # Check layers are replaced
        assert isinstance(quant_model[0], QuantizedLinear)
        assert isinstance(quant_model[2], QuantizedLinear)

    def test_quantize_preserves_output(self):
        """Test that quantized model produces similar output."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5),
        )

        x = torch.randn(4, 10)
        original_output = model(x)

        quant_model = quantize_model(model)
        quant_output = quant_model(x)

        # Output shape should match
        assert quant_output.shape == original_output.shape

        # Output should be similar (not exact due to quantization)
        # We allow some tolerance due to quantization error
        assert torch.allclose(quant_output, original_output, atol=0.5)

    def test_compute_model_size(self):
        """Test model size computation."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.Linear(20, 10),
        )

        size_info = compute_model_size(model)

        assert size_info["total_params"] > 0
        assert size_info["total_bytes"] > 0
        assert size_info["quantized_layers"] == 0

        quant_model = quantize_model(model)
        quant_size_info = compute_model_size(quant_model)

        assert quant_size_info["quantized_layers"] == 2
        # Quantized model should be smaller
        assert quant_size_info["total_bytes"] < size_info["total_bytes"]

    def test_compute_model_size_counts_gptq_quantized_layers(self):
        """compute_model_size must not report all-zero stats for a GPTQ-
        quantized model (regression for).

        GPTQ replaces ``nn.Linear`` with ``GPTQQuantizedLinear``; before the
        fix the stats loop only recognised simple-PTQ ``QuantizedLinear`` and
        ``nn.Linear``, so a ``quantize_model_gptq`` result reported 0 params,
        0 bytes and 0 quantized layers even though the layers were quantized.
        """
        from llm.quantization.gptq import GPTQConfig, quantize_model_gptq

        # Capture the fp32 size BEFORE quantize_model_gptq mutates the model
        # in place (it replaces nn.Linear modules with GPTQQuantizedLinear).
        plain_model = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 8))
        plain_size = compute_model_size(plain_model)

        model = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 8))
        calib = torch.randn(4, 8)
        quant_model = quantize_model_gptq(
            model,
            iter([calib]),
            config=GPTQConfig(bits=4, group_size=-1, sym=True),
        )

        size_info = compute_model_size(quant_model)
        assert size_info["quantized_layers"] == 2
        assert size_info["total_params"] > 0
        assert size_info["total_bytes"] > 0
        assert size_info["size_mb"] > 0.0
        # Packed int4 weights (+ int8 storage) are strictly smaller than the
        # fp32 original parameters.
        assert size_info["total_bytes"] < plain_size["total_bytes"]

    def test_compute_model_size_counts_true_weights_for_4bit(self):
        """``total_params`` must count true weights, not packed bytes, for
        4-bit GPTQ/AWQ (regression for).

        ``weight_packed`` is an int8 tensor holding TWO int4 weights per byte,
        so ``packed.numel()`` undercounts the parameter count by 2x for
        bits=4. ``total_bytes`` (actual packed storage) is unaffected.
        """
        from llm.quantization.gptq import GPTQConfig, quantize_model_gptq

        # Capturing the fp32 size BEFORE quantize_model_gptq mutates the
        # model in place (it replaces nn.Linear modules with GPTQQuantizedLinear).
        plain_model = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 8))
        true_params = sum(p.numel() for p in plain_model.parameters() if p.ndim == 2)
        calib = torch.randn(4, 8)

        # bits=4: two int4 weights packed per int8 byte → params = 2x bytes.
        model_4 = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 8))
        quant_4 = quantize_model_gptq(
            model_4,
            iter([calib]),
            config=GPTQConfig(bits=4, group_size=-1, sym=True),
        )
        info_4 = compute_model_size(quant_4)
        assert info_4["total_params"] == true_params, (
            f"bits=4 total_params {info_4['total_params']} != true {true_params} "
            "(packed bytes undercount int4 weights by 2x)"
        )

        # bits=8 stores one weight per byte → already counted correctly.
        model_8 = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 8))
        quant_8 = quantize_model_gptq(
            model_8,
            iter([calib]),
            config=GPTQConfig(bits=8, group_size=-1, sym=True),
        )
        info_8 = compute_model_size(quant_8)
        assert info_8["total_params"] == true_params

    def test_from_linear_asymmetric_per_tensor(self):
        """Asymmetric simple-PTQ (scale + zero point) reconstructs skewed
        (all-positive) weights better than symmetric, with a valid int8 grid."""
        torch.manual_seed(0)
        weight = torch.rand(4, 16) * 5.0 + 0.5  # all-positive, skewed
        linear = torch.nn.Linear(16, 4)
        linear.weight.data = weight
        q = QuantizedLinear.from_linear(linear, QuantConfig(bits=8, symmetric=False))
        assert q.weight_zero_point is not None
        # int8 grid stays in range after the -128 offset
        assert int(q.weight_quantized.min()) >= -128
        assert int(q.weight_quantized.max()) <= 127
        asym_err = (q._dequantize_weight() - weight).abs().mean().item()
        sym = QuantizedLinear.from_linear(linear, QuantConfig(bits=8, symmetric=True))
        sym_err = (sym._dequantize_weight() - weight).abs().mean().item()
        assert asym_err < sym_err

    def test_from_linear_asymmetric_per_channel(self):
        torch.manual_seed(1)
        weight = torch.rand(4, 16) * 6.0 + 1.0
        linear = torch.nn.Linear(16, 4)
        linear.weight.data = weight
        q = QuantizedLinear.from_linear(linear, QuantConfig(bits=8, symmetric=False, per_channel=True))
        assert q.weight_zero_point is not None
        assert q.weight_zero_point.shape == (4,)
        q.forward(torch.randn(3, 16))  # forward runs
        rel = (q._dequantize_weight() - weight).abs().mean().item() / weight.abs().mean().item()
        sym = QuantizedLinear.from_linear(linear, QuantConfig(bits=8, symmetric=True, per_channel=True))
        rel_sym = (sym._dequantize_weight() - weight).abs().mean().item() / weight.abs().mean().item()
        assert rel < rel_sym

    def test_from_linear_rejects_4bit_no_packing(self):
        """Regression: simple-PTQ ``bits=4`` silently stored
        the 4-bit grid as int8 — no packing, no memory saving, while
        advertising a 4-bit model. It must fail loud and point at the packed
        GPTQ/AWQ paths instead of pretending compression happened."""
        linear = torch.nn.Linear(4, 4)
        with pytest.raises(NotImplementedError, match="4-bit"):
            QuantizedLinear.from_linear(linear, QuantConfig(bits=4))


class TestQuantizedForwardIsNumericallyCorrect:
    """`test_forward_pass` only asserts the OUTPUT SHAPE, which any wrong
    implementation satisfies. These pin what the forward must actually compute.

    ``QuantizedLinear`` dequantizes on the fly (``weight_quantized * scale``) and
    runs a dense matmul against that. The failure this guards against is a forward
    that silently uses the ORIGINAL dense weights — the layer would report int8
    storage while computing full precision, so no accuracy loss would ever appear
    and the "quantized" model would be indistinguishable in quality.
    """

    def test_forward_equals_the_dequantized_weight_product(self):
        torch.manual_seed(0)
        linear = nn.Linear(64, 32)
        quant_linear = QuantizedLinear.from_linear(linear, QuantConfig(bits=8))

        probes = torch.randn(4, 64)
        with torch.no_grad():
            actual = quant_linear(probes)
            dequantized = quant_linear.weight_quantized.to(torch.float32) * quant_linear.weight_scale
            expected = probes @ dequantized.T + quant_linear.bias

        assert torch.allclose(actual, expected, atol=1e-5), (
            "forward is not x @ (W_q * scale).T + b — the stored quantized weights are not driving the computation"
        )

    def test_forward_differs_from_the_dense_layer(self):
        """Without this, the comparison above would also pass on an identity-ish layer."""
        torch.manual_seed(0)
        linear = nn.Linear(64, 32)
        dense = linear.weight.detach().clone()
        quant_linear = QuantizedLinear.from_linear(linear, QuantConfig(bits=8))

        probes = torch.randn(4, 64)
        with torch.no_grad():
            actual = quant_linear(probes)
            dense_output = probes @ dense.T + linear.bias

        assert not torch.allclose(actual, dense_output, atol=1e-6), (
            "the quantized forward matches the dense layer exactly; quantization had no effect"
        )

    def test_dequantization_error_stays_within_the_int8_half_step(self):
        """Independent bound: symmetric int8 with scale=amax/127 has max error amax/254.

        A wrong rounding mode, a wrong zero-point, or a scale computed from the
        wrong axis all push the error past this bound — and none of them would be
        visible from shapes alone.
        """
        torch.manual_seed(0)
        linear = nn.Linear(64, 32)
        weight = linear.weight.detach()
        quant_linear = QuantizedLinear.from_linear(linear, QuantConfig(bits=8))

        dequantized = quant_linear.weight_quantized.to(torch.float32) * quant_linear.weight_scale
        half_step = weight.abs().max().item() / 254.0
        max_error = (dequantized - weight).abs().max().item()

        assert max_error <= half_step + 1e-6, (
            f"dequantization error {max_error:.6f} exceeds the int8 half-step bound {half_step:.6f}"
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "config",
    [
        QuantConfig(bits=8, symmetric=True),
        QuantConfig(bits=8, symmetric=True, per_channel=True),
        QuantConfig(bits=8, symmetric=False),
        QuantConfig(bits=8, symmetric=False, per_channel=True),
    ],
)
def test_ptq_refuses_non_finite_weights(bad, config):
    """Simple PTQ must reject NaN/Inf weights before deriving a scale."""
    from llm.quantization.ptq import quantize_linear_layer

    layer = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        layer.weight[1, 2] = bad
    with pytest.raises(ValueError, match="non-finite"):
        quantize_linear_layer(layer, config)


def test_ptq_model_refuses_non_finite_weights():
    model = nn.Sequential(nn.Linear(8, 4, bias=False))
    with torch.no_grad():
        model[0].weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        quantize_model(model, QuantConfig())
