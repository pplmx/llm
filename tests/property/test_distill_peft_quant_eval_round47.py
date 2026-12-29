"""Property tests for distill RNG scoping, PrefixTuning device/dtype, quantized upcast, logit_bias keys and rolling eval.

Bugs (all ``example-guard`` records converted in round 47):

* ``16cacf76`` — ``DistillationTask.build_model`` seeded the global RNG
  without restoring it, perturbing every later global draw. Construction is
  now wrapped in ``torch.random.fork_rng``.
* ``173e8afa`` — ``PrefixTuningAttention`` created its prefix parameters with
  factory defaults (CPU/fp32) instead of the base attention's device/dtype.
* ``1e448a68`` — quantized-layer forwards materialised fp32 dequantized
  weights but passed half/bfloat16 inputs un-upcast to ``F.linear`` (dtype
  crash). Inputs are now upcast to fp32 and the output returned in the layer
  dtype.
* ``f42daedb`` — ``GenerationConfig.logit_bias`` declared int keys while the
  pydantic request declared str keys, so ``{2: -100.0}`` worked on eager and
  raised on batched. Both key types are now accepted on every backend.
* ``851fbf0b`` — ``loglikelihood_rolling`` truncated long documents at
  ``max_length``; it now scores the whole doc with strided windows covering
  every token including the final one.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=4, deadline=None, suppress_health_check=[])
@given(seed=st.integers(min_value=0, max_value=3))
def test_distill_build_model_does_not_leak_global_rng(seed: int) -> None:
    """DistillationTask.build_model must restore the global RNG after seeded construction."""
    from llm.training.core.config import Config, ModelConfig, TrainingConfig
    from llm.training.tasks.distill_task import DistillationTask

    config = Config(
        model=ModelConfig(vocab_size=32, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(task="distill", batch_size=2, epochs=1, num_samples=4),
    )
    task = DistillationTask.__new__(DistillationTask)
    task.config = config

    torch.manual_seed(1000 + seed)
    before = torch.rand(3)
    torch.manual_seed(1000 + seed)
    task.build_model()
    after = torch.rand(3)

    assert torch.equal(before, after), (
        "build_model mutated the global RNG: the next draw differs from the draw from the same seed without construction"
    )


@settings(max_examples=4, deadline=None)
@given(dtype=st.sampled_from(["float16", "bfloat16", "float32"]))
def test_prefix_tuning_parameters_follow_base_device_and_dtype(dtype: str) -> None:
    """PrefixTuningAttention parameters must match the base attention's dtype/device."""
    from llm.core.attn.mha import MultiHeadAttention
    from llm.core.prefix_tuning import PrefixTuningAttention

    torch_dtype = getattr(torch, dtype)
    base = MultiHeadAttention(hidden_size=16, num_heads=2, dtype=torch_dtype)
    attn = PrefixTuningAttention(base, prefix_len=3, reparam_hidden=8)

    assert attn.prefix_small.dtype == torch_dtype
    assert attn.prefix_small.device == base.qkv_proj.weight.device
    assert attn._reparam_k.weight.dtype == torch_dtype
    assert attn._reparam_v.weight.dtype == torch_dtype


@settings(max_examples=4, deadline=None)
@given(dtype=st.sampled_from(["float16", "bfloat16", "float32"]))
def test_gptq_quantized_layer_accepts_half_input(dtype: str) -> None:
    """GPTQQuantizedLinear forward must upcast half/bfloat16 inputs and return the layer dtype."""
    from llm.quantization._gptq_layer import GPTQQuantizedLinear

    torch_dtype = getattr(torch, dtype)
    out_features, in_features = 4, 16
    layer = GPTQQuantizedLinear(
        in_features=in_features,
        out_features=out_features,
        weight_packed=torch.zeros(out_features * in_features // 2, dtype=torch.int8),
        scales=torch.ones(out_features, 1, dtype=torch.float16) * 0.01,
        zeros=None,
        bits=4,
        group_size=16,
        sym=True,
        bias=True,
    )
    layer = layer.to(torch_dtype)
    x = torch.randn(2, in_features, dtype=torch_dtype)
    out = layer(x)
    assert out.shape == (2, out_features)
    assert out.dtype == torch_dtype


@settings(max_examples=4, deadline=None)
@given(key_form=st.sampled_from(["int", "str"]))
def test_logit_bias_accepts_int_and_str_keys(key_form: str) -> None:
    """GenerationConfig.logit_bias accepts int and str keys through the batched pydantic schema."""
    from llm.generation.backends import GenerationConfig
    from llm.serving.schemas import GenerationRequest

    bias = {2: -100.0} if key_form == "int" else {"2": -100.0}
    config = GenerationConfig(logit_bias=bias)
    assert config.logit_bias == bias

    from llm.generation.sampling import apply_logit_bias

    logits = torch.zeros(16)
    biased = apply_logit_bias(logits, bias)
    assert biased[2] == pytest.approx(-100.0)
    req = GenerationRequest(prompt="hi", max_new_tokens=2, logit_bias=bias)
    assert req.logit_bias == bias, f"{key_form} keys must survive pydantic validation"


@settings(max_examples=4, deadline=None)
@given(max_length=st.sampled_from([4, 5, 8]))
def test_rolling_loglikelihood_scores_whole_document(max_length: int) -> None:
    """loglikelihood_rolling must cover every token of a doc longer than max_length."""
    from llm.evaluation.harness.lm_eval_lm import LlamaLmEvalLM

    class _Tokenizer:
        eos_token_id = 9
        pad_token_id = 0

        def encode(self, text: str) -> list[int]:
            return [ord(c) % 16 for c in text]

    class _UniformModel:
        vocab_size = 16
        max_seq_len = 64

        def __init__(self) -> None:
            self._dummy = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._dummy])

        def eval(self):
            return self

        def __call__(self, input_ids, use_cache=None):
            b, t = input_ids.shape
            return torch.zeros(b, t, self.vocab_size)

    class _Request:
        def __init__(self, args) -> None:
            self.args = args

    lm = LlamaLmEvalLM.__new__(LlamaLmEvalLM)
    lm.model = _UniformModel()
    lm.tokenizer = _Tokenizer()
    lm.batch_size = 1
    lm.max_length = max_length
    lm.device = torch.device("cpu")

    text = "a" * (max_length * 2 + 3)
    out = lm.loglikelihood_rolling([_Request((text,))])
    assert len(out) == 1
    n_tokens = len(lm.tokenizer.encode(text))
    expected = -(n_tokens - 1) * math.log(16)
    assert out[0] == pytest.approx(expected, rel=1e-4), (
        f"rolling sum {out[0]:.4f} != {expected:.4f}: every token must be scored"
    )
