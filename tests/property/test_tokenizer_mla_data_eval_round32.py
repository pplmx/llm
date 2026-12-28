"""Property tests for tokenizer vocab width, MLA norm ownership, synthetic data guards and calibration/eval windows.

Bugs (all ``example-guard`` records converted in round 32):

* ``b6dc8bab`` — ``HFTokenizer.vocab_size`` returned the base vocabulary
  size, excluding tokens added after loading (declared special tokens).
  ``len(tokenizer)`` now covers the full id space the tokenizer can emit.
* ``74464acb`` — ``MultiLatentAttention`` always built an internal norm and
  applied a norm+residual even when a transformer block passed
  ``include_norm_residual=False`` as a plain sublayer, doubling the residual
  and re-normalizing input. The module now owns/ applies the norm only when
  ``include_norm_residual`` is true; ``ModelConfig`` also rejects
  ``attn_impl='mla'`` with ``use_rope=True`` instead of silently dropping RoPE.
* ``74beb1cf`` — ``SyntheticDataModule`` and ``RejectionSampleDataModule``
  accepted non-positive ``training.num_samples``, building empty datasets and
  failing late. Both now fail fast at setup with the offending value.
* ``655fc466`` — GPTQ/AWQ/SmoothQuant calibration forwarded only
  ``calib_batches[0]`` to the model forward, silently dropping every later
  calibration batch. The full calibration set is forwarded so every layer's
  statistics accumulate over all batches.
* ``ae913eec`` — ``LlamaLmEvalLM.loglikelihood`` kept the full continuation
  length when a continuation exceeded ``max_length``, so the scored window and
  the continuation index list disagreed and crashed. The window now scores
  only tokens actually present in the retained window.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=10, deadline=None)
@given(n_added=st.integers(min_value=1, max_value=6))
def test_hf_tokenizer_vocab_size_counts_added_tokens(n_added: int) -> None:
    """len(tokenizer) counts added tokens, while base vocab_size does not."""
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from transformers import PreTrainedTokenizerFast

    from llm.tokenization.tokenizer import HFTokenizer

    vocab = {"[UNK]": 0, "hello": 1, "world": 2}
    # ruff treats ``unk_token=`` as a secret assignment; the value is a vocabulary marker.
    base = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))  # noqa: S106
    fast = PreTrainedTokenizerFast(tokenizer_object=base)
    wrapper = HFTokenizer.__new__(HFTokenizer)
    wrapper._tokenizer = fast

    base_size = fast.vocab_size
    added = [f"<NEW{i}>" for i in range(n_added)]
    fast.add_tokens(added)
    assert wrapper.vocab_size == base_size + n_added
    assert wrapper.vocab_size == len(fast)
    assert max(wrapper.encode(added[-1])) < wrapper.vocab_size


@settings(max_examples=8, deadline=None)
@given(hidden_size=st.sampled_from([8, 16, 32]), num_latents=st.sampled_from([2, 4]))
def test_mla_plain_sublayer_never_owns_a_norm(hidden_size: int, num_latents: int) -> None:
    """include_norm_residual=False must leave norm=None and not add a residual."""
    from llm.core.attn.mla import MultiLatentAttention

    mla = MultiLatentAttention(
        hidden_size=hidden_size,
        num_heads=2,
        num_latents=num_latents,
        include_norm_residual=False,
        norm_first=False,
        p=0.0,
    ).eval()
    assert mla.norm is None
    x = torch.randn(2, 6, hidden_size)
    with torch.no_grad():
        out = mla(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


@settings(max_examples=8, deadline=None)
@given(hidden_size=st.sampled_from([8, 16]))
def test_mla_direct_use_owns_a_norm_when_residual_enabled(hidden_size: int) -> None:
    """include_norm_residual=True preserves the direct-use contract."""
    from llm.core.attn.mla import MultiLatentAttention

    mla = MultiLatentAttention(
        hidden_size=hidden_size,
        num_heads=2,
        num_latents=4,
        include_norm_residual=True,
        norm_first=True,
        p=0.0,
    )
    assert mla.norm is not None


@settings(max_examples=8, deadline=None)
@given(hidden_size=st.sampled_from([8, 16]), attn_impl=st.sampled_from(["mha", "flash_attn"]))
def test_model_config_rejects_rope_for_mla_but_accepts_mha(hidden_size: int, attn_impl: str) -> None:
    """RoPE is rejected for MLA (no positional encoding in its latent scheme)."""
    from llm.models.config import ModelConfig

    if attn_impl == "mha":
        cfg = ModelConfig(hidden_size=hidden_size, attn_impl="mha", use_rope=True)
        assert cfg.use_rope is True
    else:
        with pytest.raises(ValueError, match="use_rope"):
            ModelConfig(hidden_size=hidden_size, attn_impl="mla", use_rope=True)


@settings(max_examples=8, deadline=None)
@given(num_samples=st.integers(min_value=-3, max_value=0))
def test_synthetic_and_rejection_data_modules_reject_nonpositive_num_samples(num_samples: int) -> None:
    """Both synthetic data modules fail fast on a non-positive num_samples."""
    from llm.data.modules.rejection_sample import RejectionSampleDataModule
    from llm.data.modules.synthetic import SyntheticDataModule
    from llm.training.core.config import Config, ModelConfig, TrainingConfig

    cfg = Config(
        model=ModelConfig(vocab_size=16, hidden_size=8, num_layers=1, num_heads=2, max_seq_len=8),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=num_samples),
    )
    with pytest.raises(ValueError, match="num_samples >= 1"):
        SyntheticDataModule(cfg).setup()
    with pytest.raises(ValueError, match="num_samples >= 1"):
        RejectionSampleDataModule(cfg, mode="threshold", threshold=0.5).setup()


@settings(max_examples=6, deadline=None)
@given(n_batches=st.integers(min_value=2, max_value=4))
def test_gptq_calibration_forwards_every_batch(n_batches: int) -> None:
    """Every calibration batch must reach the model forward, not only the first."""
    from llm.quantization.gptq import GPTQConfig, quantize_model_gptq

    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 8, bias=False),
    )
    seen = [0]

    handle = model[0].register_forward_hook(lambda _m, _i, _o: seen.__setitem__(0, seen[0] + 1))
    batches = [torch.randn(2, 8) for _ in range(n_batches)]
    quantize_model_gptq(model, iter(batches), config=GPTQConfig(bits=8, group_size=-1))
    handle.remove()
    assert seen[0] == n_batches


@settings(max_examples=8, deadline=None)
@given(max_length=st.integers(min_value=4, max_value=8), cont_len=st.integers(min_value=9, max_value=20))
def test_lm_eval_loglikelihood_overlong_continuation_scores_within_window(max_length: int, cont_len: int) -> None:
    """A continuation longer than max_length must score the retained window, not crash."""
    from llm.evaluation.harness import lm_eval_lm

    pytest.importorskip("lm_eval")

    class _Model:
        max_seq_len = max_length
        vocab_size = 4

        def parameters(self):
            return iter([torch.zeros(1)])

        def eval(self):
            return self

        def __call__(self, input_ids, use_cache=None):
            b, s = input_ids.shape
            return torch.randn(b, s, self.vocab_size) * 0.1

    class _Tok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [1] * len(text)

    lm = lm_eval_lm.LlamaLmEvalLM(_Model(), _Tok(), batch_size=1, max_length=max_length)

    class _Req:
        args = ("ctx", "x" * cont_len)

    out = lm.loglikelihood([_Req()])
    assert len(out) == 1
    logprob, _greedy = out[0]
    assert logprob <= 0.0
