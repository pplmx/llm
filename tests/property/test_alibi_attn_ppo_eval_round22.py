"""Property tests for ALiBi slopes, causal prefill, PPO GAE bounds and empty eval.

Bugs (all ``example-guard`` records converted in round 22):

* ``f299e5b5`` — ALiBi's extra-head slopes used odd-only exponents for
  non-power-of-two head counts; the canonical reference (paper appendix,
  ofirpress repo, HF BLOOM) uses ``base^1..base^n`` from the next power of two.
  The fix restored the consecutive-exponent scheme so slopes match the reference.
* ``f8c8a9c3`` — ``MultiHeadAttention`` hardcoded ``has_past = True`` on the
  ``batch_indices`` branch, so a first-pass prefill with an empty cache ran
  non-causally (position 0 could see the last token). ``has_past`` is now
  derived from ``start_pos``.
* ``3356de59`` — the identical line lived in the FlashAttention backend; fixed
  the same way and pinned with a backend-independent derivation check.
* ``0458e4d1`` — ``PPOConfig.gae_lambda`` / ``gamma`` were unconstrained, so an
  out-of-range value made GAE advantages grow geometrically with response length
  (``inf`` at 256 tokens). Both are now bounded to ``[0, 1]``.
* ``219fa823`` — ``LMTask.predict`` returned ``torch.cat([])`` on an empty eval
  corpus, crashing the training loop; it now returns an empty prediction tensor
  and the metric layer reports the documented ``inf``.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.alibi import get_alibi_slopes
from llm.training.core.config import PPOConfig


@settings(max_examples=30, deadline=None)
@given(
    num_heads=st.sampled_from([6, 10, 12, 24]),
)
def test_alibi_non_power_of_two_slopes_match_the_reference(num_heads: int) -> None:
    """Non-power-of-two head counts use the consecutive next-power-of-two slopes."""
    slopes = get_alibi_slopes(num_heads)
    closest = 2 ** math.floor(math.log2(num_heads))
    base = 2 ** (-(2 ** -(math.log2(closest) - 3)))
    expected_first = [base**power for power in range(1, closest + 1)]
    assert len(slopes) == num_heads
    assert torch.allclose(slopes[:closest], torch.tensor(expected_first), rtol=1e-6)
    if closest != num_heads:
        extra_base = 2 ** (-(2 ** -(math.log2(2 * closest) - 3)))
        extra = [extra_base**power for power in range(1, 2 * (num_heads - closest), 2)]
        assert torch.allclose(slopes[closest:], torch.tensor(extra), rtol=1e-6)


@settings(max_examples=15, deadline=None)
@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
)
def test_alibi_power_of_two_slopes_are_the_paper_sequence(num_heads: int) -> None:
    """Power-of-two head counts follow the exact geometric sequence."""
    slopes = get_alibi_slopes(num_heads)
    base = 2 ** (-(2 ** -(math.log2(num_heads) - 3)))
    expected = [base**power for power in range(1, num_heads + 1)]
    assert torch.allclose(slopes, torch.tensor(expected), rtol=1e-6)


@settings(max_examples=15, deadline=None)
@given(
    prompt_len=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=100),
)
def test_batch_indices_prefill_is_causal(prompt_len: int, seed: int) -> None:
    """A first-pass prefill with batch_indices must match the plain causal run."""
    from llm.core.kv_cache import KVCache
    from llm.models.decoder import DecoderModel

    torch.manual_seed(seed)
    model = DecoderModel(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
        use_rope=True,
    ).eval()
    prompt = torch.tensor([[3, 4, 5, 6, 7][:prompt_len]])
    positions = torch.arange(prompt_len).unsqueeze(0)

    with torch.no_grad():
        explicit_cache = KVCache(1, 16, 2, 8)
        explicit = model(
            prompt,
            use_cache=True,
            kv_caches=[explicit_cache],
            batch_indices=torch.tensor([0]),
            position_ids=positions,
        )
        explicit = explicit[0] if isinstance(explicit, tuple) else explicit
        plain_cache = KVCache(1, 16, 2, 8)
        plain = model(prompt, use_cache=True, kv_caches=[plain_cache])
        plain = plain[0] if isinstance(plain, tuple) else plain

    assert torch.allclose(explicit, plain, atol=1e-5)


def test_attention_backends_derive_has_past_from_start_pos() -> None:
    """Both MHA and FlashAttention must derive has_past, never hardcode True."""
    import pathlib

    attn_dir = pathlib.Path(__file__).resolve().parents[2] / "src" / "llm" / "core" / "attn"
    for backend in ("mha.py", "flash_attn.py"):
        source = (attn_dir / backend).read_text(encoding="utf-8")
        assert "has_past = True" not in source, f"{backend} hardcodes has_past"
        assert "start_pos.min() > 0" in source, f"{backend} lost the derivation"


@settings(max_examples=25, deadline=None)
@given(
    bad=st.one_of(
        st.floats(min_value=1.05, max_value=10.0, allow_nan=False, allow_infinity=False),
        st.floats(max_value=-0.01, min_value=-10.0, allow_nan=False, allow_infinity=False),
        st.just(float("inf")),
        st.just(float("nan")),
    ),
    field=st.sampled_from(["gamma", "gae_lambda"]),
)
def test_ppo_gamma_and_gae_lambda_are_bounded(bad: float, field: str) -> None:
    """gamma and gae_lambda must stay in [0, 1] so GAE does not diverge."""
    with pytest.raises(ValueError, match=field):
        PPOConfig(**{field: bad})


@settings(max_examples=25, deadline=None)
@given(
    good=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    field=st.sampled_from(["gamma", "gae_lambda"]),
)
def test_ppo_gamma_and_gae_lambda_accept_unit_interval(good: float, field: str) -> None:
    assert getattr(PPOConfig(**{field: good}), field) == good


def test_lm_task_empty_corpus_predicts_empty_and_reports_inf() -> None:
    """An empty eval corpus must not crash predict/run; perplexity is inf."""
    import tempfile
    from pathlib import Path

    from llm.evaluation.eval_tasks.lm_task import LMTask
    from llm.evaluation.runner import EvaluationRunner

    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "eval.txt"
        corpus.write_text("", encoding="utf-8")
        task = LMTask(dataset_path=str(corpus), batch_size=2)
        runner = EvaluationRunner(task)

        class MockModel:
            def __call__(self, input_ids, attn_mask=None):
                return torch.zeros(input_ids.shape[0], input_ids.shape[1], task.tokenizer.vocab_size)

        inputs, references = task.prepare_data("val")
        assert inputs == []
        assert references == []
        prediction = task.predict(MockModel(), inputs)
        assert prediction.numel() == 0
        assert runner.evaluate(MockModel())["perplexity"] == float("inf")
