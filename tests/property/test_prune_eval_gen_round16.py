"""Property tests for training bounds, pruning, perplexity and generation guards.

Bugs (all ``example-guard`` records converted in round 16):

* ``2e769b2f`` — ``training.gradient_clip_val`` had no constraint and reached
  ``torch.nn.utils.clip_grad_norm_``: 0 multiplied every gradient by 0 instead
  of disabling clipping, and a negative value multiplied gradients by a
  negative factor. The config now requires ``>= 0`` (0 = disabled).
* ``43c918f1`` — magnitude pruning kept every entry tied at the top-k keep
  threshold (``abs >= threshold``), so a weight whose zero-mass exceeded the
  drop quota pruned nothing. The mask now keeps exactly the top-k entries by
  index.
* ``3622b688`` — the LM evaluation task built ``PerplexityMetric`` with the
  tokenizer's pad id while ``TextDataset`` marks padded label slots with
  ``-100``, so ``cross_entropy`` raised "Target -100 is out of bounds". The
  task now ignores ``-100``.
* ``423c229e`` — ``stream_generate`` / ``batch_generate`` accepted
  ``max_new_tokens >= max_seq_len`` and over-ran the context mid-stream; they
  now reject the impossible budget up front.
* ``453f075d`` — ``speculative_generate`` accepted an empty prompt
  (``encode -> []``) and crashed with an opaque IndexError on the first
  scoring slice; it now raises an explicit ValueError.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from llm.generation.speculative import speculative_generate
from llm.quantization.prune import PruningConfig, _magnitude_mask, compute_sparsity, prune_model
from llm.training.core.config import TrainingConfig


@settings(max_examples=40, deadline=None)
@given(
    bad=st.one_of(
        st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
        st.just(float("nan")),
    )
)
def test_gradient_clip_val_never_accepts_a_negative(bad: float) -> None:
    """A negative clip value used to multiply gradients by a negative factor."""
    with pytest.raises(ValidationError, match="gradient_clip_val"):
        TrainingConfig(gradient_clip_val=bad)


@settings(max_examples=40, deadline=None)
@given(good=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
def test_gradient_clip_val_accepts_finite_non_negative_values(good: float) -> None:
    """0 is the documented 'disabled' sentinel and must remain legal."""
    assert TrainingConfig(gradient_clip_val=good).gradient_clip_val == good


@settings(max_examples=40, deadline=None)
@given(
    rows=st.integers(min_value=1, max_value=6),
    cols=st.integers(min_value=1, max_value=6),
    ratio=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_magnitude_mask_keeps_exactly_the_top_k_count(rows: int, cols: int, ratio: float) -> None:
    """With tie-heavy weights the mask must still keep round((1-ratio)*N) entries.

    The pre-fix ``abs >= threshold`` kept every boundary tie; an all-zero
    weight (ties everywhere) kept all entries, achieving 0 sparsity.
    """
    weight = torch.zeros(rows, cols)
    flat = weight.reshape(-1)
    flat[: max(1, flat.numel() // 3)] = 1.0  # 2/3 ties at zero
    mask = _magnitude_mask(weight, ratio)
    keep = max(1, min(round((1.0 - ratio) * weight.numel()), weight.numel()))
    assert int(mask.count_nonzero().item()) == keep


@settings(max_examples=30, deadline=None)
@given(
    size=st.integers(min_value=2, max_value=5),
    ratio=st.floats(min_value=0.1, max_value=0.85, allow_nan=False, allow_infinity=False),
)
def test_magnitude_prune_reach_the_requested_ratio_for_tied_weights(size: int, ratio: float) -> None:
    """A tied weight (many zeros) prunes to exactly the requested ratio."""
    model = torch.nn.Sequential(torch.nn.Linear(size, size, bias=False))
    with torch.no_grad():
        model[0].weight.zero_()  # every entry tied at 0
    sparsity = prune_model(model, PruningConfig(ratio=ratio, method="magnitude"))
    expected = 1.0 - max(1, min(round((1.0 - ratio) * size * size), size * size)) / (size * size)
    assert sparsity == pytest.approx(expected, abs=1e-6)
    assert compute_sparsity(model) == pytest.approx(expected, abs=1e-6)


def test_lm_task_perplexity_ignores_the_dataset_minus_100_mask(tmp_path) -> None:
    """TextDataset pads labels with -100; the metric must ignore it."""
    from llm.evaluation.eval_tasks.lm_task import LMTask
    from llm.evaluation.metrics.perplexity import PerplexityMetric

    corpus = tmp_path / "eval.txt"
    corpus.write_text("hello world\n", encoding="utf-8")
    task = LMTask(dataset_path=str(corpus))
    metric = task.metrics[0]
    assert isinstance(metric, PerplexityMetric)
    assert metric.ignore_index == -100

    logits = torch.tensor([[[0.0, 10.0], [0.0, 10.0], [0.0, 0.0]]])
    labels = torch.tensor([[1, 1, -100]])
    assert metric.compute(logits, labels)["perplexity"] < 1.5


class _OneTokenModel:
    max_seq_len = 16
    vocab_size = 16

    def __init__(self) -> None:
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._dummy])

    def eval(self):
        return self

    def __call__(self, input_ids, use_cache=None):
        bsz, seq = input_ids.shape
        logits = torch.full((bsz, seq, self.vocab_size), -10.0)
        logits[..., 1] = 10.0
        return logits


class _EmptyTok:
    pad_token_id = 0
    eos_token_id = None
    vocab_size = 16

    def encode(self, text: str) -> list[int]:
        return [] if text == "" else [1]

    def decode(self, ids: list[int]) -> str:
        return "".join("a" for _ in ids)


@settings(max_examples=20, deadline=None)
@given(
    max_seq_len=st.integers(min_value=2, max_value=16),
)
def test_stream_generate_rejects_a_budget_at_or_over_the_context(max_seq_len: int) -> None:
    """``max_new_tokens >= max_seq_len`` leaves no room for a prompt token."""
    from llm.generation.eager import stream_generate

    class _Model(_OneTokenModel):
        def __init__(self, ctx: int) -> None:
            super().__init__()
            self.max_seq_len = ctx

    model = _Model(max_seq_len)
    with pytest.raises(ValueError, match="max_new_tokens"):
        list(
            stream_generate(
                model,  # type: ignore[arg-type]
                _EmptyTok(),  # type: ignore[arg-type]
                "p",
                max_new_tokens=max_seq_len,
                temperature=0.0,
                use_cache=False,
            )
        )


def test_speculative_generate_rejects_an_empty_prompt() -> None:
    """An empty prompt must raise a clear ValueError, not an IndexError."""
    from llm.models.decoder import DecoderModel
    from tests.support.models import decoder_model_kwargs

    def _tiny() -> DecoderModel:
        torch.manual_seed(0)
        return DecoderModel(**decoder_model_kwargs())

    with pytest.raises(ValueError, match="empty token sequence"):
        list(
            speculative_generate(
                _tiny(),
                _tiny(),
                _EmptyTok(),  # type: ignore[arg-type]
                "",
                max_new_tokens=2,
                gamma=2,
                temperature=0.0,
            )
        )
