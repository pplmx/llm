"""Invariant for the LM training-step loss (label shift + ignore masking).

Evidence for TRAIN-1 in ``docs/verification/invariants.md``.

``LanguageModelingTask.train_step`` computes
``CE(logits[..., :-1, :], labels[..., 1:], ignore_index=-100)``: the loss is the
mean over shifted, non-ignored targets. The test compares it bit-for-bit with
that reference expression and checks the reported ``ppl = exp(loss)``; ignored
positions therefore contribute neither numerator nor denominator. A single-token
sequence (empty shift) must raise instead of silently returning 0.

Run with::

    uv run --frozen pytest tests/verification/test_training_step_invariants.py -q
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as functional

from llm.models.decoder import DecoderModel
from llm.training.tasks.lm_task import LanguageModelingTask

pytestmark = pytest.mark.quick


def _make_task_and_model(tiny_config) -> tuple[LanguageModelingTask, DecoderModel]:
    torch.manual_seed(0)
    model = DecoderModel(
        vocab_size=tiny_config.model.vocab_size,
        hidden_size=tiny_config.model.hidden_size,
        num_layers=tiny_config.model.num_layers,
        num_heads=tiny_config.model.num_heads,
        max_seq_len=tiny_config.model.max_seq_len,
        device="cpu",
    )
    model.eval()
    # The task only needs ``config`` for criterion construction in this test;
    # the data module is unused by ``train_step``.
    task = LanguageModelingTask(tiny_config, None)  # type: ignore[arg-type]
    return task, model


def test_lm_loss_equals_shifted_cross_entropy_with_ignored_labels(tiny_config):
    """TRAIN-1: loss is the mean CE over shifted, non-``-100`` targets.

    For several ignore patterns, ``train_step``'s loss equals
    ``F.cross_entropy(logits[:, :-1], labels[:, 1:], ignore_index=-100)`` exactly
    (same op on the same tensors) and ``metrics['ppl'] == exp(loss)``. This is
    the masking invariant that keeps padding/EOS slots out of the denominator;
    changing an ignored target can only matter through that target's own CE
    term, which ignore_index removes.
    """
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # tiny model: thread startup dominates the forward
    try:
        _run_masked_loss_checks(tiny_config)
    finally:
        torch.set_num_threads(previous_threads)


def _run_masked_loss_checks(tiny_config) -> None:
    task, model = _make_task_and_model(tiny_config)
    criterion = task.build_criterion()
    assert criterion.ignore_index == -100

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    label_patterns = (
        [1, 2, 3, 4, 5, 6],
        [1, -100, 3, -100, 5, 6],
        [-100, -100, 3, 4, 5, -100],
    )
    for labels in label_patterns:
        labels_tensor = torch.tensor([labels], dtype=torch.long)
        with torch.no_grad():
            loss, metrics = task.train_step((input_ids, labels_tensor), model, criterion)
            logits = model(input_ids)
        assert loss.shape == torch.Size([]), "train_step must return a scalar loss"
        assert torch.isfinite(loss)
        reference = functional.cross_entropy(
            logits[..., :-1, :].contiguous().view(-1, logits.size(-1)),
            labels_tensor[..., 1:].contiguous().view(-1),
            ignore_index=-100,
        )
        assert torch.equal(loss, reference), f"masked LM loss diverged for labels={labels}"
        assert math.isclose(float(metrics["ppl"]), math.exp(float(loss)), rel_tol=1e-6)

    # A length-1 sequence has no next-token target: refuse instead of returning 0.
    with pytest.raises(ValueError, match="sequence length must be > 1"):
        task.train_step((torch.tensor([[1]]), torch.tensor([[1]])), model, criterion)
