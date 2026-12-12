"""DEF-9: the pipeline LM loss must reject invalid loss inputs.

A fully padded batch makes ``CrossEntropyLoss(ignore_index=-100)`` return NaN;
a non-positive/non-finite accumulation scale does the same. The serial LM task
fails loud on non-finite loss; ``lm_shift_loss`` now rejects the input contract
before the schedule can feed NaN into backward. The check is label/scale based,
not ``isfinite(loss)``: torch's pipeline metadata inference calls this loss with
empty inference targets whose logits are all NaN even for a healthy batch.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from llm.training.distributed.pipeline import lm_shift_loss

pytestmark = pytest.mark.quick


def test_all_ignored_labels_raise_before_cross_entropy() -> None:
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    logits = torch.randn(2, 4, 5)
    labels = torch.full((2, 4), -100, dtype=torch.long)

    with pytest.raises(ValueError, match="no valid next-token targets"):
        lm_shift_loss(logits, labels, criterion)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_accumulation_scale_raises(scale: float) -> None:
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    logits = torch.randn(2, 4, 5)
    labels = torch.tensor([[1, 2, -100, -100], [3, 4, 0, -100]])

    with pytest.raises(ValueError, match="scale must be finite and > 0"):
        lm_shift_loss(logits, labels, criterion, scale=scale)


def test_valid_loss_is_scaled_once() -> None:
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    logits = torch.randn(2, 4, 5)
    labels = torch.tensor([[1, 2, -100, -100], [3, 4, 0, -100]])

    unscaled = lm_shift_loss(logits, labels, criterion)
    scaled = lm_shift_loss(logits, labels, criterion, scale=4.0)

    assert torch.isfinite(scaled)
    assert torch.equal(scaled, unscaled / 4.0)
