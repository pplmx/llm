from typing import override

import torch
from torch.nn import functional

from llm.evaluation.metrics.base import BaseMetric


class PerplexityMetric(BaseMetric):
    """Perplexity metric for language modeling evaluation."""

    name = "perplexity"

    def __init__(self, ignore_index: int | None = -100) -> None:
        """Create the metric.

        Args:
            ignore_index: Token id to exclude from the loss (typically
                the tokenizer's ``pad_token_id`` or the LM ``-100``
                label mask used by ``TextDataset``). When set, positions
                whose label equals ``ignore_index`` are skipped so padded
                sequences are scored only over real tokens. Defaults to
                ``-100`` so the metric-name registry (which instantiates
                with no args) matches the documented contract in
                ``metrics/__init__.py`` and an all-ignored corpus yields
                the documented ``inf`` rather than NaN.
        """
        self.ignore_index = ignore_index

    @override
    def compute(self, predictions: torch.Tensor | list, references: torch.Tensor | list) -> dict:
        """Compute perplexity.

        Args:
            predictions: Logits tensor of shape (batch, seq, vocab). An
                EMPTY list is accepted and reports the documented ``inf``
                (see below); any other non-tensor fails loud rather than
                raising a bare ``AttributeError`` on ``.shape``.
            references: Target token IDs of shape (batch, seq). A list
                of equal-length token sequences is coerced to a tensor
                so the metric works through both :meth:`EvaluationRunner.run`
                (raw path) and :meth:`EvaluationRunner.evaluate`.

        Returns:
            Dictionary with perplexity score.  ``inf`` is returned when
            the batch is empty or no shift-targets are available (e.g.
            ``seq == 1``), since perplexity is undefined in those cases.
        """
        if not isinstance(predictions, torch.Tensor):
            if isinstance(predictions, list) and not predictions:
                # Empty eval split: ``LMTask.predict`` returns a zero-size
                # tensor, but a task whose ``predict`` returns raw rows (or a
                # caller passing ``[]``) reaches here with a plain list.
                # Perplexity is undefined, so report the documented ``inf`` —
                # the same answer the zero-size tensor path gives.
                return {"perplexity": float("inf")}
            raise TypeError(
                "perplexity predictions must be a torch.Tensor of shape "
                f"(batch, seq, vocab), got {type(predictions).__name__}; "
                "stack/cat the per-batch logits into one tensor first."
            )

        if not isinstance(references, torch.Tensor):
            # ``run()`` passes raw (non-tensor) references: LMTask yields
            # equal-length padded sequences, so a list of tensors stacks
            # cleanly; plain lists are coerced elementwise.
            if references and isinstance(references[0], torch.Tensor):
                references = torch.stack(references)
            else:
                try:
                    references = torch.as_tensor(references, dtype=torch.long)
                except (ValueError, TypeError) as exc:
                    # Ragged (ragged-nested-list) references raise torch's raw
                    # ValueError here; surface a clear metric-level error with
                    # the actual fix instead of an opaque stack trace deep in
                    # cross_entropy (eval deep-dive F1).
                    raise ValueError(
                        "perplexity references must be a rectangular tensor/list of token "
                        f"ids, got {type(references).__name__}; ragged sequences are not "
                        "supported — pad/truncate the references to equal length first."
                    ) from exc

        # A single-sequence reference (1-D) must broadcast to one batch row,
        # not crash on ``references.shape[1]`` below with an opaque IndexError.
        references = torch.atleast_2d(references)

        batch_size = predictions.shape[0]
        if batch_size == 0:
            return {"perplexity": float("inf")}

        _batch, _seq_len, vocab_size = predictions.shape

        # score exactly ``label_width`` positions,
        # start-aligned on BOTH sides. The old ``predictions[:, :-1]`` kept
        # every prediction row (untouched when predictions were WIDER than
        # the references) while the labels were clipped to ``label_width`` —
        # so narrower references raised a raw cross_entropy batch-mismatch
        # ValueError. Clipping the logits to the same window handles both
        # directions uniformly.
        label_width = max(min(references.shape[1] - 1, _seq_len - 1), 0)
        logits = predictions[:, :label_width, :].contiguous().view(-1, vocab_size)

        # ``LMTask.predict`` clamps inputs to the model's
        # context window (``min(max_seq_len, model.max_seq_len)``) while the
        # references are padded to the dataset's ``max_seq_len`` — for a
        # small-context model the predictions are *narrower* than the
        # references, so the naive ``references[:, 1:]`` yields more label
        # positions than logits rows and ``cross_entropy`` raises a shape
        # error mid-evaluation. Slice the labels to the prediction horizon;
        # the truncated tail was never scored anyway (implies 's
        # uniform windowing above).
        labels = references[:, 1 : 1 + label_width].contiguous().view(-1)

        if logits.shape[0] == 0 or labels.numel() == 0:
            return {"perplexity": float("inf")}

        if self.ignore_index is not None and labels.numel() > 0 and bool((labels == self.ignore_index).all().item()):
            # Every shift-target is ignored (e.g. a 1-token corpus whose
            # shifted labels are all -100): ``cross_entropy`` with
            # ``reduction='mean'`` and ``ignore_index`` averages over ZERO
            # valid elements and returns NaN. Return the documented
            # ``inf`` (undefined perplexity) instead — NaN would serialize
            # to JSON ``null`` and poison the report.
            return {"perplexity": float("inf")}

        if self.ignore_index is not None:
            loss = functional.cross_entropy(logits, labels, reduction="mean", ignore_index=self.ignore_index)
        else:
            loss = functional.cross_entropy(logits, labels, reduction="mean")
        perplexity = torch.exp(loss).item()

        return {"perplexity": perplexity}
