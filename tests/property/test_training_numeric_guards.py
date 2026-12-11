"""Property tests for non-finite training-side guards and the shifted next-token pair.

Bugs:

* ``distillation-temperature-finite`` (``a1950602``) — ``temperature=nan``
  passed ``temperature <= 0`` and returned a NaN loss; ``inf`` divided the
  logits to zero and also produced NaN.
* ``clip-max-norm-finite`` (``28622201``) — ``nan <= 0`` is False, so a NaN
  ``max_norm`` skipped the documented "no clip" return AND failed ``scale <
  1.0``, returning gradients unclipped while the caller believed clipping was
  on. Measured: ``max_norm=1e-8`` clips, ``max_norm=nan`` does not.
* ``lm-task-length-guards`` / ``distill-shifted-pair`` / ``grpo-shifted-log-probs``
  — four copies of the next-token shift; without it the model can drive the
  loss to ~0 by copying its own input. A length-1 sequence produced an empty
  shifted tensor and the helper returned 0.0 for every row, which makes DPO's
  implicit reward vanish while the run looks healthy.

The properties are functional: every non-finite value is refused, clipping
actually bounds the norm it promises to bound, and a teacher-forced batch whose
argmax is the NEXT token must score (near-)zero loss — which is only true when
the shift is applied.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.data.modules.text import TextDataModule
from llm.training.core.config import Config
from llm.training.distillation import DistillationLoss
from llm.training.distributed.zero import ZeroStage2Optimizer
from llm.training.tasks.distill_task import DistillationTask
from llm.training.tasks.grpo_task import GRPOTask
from llm.training.tasks.lm_task import LanguageModelingTask

_NON_FINITE = st.sampled_from([float("nan"), float("inf"), float("-inf")])


def _lm_task() -> LanguageModelingTask:
    config = Config()
    return LanguageModelingTask(config, TextDataModule(config))


@settings(max_examples=20, deadline=None)
@given(temperature=_NON_FINITE)
def test_distillation_temperature_must_be_finite(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        DistillationLoss(temperature=temperature)


@settings(max_examples=20, deadline=None)
@given(st.floats(min_value=0.05, max_value=30.0))
def test_a_finite_distillation_temperature_produces_a_finite_loss(temperature: float) -> None:
    criterion = DistillationLoss(temperature=temperature, alpha=0.5)
    student_logits = torch.tensor([[0.5, -0.25, 1.5], [0.1, 0.2, -0.3]])
    teacher_logits = torch.tensor([[0.4, -0.2, 1.2], [0.0, 0.3, -0.1]])
    labels = torch.tensor([2, 0])
    loss = criterion(student_logits, labels, teacher_logits=teacher_logits)
    assert torch.isfinite(loss).all()


@settings(max_examples=20, deadline=None)
@given(max_norm=_NON_FINITE)
def test_zero_clipping_refuses_a_non_finite_max_norm(max_norm: float) -> None:
    param = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    param.grad = torch.tensor([0.5, -0.5, 1.0])
    optimizer = ZeroStage2Optimizer(
        lambda params: torch.optim.SGD(params, lr=0.1),
        [param],
        rank=0,
        world_size=1,
    )
    with pytest.raises(ValueError, match="max_norm"):
        optimizer.clip_gradients_globally(max_norm)


@settings(max_examples=40, deadline=None)
@given(
    grads=st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=3,
    ),
    max_norm=st.floats(min_value=1e-3, max_value=100.0),
)
def test_zero_clipping_bounds_the_global_norm(grads: list[float], max_norm: float) -> None:
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in grads]
    for param, grad in zip(params, grads, strict=True):
        param.grad = torch.tensor([grad])
    optimizer = ZeroStage2Optimizer(
        lambda owned: torch.optim.SGD(owned, lr=0.1),
        params,
        rank=0,
        world_size=1,
    )
    original = [float(param.grad.item()) for param in params]
    norm = float(optimizer.clip_gradients_globally(max_norm).item())
    assert norm == pytest.approx(math.sqrt(sum(grad * grad for grad in grads)), rel=1e-5, abs=1e-6)
    clipped = [float(param.grad.item()) for param in params]
    clipped_norm = math.sqrt(sum(value * value for value in clipped))
    if norm > 1e-6:
        assert clipped_norm <= max_norm + 1e-4, f"gradients were not clipped: {clipped_norm} > {max_norm}"
    # One global factor: the direction of the gradient vector must survive.
    # Compare only entries large enough that float32 does not underflow them
    # (a subnormal gradient times a sub-1 factor can round to zero), and use the
    # largest entry to read the factor itself.
    significant = [
        (before, after)
        for before, after in zip(original, clipped, strict=True)
        if abs(before) > 1e-20 and abs(after) > 1e-20
    ]
    if significant:
        factor = significant[0][1] / significant[0][0]
        for before, after in significant:
            assert after / before == pytest.approx(factor, rel=1e-5, abs=1e-6)
            # float32 is the clip's working dtype; compare at that precision.
            assert after == pytest.approx(before * factor, rel=1e-5, abs=1e-4)


@settings(max_examples=30, deadline=None)
@given(
    vocab=st.integers(min_value=6, max_value=10),
    length=st.integers(min_value=2, max_value=5),
)
def test_lm_log_probs_refuse_a_single_token_sequence(vocab: int, length: int) -> None:
    task = _lm_task()
    logits = torch.randn(1, length, vocab)
    labels = torch.randint(0, vocab, (1, length))
    result = task._get_batch_logps(logits, labels)
    assert result.shape == (1,)
    assert torch.isfinite(result).all()
    with pytest.raises(ValueError, match="sequence length"):
        task._get_batch_logps(logits[:, :1], labels[:, :1])


@settings(max_examples=40, deadline=None)
@given(vocab=st.integers(min_value=5, max_value=8), length=st.integers(min_value=2, max_value=5))
def test_lm_log_probs_predict_the_next_token(vocab: int, length: int) -> None:
    """A batch whose argmax at position t is ``labels[t + 1]`` must score ~0.

    An unshifted helper gathers ``labels[t]`` from ``logits[t]`` and scores
    ``-20`` per token on this input, so the property pins the factorization.
    """
    labels = torch.randint(0, vocab - 1, (1, length))
    # Keep consecutive labels distinct so the shift is observable.
    for index in range(1, length):
        if labels[0, index] == labels[0, index - 1]:
            labels[0, index] = (labels[0, index] + 1) % (vocab - 1)
    logits = torch.full((1, length, vocab), -10.0)
    for index in range(length - 1):
        logits[0, index, labels[0, index + 1]] = 10.0
    task = _lm_task()
    loss = float(task._get_batch_logps(logits, labels).item())
    assert loss == pytest.approx(0.0, abs=1e-3), f"teacher-forced next-token log-prob was {loss}, not ~0"


@settings(max_examples=40, deadline=None)
@given(vocab=st.integers(min_value=5, max_value=8), length=st.integers(min_value=2, max_value=5))
def test_grpo_per_token_log_probs_read_the_next_id(vocab: int, length: int) -> None:
    ids = torch.randint(0, vocab, (1, length))
    for index in range(1, length):
        if ids[0, index] == ids[0, index - 1]:
            ids[0, index] = (ids[0, index] + 1) % vocab
    logits = torch.full((1, length, vocab), -10.0)
    for index in range(length - 1):
        logits[0, index, ids[0, index + 1]] = 10.0
    per_token = GRPOTask._per_token_log_probs(logits, ids)
    assert per_token.shape == (1, length - 1)
    assert float(per_token.max()) == pytest.approx(0.0, abs=1e-3)
    with pytest.raises(ValueError, match="sequence length"):
        GRPOTask._per_token_log_probs(logits[:, :1], ids[:, :1])


@settings(max_examples=40, deadline=None)
@given(
    vocab=st.integers(min_value=5, max_value=8),
    length=st.integers(min_value=2, max_value=5),
)
def test_distillation_shift_aligns_logits_with_the_next_label(vocab: int, length: int) -> None:
    logits = torch.randn(1, length, vocab)
    labels = torch.randint(0, vocab, (1, length))
    for index in range(1, length):
        if labels[0, index] == labels[0, index - 1]:
            labels[0, index] = (labels[0, index] + 1) % vocab
    config = Config()
    task = DistillationTask(config, TextDataModule(config))
    shift_logits, shift_labels = task._shifted(logits, labels)
    assert shift_logits.shape == (1, length - 1, vocab)
    assert shift_labels.shape == (1, length - 1)
    assert torch.equal(shift_logits, logits[:, :-1])
    assert torch.equal(shift_labels, labels[:, 1:])
    with pytest.raises(ValueError, match="sequence length"):
        task._shifted(logits[:, :1], labels[:, :1])
