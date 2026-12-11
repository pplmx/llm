"""Property tests for config/core guards added by five fix commits (round 5).

Bugs:

* ``844ac63c`` — ``attn_sparse`` accepted misspelled/missing parameters at config
  time and died with a bare ``TypeError`` inside the mask builder on the first
  batch (``{"kind": "streaming", "sink": 1, "window": 4}`` instead of
  ``num_sink`` / ``window_size``).
* ``1792148f`` — RoPE accepted an odd ``head_dim``; ``rotate_half`` pairs each
  dimension with its counterpart at ``dim/2``, which is undefined when odd.
* ``360e6ef6`` — the serving ``Sequence`` was missing the penalty/logit-bias/stop
  fields the batched backend needs, so a request carrying them was silently
  sampled without them.
* ``1e89fb28`` — ``drop_last=True`` with ``world_size > len(dataset)`` left every
  rank with a zero-sample sampler; the engine trained whole epochs on nothing
  and scored them 0.0 (save_best read that as a perfect loss).
* ``5fe7cf3a`` — DDP/FSDP silently degraded to a single process on CPU even with
  several ranks requested; the run reported a strategy it never used.
* ``3ef533e0`` — ``EvaluationCallback`` accepted ``eval_interval=0``; its
  ``global_step % eval_interval`` then raised ``ZeroDivisionError`` at the first
  recorded step.
* ``1efa9503`` — trace exporters defaulted the dummy input to ``(1, 32)`` even
  when the model's context window was shorter, failing with a positional-
  encoding range error that read as a user mistake.
"""

from __future__ import annotations

import inspect
import logging
import types

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from llm.core.attn.sparse import _SPARSE_BUILDERS
from llm.core.rope import RotaryPositionEmbedding
from llm.data.modules.map_base import SamplerMapDataModule
from llm.export._wrapper import clamp_input_shape
from llm.models.config import ModelConfig
from llm.serving.schemas import RequestState, Sequence
from llm.training.core.callbacks import EvaluationCallback
from llm.training.distributed.parallel import wrap_model_for_training

_SPARSE_CASES = st.sampled_from(
    [
        ("block_sparse", {"block_size": 2, "window_blocks": 1, "global_blocks": 1}),
        ("streaming", {"num_sink": 1, "window_size": 2}),
        ("longformer", {"window_size": 2}),
        ("bigbird", {"block_size": 2, "num_global_blocks": 1, "window_blocks": 1}),
    ]
)


@settings(max_examples=30, deadline=None)
@given(case=_SPARSE_CASES)
def test_sparse_attention_parameters_are_validated_at_config_time(case: tuple[str, dict[str, int]]) -> None:
    kind, params = case
    config = ModelConfig(attn_sparse={"kind": kind, **params})
    assert config.attn_sparse == {"kind": kind, **params}

    with pytest.raises(ValueError, match="does not accept"):
        ModelConfig(attn_sparse={"kind": kind, "bogus_param": 1, **params})

    signature = inspect.signature(_SPARSE_BUILDERS[kind])
    required = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty and parameter.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    if required:
        missing = {name: value for name, value in params.items() if name != required[0]}
        with pytest.raises(ValueError, match=r"requires|does not accept"):
            ModelConfig(attn_sparse={"kind": kind, **missing})

    with pytest.raises(ValueError, match="unknown attn_sparse kind"):
        ModelConfig(attn_sparse={"kind": "not-a-scheme"})


@settings(max_examples=40, deadline=None)
@given(dim=st.integers(min_value=1, max_value=32))
def test_rope_rejects_odd_head_dimensions(dim: int) -> None:
    if dim % 2:
        with pytest.raises(ValueError, match="even head_dim"):
            RotaryPositionEmbedding(dim, max_seq_len=8)
    else:
        embedding = RotaryPositionEmbedding(dim, max_seq_len=8)
        assert embedding.dim == dim
        assert embedding.inv_freq.numel() == dim // 2


@settings(max_examples=40, deadline=None)
@given(ids=st.lists(st.integers(min_value=0, max_value=100), min_size=0, max_size=6))
def test_sequence_carries_the_penalty_and_stop_fields(ids: list[int]) -> None:
    sequence = Sequence(request_id="r", prompt="p", input_ids=ids)
    assert sequence.status is RequestState.WAITING
    assert sequence.frequency_penalty == 0.0
    assert sequence.presence_penalty == 0.0
    assert sequence.logit_bias is None
    assert sequence.stop is None
    assert sequence.logits_processor is None
    assert sequence.total_len == len(ids)
    sequence.append_token_id(7)
    assert sequence.total_len == len(ids) + 1
    assert sequence.is_finished() is False
    configured = Sequence(request_id="r", prompt="p", input_ids=ids, presence_penalty=0.5, stop="</s>")
    assert configured.presence_penalty == 0.5
    assert configured.stop == "</s>"


@settings(max_examples=40, deadline=None)
@given(
    dataset_size=st.integers(min_value=0, max_value=50),
    sampler_size=st.integers(min_value=0, max_value=10),
    world_size=st.integers(min_value=1, max_value=8),
)
def test_an_empty_train_sampler_fails_loudly(dataset_size: int, sampler_size: int, world_size: int) -> None:
    module = types.SimpleNamespace(train_dataset=list(range(dataset_size)))
    sampler = list(range(sampler_size))
    if sampler_size == 0:
        with pytest.raises(ValueError, match="0 samples") as excinfo:
            SamplerMapDataModule._guard_nonempty_train_sampler(module, sampler, world_size)
        message = str(excinfo.value)
        assert str(dataset_size) in message
        assert str(world_size) in message
    else:
        SamplerMapDataModule._guard_nonempty_train_sampler(module, sampler, world_size)


def test_the_sampler_guard_requires_a_sized_dataset() -> None:
    module = types.SimpleNamespace(train_dataset=object())
    with pytest.raises(TypeError, match="sized"):
        SamplerMapDataModule._guard_nonempty_train_sampler(module, [0], 2)


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(world_size=st.integers(min_value=1, max_value=6), strategy=st.sampled_from(["ddp", "fsdp"]))
def test_ddp_fsdp_on_cpu_warns_when_ranks_are_lost(
    world_size: int, strategy: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Returning the bare model is correct; doing it silently is the bug."""
    caplog.clear()
    model = torch.nn.Linear(2, 2)
    with caplog.at_level(logging.WARNING):
        returned = wrap_model_for_training(
            model,
            parallel_strategy=strategy,
            device=torch.device("cpu"),
            world_size=world_size,
        )
    assert returned is model
    warned = [record for record in caplog.records if "SINGLE process" in record.getMessage()]
    assert bool(warned) is (world_size > 1)


@settings(max_examples=40, deadline=None)
@given(value=st.integers(min_value=-5, max_value=20))
def test_evaluation_callback_refuses_a_zero_interval(value: int) -> None:
    if value < 1:
        with pytest.raises(ValueError, match="eval_interval"):
            EvaluationCallback(None, eval_interval=value)
    else:
        assert EvaluationCallback(None, eval_interval=value).eval_interval == value


@settings(max_examples=60, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=8),
    seq_len=st.integers(min_value=1, max_value=64),
    capacity=st.one_of(st.none(), st.integers(min_value=-3, max_value=0), st.integers(min_value=1, max_value=32)),
)
def test_export_input_shape_is_clamped_to_the_model_context(batch: int, seq_len: int, capacity: int | None) -> None:
    model = types.SimpleNamespace(max_seq_len=capacity)
    clamped = clamp_input_shape(model, (batch, seq_len))
    if not isinstance(capacity, int) or capacity <= 0:
        assert clamped == (batch, seq_len)
    else:
        assert clamped == (batch, min(seq_len, capacity))


def test_the_export_wrapper_forwards_the_clamped_shape() -> None:
    """Unknown capacity (no attribute) must pass the caller's shape through."""
    assert clamp_input_shape(torch.nn.Linear(2, 2), (1, 32)) == (1, 32)
