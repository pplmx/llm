"""Property tests for distributed topology validation, /v1/models created, RLHF observers, tokenizer hardening and streaming shard cursors.

Bugs (all ``example-guard`` records converted in round 60):

* ``31fa9b1b`` — ``DistributedConfig`` had no constraint on ``num_nodes`` or
  ``node_rank``: ``num_nodes <= 0`` was silently coerced to 1 by
  ``get_world_size``, and an out-of-range ``node_rank`` produced global ranks
  past ``world_size - 1`` so ``init_process_group`` hung. Bounds and a
  ``node_rank < num_nodes`` validator now reject these configs.
* ``4864b4e8`` — ``GET /v1/models`` omitted the ``created`` field the OpenAI
  SDK's ``Model`` type requires, so ``client.models.list()`` failed with a
  client-side ValidationError. The response now carries a stable
  ``_SERVER_STARTED_AT`` epoch timestamp.
* ``5f6257ec`` — custom-loop (PPO/RLHF) tasks deliberately leave
  ``engine.optimizer`` unset, but ``LRSchedulerCallback`` and
  ``TensorBoardLogger`` raise on ``None``. They now skip cleanly.
* ``54f7fb98`` — the tokenizer loader used ``torch.load(..., weights_only=False)``
  for user-supplied ``tokenizer.pt``, running arbitrary pickle payloads. It now
  uses ``weights_only=True`` with an allowlist of framework tokenizer classes.
* ``21054e51`` — only rank 0 persisted the streaming checkpoint, dropping
  every other rank's shard cursor so resume silently restarted from line 0;
  and resuming under a different ``world_size`` mixed incompatible shard
  arithmetic. State is now gathered across ranks and ``world_size`` is stamped
  and validated.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=3, deadline=None)
@given(num_nodes=st.sampled_from([0, -1, -5]))
def test_distributed_config_rejects_nonpositive_num_nodes(num_nodes: int) -> None:
    """num_nodes must be >= 1 so get_world_size cannot silently coerce it."""
    from pydantic import ValidationError

    from llm.training.core.config import DistributedConfig

    with pytest.raises(ValidationError):
        DistributedConfig(num_nodes=num_nodes)


@settings(max_examples=3, deadline=None)
@given(rank=st.sampled_from([-1, -3]))
def test_distributed_config_rejects_negative_node_rank(rank: int) -> None:
    """node_rank must be >= 0."""
    from pydantic import ValidationError

    from llm.training.core.config import DistributedConfig

    with pytest.raises(ValidationError):
        DistributedConfig(node_rank=rank)


@settings(max_examples=4, deadline=None)
@given(pair=st.sampled_from([(2, 2), (2, 5), (1, 1), (3, 7)]))
def test_distributed_config_rejects_node_rank_past_num_nodes(pair: tuple[int, int]) -> None:
    """node_rank >= num_nodes must be rejected by the model validator."""
    from pydantic import ValidationError

    from llm.training.core.config import DistributedConfig

    num_nodes, node_rank = pair
    with pytest.raises(ValidationError, match=r"outside the run|node_rank"):
        DistributedConfig(num_nodes=num_nodes, node_rank=node_rank)


@settings(max_examples=3, deadline=None)
@given(num_nodes=st.sampled_from([1, 2, 4]))
def test_distributed_config_accepts_valid_topologies(num_nodes: int) -> None:
    """Valid topologies (0 <= node_rank < num_nodes) must be accepted."""
    from llm.training.core.config import DistributedConfig

    for rank in range(num_nodes):
        cfg = DistributedConfig(num_nodes=num_nodes, node_rank=rank)
        assert cfg.num_nodes == num_nodes
        assert cfg.node_rank == rank


@settings(max_examples=3, deadline=None)
@given(extra=st.sampled_from([0, 1, 2]))
def test_models_endpoint_emits_created_field(extra: int) -> None:
    """/v1/models entries must carry a positive integer `created` field the SDK requires."""
    import asyncio

    from llm.serving.routers.health import list_models

    body = asyncio.run(list_models())
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    entry = body["data"][0]
    for field in ("id", "object", "created", "owned_by"):
        assert field in entry, f"/v1/models entry missing required field {field!r}: {entry}"
    assert isinstance(entry["created"], int)
    assert entry["created"] > 0
    _ = extra


@settings(max_examples=3, deadline=None)
@given(epoch=st.integers(min_value=0, max_value=3))
def test_lr_scheduler_callback_tolerates_missing_optimizer(epoch: int) -> None:
    """LRSchedulerCallback must no-op (not raise) when engine.optimizer is None."""
    from unittest.mock import MagicMock

    from llm.training.core.callbacks import LRSchedulerCallback

    engine = MagicMock()
    engine.optimizer = None
    engine.rank = 0
    engine.global_step = 0
    engine.config.logging.log_interval = 1
    cb = LRSchedulerCallback()
    cb.set_engine(engine)
    cb.on_train_step_end(epoch, 0, torch.tensor(1.0), {})
    cb.on_epoch_end(epoch, {"val_loss": 1.0})


@settings(max_examples=2, deadline=None)
@given(logs=st.sampled_from([{"avg_loss": 1.0}, {"val_loss": 0.5}]))
def test_tensorboard_logger_tolerates_missing_optimizer(logs: dict) -> None:
    """TensorBoardLogger.on_epoch_end must not raise when the engine has no optimizer."""
    from unittest.mock import MagicMock

    from llm.training.core.callbacks import TensorBoardLogger

    engine = MagicMock()
    engine.optimizer = None
    engine.rank = 0
    cb = TensorBoardLogger(log_dir="unused")
    cb.set_engine(engine)
    cb.on_epoch_end(0, logs)


@settings(max_examples=2, deadline=None)
@given(dummy=st.sampled_from([0, 1]))
def test_tokenizer_loader_refuses_malicious_pickle(dummy: int, tmp_path_factory) -> None:
    """A crafted tokenizer.pt must be refused without executing its __reduce__ payload."""
    import os
    import pickle

    from llm.runtime.tokenizer_factory import TokenizerFactory

    tmp_path = tmp_path_factory.mktemp("tok")
    marker = tmp_path / "pwned"
    payload = tmp_path / "evil.pt"

    class _Exploit:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    with payload.open("wb") as f:
        pickle.dump(_Exploit(), f)

    class _Cfg:
        tokenizer_type = "simple"
        tokenizer_path = str(payload)

    with pytest.raises(Exception, match=r"global|weights_only|load|Unpickling"):
        TokenizerFactory.from_serving_config(_Cfg())
    assert not marker.exists(), "malicious pickle executed code during tokenizer load"
    _ = dummy


@settings(max_examples=2, deadline=None)
@given(n=st.sampled_from([2, 3]))
def test_tokenizer_roundtrip_still_works_weights_only(n: int, tmp_path_factory) -> None:
    """Legitimate SimpleCharacterTokenizer pickles must still load under weights_only=True."""
    from llm.runtime.tokenizer_factory import TokenizerFactory
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    tmp_path = tmp_path_factory.mktemp("tok")
    tokenizer = SimpleCharacterTokenizer(["abc" * n])
    path = tmp_path / "tok.pt"
    torch.save(tokenizer, path)

    class _Cfg:
        tokenizer_type = "simple"
        tokenizer_path = str(path)

    loaded = TokenizerFactory.from_serving_config(_Cfg())
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode("abc" * n) == tokenizer.encode("abc" * n)


@settings(max_examples=3, deadline=None)
@given(world_size=st.sampled_from([1, 2, 3]))
def test_streaming_module_rejects_world_size_mismatch(world_size: int, tmp_path_factory) -> None:
    """StreamingTextDataModule must refuse a resumed checkpoint saved under another world_size."""
    from llm.data.modules.streaming import StreamingTextDataModule
    from llm.training.core.config import Config

    tmp_path = tmp_path_factory.mktemp("stream")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\n" * 5, encoding="utf-8")
    config = Config()
    config.data.dataset_path = str(corpus)
    config.data.max_seq_len = 8
    module = StreamingTextDataModule(config)
    module._world_size = world_size
    state = {"stream_world_size": world_size + 1, "stream_data": {}, "stream_source": {}}
    with pytest.raises(ValueError, match="world_size"):
        module.load_checkpoint_state(state)


@settings(max_examples=2, deadline=None)
@given(world_size=st.sampled_from([1, 2]))
def test_streaming_module_stamps_world_size_in_checkpoint_state(world_size: int, tmp_path_factory) -> None:
    """get_checkpoint_state must record the world_size the cursor layout was built for."""
    from llm.data.modules.streaming import StreamingTextDataModule
    from llm.training.core.config import Config

    tmp_path = tmp_path_factory.mktemp("stream")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\n" * 5, encoding="utf-8")
    config = Config()
    config.data.dataset_path = str(corpus)
    config.data.max_seq_len = 8
    module = StreamingTextDataModule(config)
    module._world_size = world_size
    state = module.get_checkpoint_state()
    assert state is not None
    assert state["stream_world_size"] == world_size
    assert "stream_data" in state
    _ = HealthCheck
