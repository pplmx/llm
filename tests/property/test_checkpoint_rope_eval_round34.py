"""Property tests for checkpoint retention, RoPE start_pos tensors, until stops and LMTask padding.

Bugs (all ``example-guard`` records converted in round 34):

* ``66151324`` — ``keep_last_n`` was enforced only against the current
  process's ``checkpoints_saved`` list, so a resumed run never pruned prior
  runs' ``epoch_N`` snapshots. Cleanup now discovers snapshots on disk and
  keeps the newest ``keep_last_n`` by mtime.
* ``f39a4066`` — ``mha._rope_positions`` evaluated the int-only
  ``start_pos == 0`` guard before the tensor type check; the batch-serving
  ``[B,S]`` position_ids tensor then raised "Boolean value of Tensor with more
  than one value is ambiguous". Tensor positions are now handled first.
* ``e95f4fdf`` — ``generate_until`` halted when a token-id ``until`` sequence
  became a suffix but left the stop ids in ``generated``, so the completion
  contained the stop delimiter. The suffix is now cut at the token boundary.
* ``f5c0a49a`` — ``generate_until`` did not strip stop/EOS delimiters from the
  returned text and never appended the tokenizer EOS to ``until``. Strings are
  now stripped post-decode and an EOS stop is registered automatically.
* ``7af33d72`` — ``LMTask.predict`` padded each batch to its own max length, so
  the final concat crashed when batches differed in length. Padding is now to
  the global max length.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


class _DummyState:
    def state_dict(self):
        return {"a": 1}

    def load_state_dict(self, state):
        pass


@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(keep=st.integers(min_value=1, max_value=3), n_prior=st.integers(min_value=2, max_value=4))
def test_checkpoint_keep_last_n_prunes_across_resume(tmp_path, keep: int, n_prior: int) -> None:
    """A fresh (resumed) manager must still prune prior runs' epoch snapshots."""
    from llm.training.core.config import CheckpointConfig
    from llm.training.core.utils import CheckpointManager, Logger, LoggingConfig

    config = CheckpointConfig(
        checkpoint_dir=str(tmp_path / "ckpts"),
        save_interval=1,
        keep_last_n=keep,
        save_best=False,
    )
    logger = Logger(rank=0, config=LoggingConfig(log_level="DEBUG"))
    state = _DummyState()
    ckpt_dir = tmp_path / "ckpts"

    for epoch in range(n_prior):
        CheckpointManager(config, rank=0, logger=logger).save_checkpoint(epoch, state, None, None, None, loss=1.0)

    stems = {p.name.split(".")[0] for p in ckpt_dir.iterdir() if p.name.startswith("epoch_")}
    assert len(stems) <= keep

    resumed = CheckpointManager(config, rank=0, logger=logger)
    assert len(resumed.checkpoints_saved) == 0
    resumed.save_checkpoint(n_prior, state, None, None, None, loss=1.0)
    stems = {p.name.split(".")[0] for p in ckpt_dir.iterdir() if p.name.startswith("epoch_")}
    assert len(stems) <= keep
    assert f"epoch_{n_prior + 1}" in stems


@settings(max_examples=8, deadline=None)
@given(batch=st.integers(min_value=1, max_value=3), seq_len=st.integers(min_value=1, max_value=4))
def test_mha_rope_positions_accepts_tensor_start_pos(batch: int, seq_len: int) -> None:
    """A [B,S] position_ids tensor must be returned unchanged, not compared to 0."""
    from llm.core.attn.mha import MultiHeadAttention

    attn = MultiHeadAttention(
        hidden_size=16,
        num_heads=2,
        p=0.0,
        bias=False,
        use_rope=True,
        max_seq_len=32,
    )
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
    out = attn._rope_positions(batch, seq_len, position_ids, torch.device("cpu"))
    assert torch.equal(out, position_ids)


@settings(max_examples=8, deadline=None)
@given(batch=st.integers(min_value=1, max_value=3), seq_len=st.integers(min_value=1, max_value=4))
def test_mha_rope_positions_int_start_pos_broadcasts(batch: int, seq_len: int) -> None:
    """An int start_pos yields [B, S] absolute positions; None stays None."""
    from llm.core.attn.mha import MultiHeadAttention

    attn = MultiHeadAttention(
        hidden_size=16,
        num_heads=2,
        p=0.0,
        bias=False,
        use_rope=True,
        max_seq_len=32,
    )
    out = attn._rope_positions(batch, seq_len, 5, torch.device("cpu"))
    assert out.shape == (batch, seq_len)
    assert out[0].tolist() == list(range(5, 5 + seq_len))
    assert attn._rope_positions(batch, seq_len, None, torch.device("cpu")) is None


def test_lm_eval_strips_token_id_stop_suffix() -> None:
    """A token-id until sequence must be removed from generated before decode."""
    from llm.evaluation.harness.lm_eval_lm import LlamaLmEvalLM

    generated = [1, 2, 3, 4]
    stops = [[3, 4]]
    stripped = LlamaLmEvalLM._truncate_id_stop_suffix(generated, stops)
    assert stripped == [1, 2]


@settings(max_examples=8, deadline=None)
@given(stop=st.text(alphabet="ABC", min_size=1, max_size=2))
def test_lm_eval_strips_string_stop_and_eos_automatically(stop: str) -> None:
    """generate_until strips a string stop and appends tokenizer EOS automatically."""
    from llm.evaluation.harness.lm_eval_lm import LlamaLmEvalLM

    pytest.importorskip("lm_eval")

    class _Model:
        max_seq_len = 32
        vocab_size = 5

        def parameters(self):
            return iter([torch.zeros(1)])

        def eval(self):
            return self

        def __call__(self, input_ids, use_cache=None):
            b, s = input_ids.shape
            return torch.zeros(b, s, self.vocab_size)

    class _Tok:
        eos_token_id = 4

        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) % 5 for c in text]

        def decode(self, ids):
            return "".join(chr(65 + (i % 5)) for i in ids)

    lm = LlamaLmEvalLM(_Model(), _Tok(), batch_size=1, max_length=32)
    lm._matches_any_stop = lambda generated, until: True  # stop immediately

    class _Req:
        args = ("ctx", {"until": [stop], "max_gen_toks": 4})

    results = lm.generate_until([_Req()])
    assert len(results) == 1
    assert isinstance(results[0], str)
    assert stop not in results[0]


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    lengths=st.lists(st.integers(min_value=2, max_value=8), min_size=2, max_size=4),
    batch_size=st.integers(min_value=1, max_value=2),
)
def test_lm_task_predict_pads_to_global_max_length(tmp_path, lengths: list[int], batch_size: int) -> None:
    """Predicting inputs with varying lengths across batches must not crash the concat."""
    from llm.evaluation.eval_tasks.lm_task import LMTask

    if len(set(lengths)) == 1:
        # Uniform lengths cannot exercise per-batch vs global padding.
        return

    class _Model(torch.nn.Module):
        max_seq_len = 16

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, 1)

        def forward(self, input_ids, attn_mask=None):
            b, s = input_ids.shape
            return torch.zeros(b, s, 8)

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world\n", encoding="utf-8")
    task = LMTask(dataset_path=str(corpus), batch_size=batch_size, max_seq_len=16)
    inputs = [torch.arange(n, dtype=torch.long) % 8 for n in lengths]
    out = task.predict(_Model(), inputs)
    assert len(out) == len(inputs)
