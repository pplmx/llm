"""Property tests for GGUF empty tensors, ASR bounds, DPO prompts, GAE bootstrap and RoPE growth.

Bugs (all ``example-guard`` records converted in round 30):

* ``477f3d2f`` — ``GGUFWriter.add_tensor`` accepted a size-0 array; block-
  quantized serialization then divided ``0 // 0`` and raised a raw
  ``ZeroDivisionError``. Empty tensors are now rejected up front.
* ``27522b4c`` — the ASR codec maps token ``t`` to freq bin ``2 + t % (n_mels-2)``;
  the old bound allowed ``asr_vocab == n_mels - 1``, where the top token lands on
  bin 2 and decodes as 0. The exact-inversion bound is now ``<= n_mels - 2``.
* ``20433930`` — a DPO prompt already at ``max_seq_len`` left all-(-100)
  completion labels (an empty preference signal worth a constant log 2). Such
  rows are now dropped at load.
* ``8b07c295`` — max-length-truncated PPO episodes were treated as terminal
  (next value 0), deflating the final-token advantage; they now bootstrap from
  the critic's ``V(s_L)``.
* ``78a433d5`` — RoPE sized its cos/sin cache by the relative sequence length,
  so explicit absolute ``position_ids`` beyond ``max_seq_len`` raised
  ``IndexError``. The cache now grows to cover the indexed positions.
"""

from __future__ import annotations

import json
from pathlib import Path
from string import printable

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(shape=st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=2).map(tuple))
def test_gguf_writer_rejects_empty_tensors(tmp_path: Path, shape: tuple[int, ...]) -> None:
    """A zero-element tensor must fail with ValueError, not ZeroDivisionError."""
    from llm.export.gguf.writer import GGUFWriter

    empty = np.zeros((0, *shape), dtype=np.float32)
    writer = GGUFWriter(tmp_path / "empty.gguf")
    with pytest.raises(ValueError, match="empty"):
        writer.add_tensor("w", empty, "q8_0")


def test_gguf_writer_accepts_nonempty_quantizable_tensor(tmp_path: Path) -> None:
    """The empty guard must not reject a valid non-empty tensor."""
    from llm.export.gguf.writer import GGUFWriter

    writer = GGUFWriter(tmp_path / "ok.gguf")
    writer.add_tensor("w", np.zeros((32,), dtype=np.float32), "q8_0")


@settings(max_examples=10, deadline=None)
@given(
    n_mels=st.integers(min_value=4, max_value=24),
    extra=st.integers(min_value=0, max_value=6),
)
def test_asr_codec_bound_rejects_vocab_at_or_above_n_mels_minus_one(n_mels: int, extra: int) -> None:
    """asr_vocab >= n_mels-1 would corrupt the top token; the data module rejects it."""
    from llm.multimodal.data import MultimodalDataModule
    from llm.training.core.config import Config, DistributedConfig, ModelConfig, OptimizationConfig, TrainingConfig

    asr_vocab = n_mels - 1 + extra
    cfg = Config(
        model=ModelConfig(vocab_size=64, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16),
        training=TrainingConfig(batch_size=2, epochs=1, num_samples=2),
        optimization=OptimizationConfig(use_compile=False, use_amp=False, num_workers=0),
        distributed=DistributedConfig(parallel_strategy="ddp"),
    )
    module = MultimodalDataModule(
        cfg,
        modality="audio",
        audio_frames=64,
        audio_mels=n_mels,
        patch_size=8,
        vit_layers=1,
        vit_heads=2,
        train_encoder=True,
        audio_asr=True,
        asr_vocab=asr_vocab,
    )
    with pytest.raises(ValueError, match="asr_vocab"):
        module.setup()


@settings(max_examples=10, deadline=None)
@given(n_mels=st.integers(min_value=4, max_value=24))
def test_asr_codec_roundtrip_within_the_exact_bound(n_mels: int) -> None:
    """At vocab == n_mels-2, the codec roundtrips every valid token exactly."""
    from llm.multimodal.asr import spectrogram_to_tokens, tokens_to_spectrogram

    vocab = n_mels - 2
    tokens = torch.tensor([[1, max(1, vocab - 1)]], dtype=torch.long)
    spec = tokens_to_spectrogram(tokens, n_frames=8, n_mels=n_mels, slot_h=2, vocab_size=vocab)
    decoded = spectrogram_to_tokens(spec, n_tokens=2, slot_h=2, n_mels=n_mels)
    assert torch.equal(decoded, tokens)


@settings(max_examples=10, deadline=None)
@given(
    prompt_len=st.integers(min_value=1, max_value=12),
    completion_len=st.integers(min_value=1, max_value=6),
)
def test_dpo_dataset_drops_overlong_prompt_rows(
    tmp_path_factory: pytest.TempPathFactory, prompt_len: int, completion_len: int
) -> None:
    """A prompt reaching max_seq_len leaves no supervised completion; drop the row."""
    from llm.data.datasets.dpo import DPODataset
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    if prompt_len >= 20:
        return
    tokenizer = SimpleCharacterTokenizer([printable])
    tmp_path = tmp_path_factory.mktemp("dpo")
    path = tmp_path / "data.jsonl"
    row = {
        "prompt": "p" * (prompt_len + 20),
        "chosen": "c" * completion_len,
        "rejected": "r" * completion_len,
    }
    path.write_text(json.dumps(row) + "\n")
    dataset = DPODataset(file_path=path, tokenizer=tokenizer, max_seq_len=20)
    assert len(dataset) == 0


@settings(max_examples=10, deadline=None)
@given(
    values=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=5,
    ),
    terminal_value=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_ppo_gae_truncated_episode_bootstraps_from_terminal_value(values: list[float], terminal_value: float) -> None:
    """RolloutBuffer must forward the truncated flag + V(s_L) into GAE."""
    from llm.training.rlhf.rollout_buffer import RolloutBuffer

    vals = torch.tensor(values)
    prompt = torch.tensor([1, 2])
    response = torch.arange(3, 3 + len(values), dtype=torch.long)
    buffer = RolloutBuffer(gae_lambda=1.0, gamma=1.0, normalize_advantages=False)
    buffer.add(
        prompt_ids=prompt,
        response_ids=response,
        rewards=torch.tensor(0.5),
        old_log_probs=torch.zeros(len(values)),
        values=vals,
        truncated=True,
        terminal_value=torch.tensor(terminal_value),
    )
    buffer.compute_advantages()
    adv = buffer.samples[0].advantages

    # Independent recurrence reference: with gamma=lambda=1,
    #   delta_t = r_t + next_value - V_t,  A_t = delta_t + A_{t+1}.
    n = len(values)
    ref: list[float] = []
    for i in range(n):
        r = 0.5 if i == n - 1 else 0.0
        nxt = terminal_value if i == n - 1 else values[i + 1]
        ref.append(r + nxt - values[i])
    for i in range(n - 2, -1, -1):
        ref[i] += ref[i + 1]
    torch.testing.assert_close(adv, torch.tensor(ref), atol=1e-6, rtol=1e-6)


@settings(max_examples=10, deadline=None)
@given(
    dim=st.sampled_from([8, 16]),
    max_seq_len=st.integers(min_value=2, max_value=8),
    offset=st.integers(min_value=0, max_value=12),
)
def test_rope_grows_for_absolute_position_ids_beyond_max_seq_len(dim: int, max_seq_len: int, offset: int) -> None:
    """Explicit absolute position_ids past max_seq_len must not raise IndexError."""
    from llm.core.rope import RotaryPositionEmbedding

    rope = RotaryPositionEmbedding(dim=dim, max_seq_len=max_seq_len)
    q = torch.randn(1, 2, 2, dim)
    k = torch.randn(1, 2, 2, dim)
    position_ids = torch.tensor([[max_seq_len + offset, max_seq_len + offset + 1]])
    q_rot, k_rot = rope(q, k, position_ids)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert torch.isfinite(q_rot).all()
