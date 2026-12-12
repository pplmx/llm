"""Property tests for MLP sizing, NTK RoPE, synthetic data and generation padding.

Bugs:

* ``17fe9af5`` — ``intermediate_size or 4 * hidden_size`` swallowed 0 (built a
  4x FFN while the user asked for 0) and a negative value reached ``nn.Linear``
  as torch's "negative dimension" error naming neither the parameter nor caller.
* ``fe9311eb`` — NTK-aware RoPE scaling simplified to ``base * 1**...``: the
  formula was a no-op, so every "NTK" model actually used the unscaled base.
* ``242cc9a6`` — ``SyntheticDataModule`` drew from the global torch RNG, which
  the DDP layer seeds per rank (``42 + rank``): every rank trained on different
  synthetic data at the same sampler index.
* ``ecab9aa8`` — the tokenizer marker fast path returned ``stoi[marker]`` for
  any marker string; a tokenizer whose corpus never registered ``<EOS>`` raised
  a bare ``KeyError: '<EOS>'`` instead of falling through to the contextual
  character-vocabulary error.
* ``bcf36d58`` — the eager batch path fed left-padded prompts to the model
  without an attention mask, so the pad columns (and their KV-cache entries)
  were attended: a batched row diverged from the same prompt generated alone.
"""

from __future__ import annotations

import functools

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm.core.mlp import MLP
from llm.core.rope import RotaryPositionEmbedding
from llm.data.modules.synthetic import SyntheticDataModule
from llm.generation.eager import batch_generate, stream_generate
from llm.models.decoder import DecoderModel
from llm.runtime.tokenizer_factory import DEFAULT_SIMPLE_CORPUS
from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer
from llm.training.core.config import Config, ModelConfig, TrainingConfig


@settings(max_examples=10, deadline=None)
@given(intermediate_size=st.sampled_from([0, -1, -32]))
def test_a_non_positive_intermediate_size_is_refused(intermediate_size: int) -> None:
    with pytest.raises(ValueError, match="intermediate_size"):
        MLP(8, intermediate_size=intermediate_size)


@settings(max_examples=10, deadline=None)
@given(intermediate_size=st.one_of(st.none(), st.integers(min_value=1, max_value=32)))
def test_a_positive_or_omitted_intermediate_size_builds(intermediate_size: int | None) -> None:
    mlp = MLP(8, intermediate_size=intermediate_size)
    expected = intermediate_size if intermediate_size is not None else 32
    assert mlp.intermediate_size == expected
    assert tuple(mlp(torch.randn(2, 8)).shape) == (2, 8)


@settings(max_examples=20, deadline=None)
@given(
    dim=st.sampled_from([4, 8, 16]),
    scaling_factor=st.floats(min_value=2.0, max_value=8.0),
)
def test_ntk_scaling_changes_the_inverse_frequencies(dim: int, scaling_factor: float) -> None:
    plain = RotaryPositionEmbedding(dim, max_seq_len=16)
    ntk = RotaryPositionEmbedding(dim, max_seq_len=16, scaling_type="ntk", scaling_factor=scaling_factor)
    assert not torch.allclose(ntk.inv_freq, plain.inv_freq), "NTK scaling was a no-op"

    exponent = -torch.arange(0, dim, 2, dtype=torch.float32) / (dim - 2)
    expected_ratio = torch.tensor(scaling_factor, dtype=torch.float32) ** exponent
    ratio = ntk.inv_freq / plain.inv_freq
    torch.testing.assert_close(ratio, expected_ratio, atol=1e-5, rtol=1e-5)


@settings(max_examples=10, deadline=None)
@given(scaling_factor=st.floats(min_value=0.1, max_value=1.0))
def test_ntk_scaling_below_one_leaves_the_base_unchanged(scaling_factor: float) -> None:
    plain = RotaryPositionEmbedding(8, max_seq_len=16)
    ntk = RotaryPositionEmbedding(8, max_seq_len=16, scaling_type="ntk", scaling_factor=scaling_factor)
    torch.testing.assert_close(ntk.inv_freq, plain.inv_freq)


def _synthetic_config(num_samples: int) -> Config:
    return Config(
        model=ModelConfig(vocab_size=8, hidden_size=8, num_layers=1, num_heads=1, max_seq_len=16),
        training=TrainingConfig(num_samples=num_samples),
    )


@settings(max_examples=10, deadline=None)
@given(
    num_samples=st.integers(min_value=2, max_value=8),
    seed_a=st.integers(min_value=0, max_value=1000),
    seed_b=st.integers(min_value=0, max_value=1000),
)
def test_synthetic_data_ignores_the_global_rng(num_samples: int, seed_a: int, seed_b: int) -> None:
    module = SyntheticDataModule(_synthetic_config(num_samples))
    torch.manual_seed(seed_a)
    module.setup()
    first_x, first_y = module.train_dataset.tensors  # type: ignore[union-attr]
    torch.manual_seed(seed_b)
    module.setup()
    second_x, second_y = module.train_dataset.tensors  # type: ignore[union-attr]
    torch.testing.assert_close(first_x, second_x)
    torch.testing.assert_close(first_y, second_y)
    assert tuple(first_x.shape) == (num_samples, 8)


@settings(max_examples=10, deadline=None)
@given(marker=st.sampled_from(["<EOS>", "<BOS>"]))
def test_declared_markers_keep_their_single_token_fast_path(marker: str) -> None:
    tokenizer = SimpleCharacterTokenizer(DEFAULT_SIMPLE_CORPUS)
    expected = tokenizer.eos_token_id if marker == "<EOS>" else tokenizer.bos_token_id
    assert expected is not None
    assert tokenizer.encode(marker) == [expected]


@settings(max_examples=10, deadline=None)
@given(marker=st.sampled_from(["<EOS>", "<BOS>"]))
def test_an_unregistered_marker_falls_through_to_the_contextual_error(marker: str) -> None:
    tokenizer = SimpleCharacterTokenizer(["a", "b"])
    with pytest.raises(KeyError) as excinfo:
        tokenizer.encode(marker)
    assert "Character" in str(excinfo.value), "an unregistered marker must use the contextual vocabulary error"


@functools.cache
def _tiny_tokenizer() -> SimpleCharacterTokenizer:
    return SimpleCharacterTokenizer(["a", "b"])


@functools.cache
def _tiny_model() -> DecoderModel:
    model = DecoderModel(
        vocab_size=_tiny_tokenizer().vocab_size,
        hidden_size=8,
        num_layers=1,
        num_heads=1,
        max_seq_len=16,
        device="cpu",
    )
    model.eval()
    # Make the pad embedding loud: if the left-pad mask is missing, the pad
    # keys measurably change the logits instead of being merely masked out.
    with torch.no_grad():
        model.embedding_layer.token_embeddings.weight[0].fill_(0.0)
        model.embedding_layer.token_embeddings.weight[_tiny_tokenizer().pad_token_id].fill_(8.0)
    return model


@settings(max_examples=12, deadline=None)
@given(extra=st.text(alphabet="ab", min_size=1, max_size=3), max_new_tokens=st.integers(min_value=1, max_value=2))
def test_a_left_padded_batch_row_matches_single_prompt_generation(extra: str, max_new_tokens: int) -> None:
    prompts = ["a", "ab" + extra]  # deliberately different lengths so one row is left-padded
    batched = batch_generate(
        _tiny_model(),
        _tiny_tokenizer(),
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_cache=True,
    )
    for prompt, row in zip(prompts, batched, strict=True):
        single = prompt + "".join(
            stream_generate(
                _tiny_model(),
                _tiny_tokenizer(),
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                use_cache=True,
            )
        )
        assert row == single, f"batched row for {prompt!r} diverged from the single-prompt path"


class _MaskSensitiveModel(torch.nn.Module):
    """Test double: emits token 1 when the row was told some columns are padding."""

    def __init__(self, vocab_size: int, max_seq_len: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: object = None,
        use_cache: bool = True,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (kv_caches, use_cache)
        batch, seq_len = input_ids.shape
        logits = torch.full((batch, seq_len, self.vocab_size), -10.0)
        if attn_mask is None:
            padding_visible = torch.zeros(batch, dtype=torch.bool)
        else:
            padding_visible = attn_mask.reshape(batch, -1).any(dim=-1)
        for row in range(batch):
            token = 1 if bool(padding_visible[row]) else 0
            logits[row, -1, token] = 10.0
        return logits


@settings(max_examples=10, deadline=None)
@given(extra=st.text(alphabet="ab", min_size=1, max_size=3))
def test_a_left_padded_batch_tells_the_model_which_columns_are_padding(extra: str) -> None:
    """The batch path must mask left pads; without the mask the model sees them as content."""
    tokenizer = SimpleCharacterTokenizer(["ab"])
    prompts = ["a", "ab" + extra]  # the first row is always left-padded in the batch
    rows = batch_generate(
        _MaskSensitiveModel(vocab_size=tokenizer.vocab_size),
        tokenizer,
        prompts,
        max_new_tokens=1,
        temperature=0.0,
        use_cache=False,
    )
    assert rows[0] == "ab", "the short row must be told its left-pad columns are padding"
    assert rows[1] == prompts[1] + "a"
