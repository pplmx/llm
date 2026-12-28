"""Regression: speculative drafting stays inside the remaining token budget."""

from __future__ import annotations

import pytest

from llm.generation.speculative import speculative_generate
from tests.support.models import decoder_model_kwargs


class _PromptTokenizer:
    pad_token_id: int | None = 0
    eos_token_id: int | None = None
    vocab_size = 32

    def encode(self, text: str) -> list[int]:
        return [1] * len(text)

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(ord("a") + i) for i in ids)


@pytest.mark.parametrize(
    ("max_seq_len", "prompt_len", "budget", "gamma"),
    [(4, 1, 1, 5), (8, 6, 2, 5), (8, 1, 1, 10)],
)
def test_speculative_caps_draft_window_to_the_remaining_budget(max_seq_len, prompt_len, budget, gamma):
    """Drafting ``gamma`` candidates must not exceed ``max_new_tokens`` or the context.

    A round always drafted ``gamma`` candidates even when the remaining budget
    was smaller. Near the context limit the extra candidates pushed the
    draft/target forward past ``max_seq_len`` and raised ``ValueError: Sequence
    endpoint ... exceeds maximum sequence length ...`` for a request the eager
    backend served.
    """
    from llm.models.decoder import DecoderModel

    kwargs = decoder_model_kwargs(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_seq_len=max_seq_len,
        attn_impl="mha",
        mlp_impl="mlp",
        use_rope=False,
    )
    target = DecoderModel(**kwargs).eval()
    draft = DecoderModel(**kwargs).eval()

    output = list(
        speculative_generate(
            target,
            draft,
            _PromptTokenizer(),
            "x" * prompt_len,
            max_new_tokens=budget,
            gamma=gamma,
            temperature=0.0,
        )
    )

    assert len(output) == budget
