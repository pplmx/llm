"""Tests for BatchedGenerationBackend."""

import itertools
from unittest.mock import patch

import pytest
import torch

from llm.generation.backends import BatchedGenerationBackend, GenerationConfig
from llm.models.decoder import DecoderModel
from llm.serving.batch_engine import ContinuousBatchingEngine
from llm.serving.schemas import GenerationRequest
from tests.support.tokenizers import CharTokenizer, StubTokenizer


@pytest.mark.quick
def test_batched_backend_generate(tiny_model, device, stub_tokenizer):
    engine = ContinuousBatchingEngine(
        model=tiny_model.to(device),
        tokenizer=stub_tokenizer,
        device=device,
        max_batch_size=2,
    )
    backend = BatchedGenerationBackend(engine)
    output = backend.generate(
        model=engine.model,
        tokenizer=stub_tokenizer,
        prompt="hi",
        config=GenerationConfig(max_new_tokens=2, temperature=0.0),
    )
    assert output.startswith("hi")


@pytest.mark.quick
def test_engine_stream_request_respects_max_new_tokens(tiny_model, device, stub_tokenizer):
    engine = ContinuousBatchingEngine(
        model=tiny_model.to(device),
        tokenizer=stub_tokenizer,
        device=device,
        max_batch_size=2,
    )
    request = GenerationRequest(prompt="test", max_new_tokens=2)
    chunks = list(engine.stream_request(request))
    assert len(chunks) == 2


class _TinyVocabTokenizer:
    """Tokenizer whose ``decode`` rejects any id >= its ``vocab_size``.

    Simulates a padded model vocab (or a BPE/HF model served with a char
    tokenizer): the model may emit ids up to its own vocab, but only the
    first ``vocab_size`` are decodable — the regression shape.
    """

    vocab_size: int = 5
    pad_token_id: int = 0

    def encode(self, text: str) -> list[int]:
        return [1]

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for i in ids:
            if i >= self.vocab_size:
                raise KeyError(f"Token ID '{i}' not found in tokenizer vocabulary")
            out.append(chr(ord("a") + i))
        return "".join(out)


@pytest.mark.quick
def test_engine_stream_masks_undecodable_tail_vocab(tiny_model, device):
    """Batched engine must not sample a token the tokenizer cannot decode.

    Mirror of the eager/speculative regression (test_eager.py): the
    engine's ``_forward_and_sample`` used to mask only the pad token, so a
    padded-vocab model served with a smaller-vocab tokenizer sampled the tail
    id and ``_emit_tokens`` crashed with ``tokenizer.decode([id])`` ->
    KeyError mid-stream.
    """
    bs, seq, vocab = 1, 8, 100  # 100-wide model vocab, tokenizer only decodes 5
    logits = torch.full((bs, seq, vocab), -1.0)
    logits[0, :, 99] = 10.0  # greedy argmax lands on id 99 (>= tokenizer vocab)

    def _fixed_forward(*_args, **_kwargs):
        return logits, None

    engine = ContinuousBatchingEngine(
        model=tiny_model.to(device),
        tokenizer=_TinyVocabTokenizer(),
        device=device,
        max_batch_size=2,
    )
    with patch.object(engine.model, "forward", side_effect=_fixed_forward):
        chunks = list(engine.stream_request(GenerationRequest(prompt="p", max_new_tokens=2, temperature=0.0)))

    # Without the mask the first sampled id (99) would raise KeyError in
    # decode; with it the tail ids are -inf and the sampler picks a decodable
    # one, so the stream completes with text-only chunks.
    assert chunks, "batched stream must not crash on a padded-vocab model"
    for text in chunks:
        assert isinstance(text, str)


@pytest.mark.quick
def test_engine_rejects_prompt_exceeding_model_capacity(device):
    """The engine validates against the MODEL's positional capacity.

    A configured engine ``max_seq_len`` larger than the checkpoint's
    ``max_seq_len`` used to let a too-long request through ``add_request`` and
    crash in the positional-encoding range check mid-forward (serving
    deep-dive). The context bound must be ``min(engine window, model
    capacity)``.
    """
    model = DecoderModel(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=8,  # tiny positional capacity
        device=device,
    )
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=StubTokenizer(token_ids=[1, 2, 3]),  # 3-token prompts
        device=device,
        max_batch_size=2,
        max_seq_len=32,  # engine window is larger than the model's capacity
    )

    # 3 prompt tokens + 6 generated fit the window (32) but not the model (8).
    with pytest.raises(ValueError, match=r"model's context window is 8"):
        engine.add_request(GenerationRequest(prompt="x", max_new_tokens=6))


@pytest.mark.quick
def test_backend_threads_client_request_id_into_engine(tiny_model, device, stub_tokenizer):
    """: the client's request_id must reach the engine, so its
    duplicate-request-id protection works from the HTTP path
    (it was previously dropped at every layer between router and engine)."""
    engine = ContinuousBatchingEngine(
        model=tiny_model.to(device),
        tokenizer=stub_tokenizer,
        device=device,
        max_batch_size=2,
    )
    backend = BatchedGenerationBackend(engine)

    first = backend.stream(
        model=engine.model,
        tokenizer=stub_tokenizer,
        prompt="hi",
        config=GenerationConfig(max_new_tokens=5, temperature=0.0),
        request_id="client-abc",
    )
    assert next(first) is not None
    # The engine registered the sequence under the client-supplied id.
    assert engine.scheduler.get_sequence("client-abc") is not None, (
        "client request_id must thread into the engine's sequence key"
    )

    # A distinct request reusing the id is rejected by the engine — the
    # protection that used to be dead code from the HTTP layer.
    second = backend.stream(
        model=engine.model,
        tokenizer=stub_tokenizer,
        prompt="different",
        config=GenerationConfig(max_new_tokens=5, temperature=0.0),
        request_id="client-abc",
    )
    with pytest.raises(ValueError, match="already in use"):
        next(second)

    list(first)  # drain — the engine's finally-reap frees the slot


# --- constrained decoding must not be dropped on this backend ---------------
#
# ``EagerGenerationBackend`` forwards ``config.logits_processor``; the batched
# one built its ``GenerationRequest`` field by field and never copied it, so
# every structured-output request on this backend was sampled unconstrained —
# a 200 with prose. ``configs/serve_pretrained.yaml`` ships
# ``generation_backend: batched``, so that was the production path. The
# ContinuousBatchingEngine had no such field at all, which is why the drop was
# invisible: neither side had anything to disagree about.


def _engine_with(tokenizer, device, model):
    return ContinuousBatchingEngine(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_batch_size=2,
    )


@pytest.mark.quick
def test_batched_backend_applies_the_logits_processor(tiny_model, device):
    """A processor that pins one token must pin it through the batched path."""
    model = tiny_model.to(device)
    # A reversible tokenizer: ``StubTokenizer.decode`` returns one fixed
    # character for every id list, so it cannot show WHICH token came out.
    tokenizer = CharTokenizer()
    engine = _engine_with(tokenizer, device, model)
    backend = BatchedGenerationBackend(engine)
    pinned = 3
    calls = []

    def processor(logits, text_so_far):
        calls.append(text_so_far)
        masked = torch.full_like(logits, float("-inf"))
        masked[..., pinned] = logits[..., pinned]
        return masked

    output = backend.generate(
        model=engine.model,
        tokenizer=tokenizer,
        prompt="hi",
        config=GenerationConfig(max_new_tokens=4, temperature=0.0, logits_processor=processor),
    )

    assert calls, "the batched backend never invoked the logits processor"
    # ``pinned`` is 3, which decodes to ``#`` under CharTokenizer.
    expected = tokenizer.decode([pinned]) * 4
    assert output.endswith(expected), f"constrained decoding was ignored: generated {output!r}, expected {expected!r}"


@pytest.mark.quick
def test_the_processor_sees_the_text_generated_so_far(tiny_model, device):
    """The hook's contract is ``(logits, text_so_far)``; a processor that
    ignores the text cannot express a grammar, so the second argument must grow."""
    model = tiny_model.to(device)
    tokenizer = CharTokenizer()
    engine = _engine_with(tokenizer, device, model)
    backend = BatchedGenerationBackend(engine)
    seen = []

    def processor(logits, text_so_far):
        seen.append(text_so_far)
        return logits

    backend.generate(
        model=engine.model,
        tokenizer=tokenizer,
        prompt="hi",
        config=GenerationConfig(max_new_tokens=3, temperature=0.0, logits_processor=processor),
    )

    assert len(seen) == 3, f"the processor must run once per generated token, ran {len(seen)} times"
    assert seen[0] == "", "nothing had been generated before the first step"
    assert all(len(later) > len(earlier) for earlier, later in itertools.pairwise(seen)), (
        f"text_so_far did not grow across steps: {seen!r}"
    )


@pytest.mark.quick
def test_a_request_without_a_processor_is_unconstrained(tiny_model, device, stub_tokenizer):
    """The default path stays exactly as it was (no accidental masking)."""
    model = tiny_model.to(device)
    engine = _engine_with(stub_tokenizer, device, model)
    backend = BatchedGenerationBackend(engine)

    output = backend.generate(
        model=engine.model,
        tokenizer=stub_tokenizer,
        prompt="hi",
        config=GenerationConfig(max_new_tokens=4, temperature=0.0),
    )

    assert output.startswith("hi")


@pytest.mark.quick
def test_the_backend_forwards_the_processor_onto_the_engine_request():
    """The forwarding hop itself, independent of whether the engine honours it.

    A sentinel engine records the ``GenerationRequest`` the backend builds, so
    this pins the field copy directly: without it the engine receives ``None``
    and every structured-output request on this backend is sampled
    unconstrained. (The end-to-end tests above would still pass if the engine
    happened to pick the processor up another way, which is why the hop itself
    is asserted rather than only its effect.)
    """
    recorded: list = []

    class _SentinelEngine:
        def stream_request(self, request):
            recorded.append(request)
            yield ""

        def batch_generate_requests(self, requests):
            recorded.extend(requests)
            return ["" for _ in requests]

    backend = BatchedGenerationBackend(_SentinelEngine())  # type: ignore[arg-type]
    sentinel = lambda logits, text: logits  # noqa: E731 - a marker object, not a real processor

    list(
        backend.stream(
            model=None,  # type: ignore[arg-type] - the sentinel engine never forwards to a model
            tokenizer=None,  # type: ignore[arg-type]
            prompt="hi",
            config=GenerationConfig(max_new_tokens=2, temperature=0.0, logits_processor=sentinel),
        )
    )
    backend.batch_generate(
        model=None,  # type: ignore[arg-type]
        tokenizer=None,  # type: ignore[arg-type]
        prompts=["a", "b"],
        config=GenerationConfig(max_new_tokens=2, temperature=0.0, logits_processor=sentinel),
    )

    assert len(recorded) == 3, "the backend did not reach the engine for every request"
    assert all(request.logits_processor is sentinel for request in recorded), (
        "the batched backend dropped config.logits_processor; the eager backend forwards it"
    )


@pytest.mark.quick
def test_batched_backend_rejects_use_cache_false():
    """``use_cache=False`` must be refused, not silently ignored.

    ``BatchedGenerationBackend`` builds a ``GenerationRequest`` without a
    ``use_cache`` field and the continuous-batching engine always forwards
    ``use_cache=True``, so the knob was silently dropped: a caller asking for
    the no-cache path got a cached decode. The backend now rejects the request
    up front on both entry points, before it reaches the engine.
    """
    recorded: list = []

    class _SentinelEngine:
        def stream_request(self, request):
            recorded.append(request)
            yield ""

        def batch_generate_requests(self, requests):
            recorded.extend(requests)
            return ["" for _ in requests]

    backend = BatchedGenerationBackend(_SentinelEngine())  # type: ignore[arg-type]
    config = GenerationConfig(max_new_tokens=2, temperature=0.0, use_cache=False)

    with pytest.raises(ValueError, match="use_cache=False") as stream_error:
        list(backend.stream(model=None, tokenizer=None, prompt="hi", config=config))  # type: ignore[arg-type]
    assert "KV cache" in str(stream_error.value)

    with pytest.raises(ValueError, match="use_cache=False") as batch_error:
        backend.batch_generate(model=None, tokenizer=None, prompts=["a"], config=config)  # type: ignore[arg-type]
    assert "KV cache" in str(batch_error.value)

    assert recorded == [], "a rejected no-cache request must not reach the continuous-batching engine"


# --- the two backends must agree on logit_bias KEY TYPES -------------------
#
# `GenerationConfig.logit_bias` was annotated `dict[int, float]` while the
# batched backend builds a pydantic `GenerationRequest` typed `dict[str, float]`
# (JSON forces string keys on the wire). Three `cast(Any, ...)` calls papered
# over the mismatch, so it did not show up in type checking — but at runtime an
# int-keyed bias worked on eager and raised `ValidationError` on batched.
# Measured: `GenerationConfig(logit_bias={2: -100.0})` generated fine on eager
# and crashed on batched.


def _equivalence_model_and_tokenizers():
    """A model and tokenizer small enough to run both backends quickly."""
    import torch as _torch

    from llm.models.config import ModelConfig
    from llm.models.decoder import DecoderModel
    from llm.runtime.model_factory import decoder_kwargs_from_config
    from llm.tokenization.simple_tokenizer import SimpleCharacterTokenizer

    _torch.manual_seed(0)
    tokenizer = SimpleCharacterTokenizer(["abcdefghij"])
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        max_seq_len=32,
        dropout=0.0,
    )
    return DecoderModel(**decoder_kwargs_from_config(config)).eval(), tokenizer


@pytest.mark.parametrize(
    "logit_bias",
    [{2: -100.0}, {"2": -100.0}],
    ids=["int-keys", "str-keys"],
)
def test_logit_bias_works_on_both_backends_whatever_the_key_type(logit_bias):
    """A programmatic caller should not have to stringify token ids."""
    from llm.generation.backends import EagerGenerationBackend, GenerationConfig

    model, tokenizer = _equivalence_model_and_tokenizers()
    engine = _engine_with(tokenizer, "cpu", model)
    batched = BatchedGenerationBackend(engine)
    eager = EagerGenerationBackend()
    config = GenerationConfig(max_new_tokens=4, temperature=0.0, logit_bias=logit_bias)

    eager_text = eager.generate(model=model, tokenizer=tokenizer, prompt="ab", config=config)
    batched_text = batched.generate(model=model, tokenizer=tokenizer, prompt="ab", config=config)

    assert batched_text == eager_text, (
        f"the backends disagree on logit_bias {logit_bias!r}: eager {eager_text!r} vs batched {batched_text!r}"
    )


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {"max_new_tokens": 4, "temperature": 0.0},
        {"max_new_tokens": 4, "temperature": 0.0, "repetition_penalty": 3.0},
        {"max_new_tokens": 4, "temperature": 0.0, "frequency_penalty": 1.5},
        {"max_new_tokens": 4, "temperature": 0.0, "presence_penalty": 1.5},
        {"max_new_tokens": 4, "temperature": 0.0, "top_k": 1},
        {"max_new_tokens": 4, "temperature": 0.0, "logit_bias": {2: -100.0}},
    ],
    ids=["greedy", "repetition", "frequency", "presence", "top-k", "logit-bias"],
)
def test_eager_and_batched_agree_on_every_sampling_option(config_kwargs):
    """The two implementations of one interface must produce the same tokens.

    Each option is exercised with a real decode (not a stub that returns one
    fixed character), so a field the batched path drops changes the text rather
    than hiding behind an identical stub output.
    """
    from llm.generation.backends import EagerGenerationBackend, GenerationConfig

    model, tokenizer = _equivalence_model_and_tokenizers()
    engine = _engine_with(tokenizer, "cpu", model)
    batched = BatchedGenerationBackend(engine)
    eager = EagerGenerationBackend()
    config = GenerationConfig(**config_kwargs)

    eager_text = eager.generate(model=model, tokenizer=tokenizer, prompt="ab", config=config)
    batched_text = batched.generate(model=model, tokenizer=tokenizer, prompt="ab", config=config)

    assert batched_text == eager_text, (
        f"{config_kwargs} produced different text: eager {eager_text!r} vs batched {batched_text!r}"
    )
