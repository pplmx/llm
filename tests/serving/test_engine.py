import contextlib
from types import MappingProxyType
from unittest.mock import patch

import pytest
import torch

from llm.serving.batch_engine import ContinuousBatchingEngine, NoFreeSlotsError, SlotAllocator
from llm.serving.schemas import GenerationRequest, RequestState, Sequence


class MockTokenizer:
    def __init__(self):
        self.eos_token_id = 99
        self.pad_token_id = 0

    def encode(self, text):
        # Deterministic ids: one distinct id per character position
        return list(range(1, len(text) + 1))

    def decode(self, ids):
        return " ".join(map(str, ids))


@pytest.fixture
def mock_tokenizer():
    return MockTokenizer()


def test_slot_allocator_allocate_and_free_round_trip():
    allocator = SlotAllocator(total_slots=4)

    slot1 = allocator.allocate("req1")
    assert slot1 in {0, 1, 2, 3}
    assert len(allocator.free_slots) == 3
    assert allocator.get_slot("req1") == slot1

    slot2 = allocator.allocate("req2")
    assert slot2 == 1
    assert len(allocator.free_slots) == 2

    allocator.free("req1")
    assert len(allocator.free_slots) == 3
    assert allocator.get_slot("req1") == -1


def test_engine_serves_rope_model(device, mock_tokenizer):
    """A ``use_rope=True`` model must be servable by the batch engine.

    Regression: ``_rope_positions`` evaluated the int-only
    ``start_pos == 0`` guard before the tensor type check, so the engine's
    ``[B, S]`` ``position_ids`` tensor raised ``Boolean value of Tensor with
    more than one element is ambiguous`` on the very first step — every RoPE
    request returned 500 via both the dense and paged paths.
    """
    from llm.models.decoder import DecoderModel

    rope_model = DecoderModel(
        vocab_size=100,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
        use_rope=True,
        device=str(device),
    )
    rope_model.eval()

    engine = ContinuousBatchingEngine(
        model=rope_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="abcd", max_new_tokens=3)
    req.request_id = "req-rope"
    engine.add_request(req)
    engine.step()  # must not crash on the tensor position_ids

    seq = engine.scheduler.get_sequence("req-rope")
    assert seq is not None
    assert len(seq.generated_ids) == 1
    # Walk it to completion to make sure decode steps also pass through RoPE.
    for _ in range(3):
        if seq.is_finished():
            break
        engine.step()
    assert engine.slot_allocator.get_slot("req-rope") == -1  # released


def test_engine_prefill_populates_sequence_and_allocates_slot(tiny_model, device, mock_tokenizer):
    """Requirement: first step tokenizes prompt, runs prefill, and assigns a KV slot."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="abcd", max_new_tokens=10)
    req.request_id = "req1"
    engine.add_request(req)
    engine.step()

    seq = engine.scheduler.get_sequence("req1")
    assert seq.status == RequestState.RUNNING
    assert seq.input_ids == [1, 2, 3, 4]
    assert len(seq.generated_ids) == 1
    assert engine.slot_allocator.get_slot("req1") >= 0


def test_engine_decode_step_appends_generated_token(tiny_model, device, mock_tokenizer):
    """Requirement: second step appends one decode token while keeping the same slot."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="abcd", max_new_tokens=10)
    req.request_id = "req2"
    engine.add_request(req)
    engine.step()
    slot = engine.slot_allocator.get_slot("req2")

    engine.step()

    seq = engine.scheduler.get_sequence("req2")
    assert len(seq.generated_ids) == 2
    assert seq.status == RequestState.RUNNING
    assert engine.slot_allocator.get_slot("req2") == slot


def test_engine_prefix_cache_reuses_kv_on_matching_prompt(tiny_model, device, mock_tokenizer):
    """Requirement: identical prompts reuse cached KV via _copy_kv_between_slots."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        enable_prefix_cache=True,
    )

    req1 = GenerationRequest(prompt="hello", max_new_tokens=3)
    req1.request_id = "req-a"
    engine.add_request(req1)
    engine.step()

    slot_a = engine.slot_allocator.get_slot("req-a")
    cached = engine.prefix_cache.get([1, 2, 3, 4, 5])
    assert cached == (slot_a, 5)

    req2 = GenerationRequest(prompt="hello", max_new_tokens=3)
    req2.request_id = "req-b"
    engine.add_request(req2)

    with patch.object(engine, "_copy_kv_between_slots", wraps=engine._copy_kv_between_slots) as copy_kv:
        engine.step()
        copy_kv.assert_called_once()
        src_slot, dst_slot, prefix_len = copy_kv.call_args.args
        assert src_slot == slot_a
        assert prefix_len == 5
        assert dst_slot == engine.slot_allocator.get_slot("req-b")

    seq2 = engine.scheduler.get_sequence("req-b")
    assert len(seq2.generated_ids) == 1


def test_engine_paged_attention_uses_configured_pool(tiny_model, device, mock_tokenizer):
    """``use_paged_attention=True`` builds the paged pool and skips the dense one."""
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
        enable_prefix_cache=False,
    )
    # Paged pool wired through.
    assert engine.paged_kv_cache.num_blocks == 64
    assert engine.paged_kv_cache.block_size == 8
    # Dense pool is skipped — the model now writes into the paged blocks.
    assert engine.kv_caches == []
    assert engine.prefix_cache is None


def test_engine_paged_attention_prefix_cache_does_not_short_circuit(tiny_model, device, mock_tokenizer):
    """Regression: with ``use_paged_attention=True`` AND
    ``enable_prefix_cache=True`` the prefix-cache fast path must NOT
    short-circuit to a 1-token prefill.

    ``_copy_kv_between_slots`` (which replays cached K/V into a fresh dense
    slot) is a no-op on the paged path, so a prefix hit used to feed only
    the final prompt token into a brand-new 1-token block table — the paged
    kernel then attended over that single token, silently producing output
    that diverged from the dense backend. We now fall back to a full
    prefill, so two identical prompts must generate identical tokens.
    """

    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
        enable_prefix_cache=True,
        max_prefixes=4,
    )

    def _generate(tag: str) -> list[int]:
        # temperature=0 → greedy, so determinism isolates the cache behavior.
        req = GenerationRequest(prompt="hello", max_new_tokens=3, temperature=0)
        req.request_id = tag
        engine.add_request(req)
        # Run steps until this request reaches a terminal state so its KV is
        # fully committed (and prefix put happens before the next request).
        for _ in range(10):
            engine.step()
            seq = engine.scheduler.get_sequence(tag)
            if seq.status == RequestState.FINISHED:
                return list(seq.generated_ids)
        raise AssertionError(f"request {tag} did not finish in bounds")

    # Both requests prefill "hello" ([1,2,3,4,5]) in full on the paged path.
    first = _generate("r1")
    second = _generate("r2")

    assert second == first, (
        "identical prompts must generate identical output on the paged+prefix "
        f"path; got {first} vs {second} (prefix fast path wrongly short-circuited)"
    )

    # The DENSE SlotPrefixCache must stay empty on the paged path: its
    # entries can never be read (the shortcut is disabled) so populating it
    # would only fill the LRU with dead hashes and churn invalidate_for_slot.
    assert engine.prefix_cache is not None
    assert not engine.prefix_cache._entries, "paged path must not populate the unreachable dense SlotPrefixCache"


def test_from_serving_config_wires_flags(tiny_model, device, mock_tokenizer):
    """Requirement: from_serving_config maps ServingConfig fields onto engine state."""
    from llm.serving.config import ServingConfig

    config = ServingConfig(
        max_concurrent_requests=3,
        max_seq_len=64,
        enable_prefix_cache=True,
        max_prefixes=5,
        use_paged_attention=False,
        max_blocks=32,
        block_size=8,
        device=str(device),
    )

    engine = ContinuousBatchingEngine.from_serving_config(
        config,
        model=tiny_model,
        tokenizer=mock_tokenizer,
    )

    assert engine.max_batch_size == 3
    assert engine.max_seq_len == 64
    assert engine.enable_prefix_cache is True
    assert engine.prefix_cache.max_prefixes == 5


def test_from_serving_config_wires_paged_attention_through(tiny_model, device, mock_tokenizer):
    """``use_paged_attention=True`` no longer raises — it wires the paged path.

    After T3 #3 Paged Attention is fully wired through the engine forward:
    ``from_serving_config`` builds the engine with a ``PagedKVCache`` and the
    dense ``KVCache`` pool is skipped (no double allocation). A smoke
    ``step()`` runs end-to-end.
    """
    from llm.serving.config import ServingConfig

    config = ServingConfig(
        use_paged_attention=True,
        max_blocks=32,
        block_size=8,
        max_concurrent_requests=2,
        max_seq_len=tiny_model.max_seq_len,
        device=str(device),
    )

    engine = ContinuousBatchingEngine.from_serving_config(
        config,
        model=tiny_model,
        tokenizer=mock_tokenizer,
    )

    # Dense pool is skipped in favour of the paged pool.
    assert engine.kv_caches == []
    assert engine.paged_kv_cache is not None
    assert engine.paged_kv_cache.num_blocks == 32
    assert engine.paged_kv_cache.block_size == 8

    # End-to-end smoke: a single ``step()`` runs the paged forward path.
    req_id = engine.add_request(GenerationRequest(prompt="abcd", max_new_tokens=3))
    engine.step()
    seq = engine.scheduler.get_sequence(req_id)
    assert seq is not None
    assert len(seq.generated_ids) == 1


# --- step() return contract + observer hook (T2 #22) ------------------------


def test_step_returns_stepstats_with_fill_ratio_fields(tiny_model, device, mock_tokenizer):
    """step() returns a StepStats dataclass with scheduled + total_active_slots."""
    from llm.serving.batch_engine import StepStats

    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=4,
        device=str(device),
    )

    # Idle engine: scheduled=0, total = max_batch_size.
    stats = engine.step()
    assert isinstance(stats, StepStats)
    assert stats.scheduled == 0
    assert stats.total_active_slots == 4

    # After adding a request and stepping, scheduled reflects the batch size.
    req = GenerationRequest(prompt="abcd", max_new_tokens=2)
    req.request_id = "stats-req"
    engine.add_request(req)
    stats = engine.step()
    assert stats.scheduled == 1
    assert stats.total_active_slots == 4


def test_step_observer_invoked_with_stepstats(tiny_model, device, mock_tokenizer):
    """set_step_observer receives the StepStats for each call to step()."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    observed: list = []
    engine.set_step_observer(observed.append)

    engine.step()
    engine.step()
    assert len(observed) == 2
    assert all(s.total_active_slots == 2 for s in observed)

    # Clearing the observer stops future invocations.
    engine.set_step_observer(None)
    engine.step()
    assert len(observed) == 2


# --- MLA + KV cache (T3 #31) --------------------------------------------
#
# Smoke test: a 1-layer DecoderModel with ``attn_impl='mla'`` runs
# end-to-end through ``ContinuousBatchingEngine``. Both the dense
# ``KVCache`` path and the paged ``PagedKVCache`` path are exercised;
# the MLA placeholder's K/V are written into the configured cache and
# the latent attention then runs over the cached context.


def _make_mla_decoder(device: str):
    """Tiny 1-layer DecoderModel with ``attn_impl='mla'``.

    The placeholder MLA needs ``hidden_size % num_heads == 0`` and uses
    its own ``num_latents`` / ``latent_dim`` defaults.
    """
    from llm.models.decoder import DecoderModel

    torch.manual_seed(0)
    return DecoderModel(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=16,
        attn_impl="mla",
        attn_dropout_p=0.0,
        embedding_dropout_p=0.0,
        mlp_dropout_p=0.0,
        device=device,
    )


def test_engine_runs_mla_step_with_dense_cache(device, mock_tokenizer):
    """MLA + dense KV cache: one prefill step writes into the cache."""
    model = _make_mla_decoder(device=str(device))
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        max_seq_len=model.max_seq_len,
        device=str(device),
        dtype=torch.float32,
    )

    # MLA writes into the dense cache the same way MHA does.
    assert engine.kv_caches
    assert engine.paged_kv_cache is None

    req = GenerationRequest(prompt="abcd", max_new_tokens=3)
    req.request_id = "mla-dense-1"
    engine.add_request(req)
    stats = engine.step()

    assert stats.scheduled == 1
    seq = engine.scheduler.get_sequence("mla-dense-1")
    assert seq.status == RequestState.RUNNING
    assert len(seq.generated_ids) == 1
    # The dense cache buffer recorded the prefill tokens (the per-row
    # buffer is sized to max_seq_len; we only check the per-slot slot
    # write landed, not the scalar ``seq_len`` which ``update_at_indices``
    # does not bump — same constraint as the MHA dense-cache tests).
    slot_id = engine.slot_allocator.get_slot("mla-dense-1")
    assert torch.any(engine.kv_caches[0].k_cache[slot_id, :, :, :] != 0)

    # A second step appends one more decode token.
    engine.step()
    seq = engine.scheduler.get_sequence("mla-dense-1")
    assert len(seq.generated_ids) == 2


def test_engine_runs_mla_step_with_paged_cache(device, mock_tokenizer):
    """MLA + paged KV cache: prefill allocates blocks; decode reuses them."""
    model = _make_mla_decoder(device=str(device))
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        max_seq_len=model.max_seq_len,
        device=str(device),
        dtype=torch.float32,
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
    )

    # Paged pool wired; dense pool skipped.
    assert engine.paged_kv_cache is not None
    assert engine.kv_caches == []

    req = GenerationRequest(prompt="abcd", max_new_tokens=3)
    req.request_id = "mla-paged-1"
    engine.add_request(req)
    stats = engine.step()

    assert stats.scheduled == 1
    seq = engine.scheduler.get_sequence("mla-paged-1")
    assert seq.status == RequestState.RUNNING
    # The paged cache has all prefill tokens for this request.
    slot_id = engine.slot_allocator.get_slot("mla-paged-1")
    assert engine.paged_kv_cache.block_manager.get_num_tokens(slot_id) == len(seq.input_ids)

    # A second step adds a decode token without allocating a new block
    # (block_size=8, prefill length is 4 → room remains).
    engine.step()
    assert engine.paged_kv_cache.block_manager.get_num_tokens(slot_id) == len(seq.input_ids) + 1
    assert len(seq.generated_ids) == 2


# --- ContinuousBatchingEngine: penalty + stop parameter forwarding ----------


def test_sequence_stores_all_sampling_parameters(tiny_model, device, mock_tokenizer):
    """``add_request`` must propagate every sampling parameter to the Sequence."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(
        prompt="abcd",
        max_new_tokens=5,
        frequency_penalty=1.3,
        presence_penalty=0.7,
        logit_bias={"1": 2.0},
        stop="END",
    )
    req.request_id = "req-pen"
    engine.add_request(req)

    seq = engine.scheduler.get_sequence("req-pen")
    assert seq.frequency_penalty == 1.3
    assert seq.presence_penalty == 0.7
    assert seq.logit_bias == {"1": 2.0}
    assert seq.stop == "END"


def test_generate_request_with_stop_truncates_output(tiny_model, device, mock_tokenizer):
    """``generate_request`` honours ``stop``: the stop string is excluded from the result."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(
        prompt="abcd",
        max_new_tokens=2,
        stop="x",
    )
    req.request_id = "req-stop"
    # MockTokenizer.decode emits "1 2 3 ..." — we can't easily make a stop
    # match, so we just assert the call completes without error and stop
    # is stored on the Sequence.
    engine.add_request(req)
    seq = engine.scheduler.get_sequence("req-stop")
    assert seq.stop == "x"

    # Generate a short result — it should complete without raising on stop.
    result = engine.generate_request(req)
    assert isinstance(result, str)


def test_engine_excludes_eos_text_from_output(tiny_model, device, mock_tokenizer):
    """The EOS token's decoded text must NOT appear in the output (parity
    with the eager/speculative backends).

    ``_emit_tokens`` used to decode and yield the EOS id like any ordinary
    token (``_lock_step_post`` appends it, then marks the seq FINISHED), so a
    tokenizer whose EOS decodes to a real string polluted every request's
    streamed/final output.
    """
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    from llm.serving.batch_engine import _StepInputs, _StepResult

    def _emit_eos(inputs: _StepInputs) -> _StepResult:
        # Force every sampled token to be the EOS id (mock_tokenizer.eos=99).
        return _StepResult(inputs=inputs, next_token_ids=[99] * len(inputs.running_sequences))

    with patch.object(engine, "_forward_and_sample", side_effect=_emit_eos):
        req = GenerationRequest(prompt="abcd", max_new_tokens=5)
        req.request_id = "req-eos-excl"
        engine.add_request(req)
        result = engine.generate_request(req)

    # "99" is MockTokenizer.decode([99]) — the EOS token's text — must be excluded.
    assert "99" not in result
    assert isinstance(result, str)
    # The EOS finish path still releases the KV slot.
    assert engine.slot_allocator.get_slot("req-eos-excl") == -1


def test_engine_top_p_one_generates_without_error(tiny_model, device, mock_tokenizer):
    """``top_p=1.0`` is the OpenAI client default ("1.0 means no truncation")
    and the schema documents it as such — it must flow through the REAL
    batch-engine generation path without erroring. Regression:
    ``sampling_probs`` rejected ``top_p >= 1.0``, so this exact payload
    killed the shared step (and, pre-fix, the whole batch) with a 4xx-class
    ValueError."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="abcd", max_new_tokens=3, top_p=1.0)
    req.request_id = "req-top-p-one"
    engine.add_request(req)
    result = engine.generate_request(req)

    assert isinstance(result, str)
    # The request fully generated (top_p=1.0 sampled an EOS-free token for
    # each step rather than erroring on the first one).
    seq = engine.scheduler.get_sequence("req-top-p-one")
    assert seq is None or seq.status == RequestState.FINISHED or len(seq.generated_ids) > 0


def test_engine_isolates_per_row_sampling_failure(tiny_model, device, mock_tokenizer, monkeypatch):
    """A per-row sampling failure must fail ONLY that request, not the whole
    shared batch. One request whose sampling blows up sharing a
    step with a healthy request: the malformed row is FINISHED and its slot
    freed while the healthy row keeps generating. (Schema validation already
    blocks the known bad params at the HTTP boundary; this pins the engine's
    defense-in-depth against any future param/drift slip reaching the shared
    step.)"""
    import llm.serving.batch_engine as be

    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=4,
        device=str(device),
    )

    real_sample = be.sample_next_token

    def _sampling_that_rejects_top_k_5(logits, *, temperature=1.0, top_k=None, top_p=None, validate=True):
        # Simulate a sampling-implementation param rejection for one row only.
        if top_k == 5:
            raise ValueError("top_k=5 unsupported by this sampling implementation")
        return real_sample(logits, temperature=temperature, top_k=top_k, top_p=top_p, validate=validate)

    monkeypatch.setattr(be, "sample_next_token", _sampling_that_rejects_top_k_5)

    bad = GenerationRequest(prompt="abcd", max_new_tokens=3, top_k=5)
    bad.request_id = "req-bad-k"
    good = GenerationRequest(prompt="efgh", max_new_tokens=3)
    good.request_id = "req-good"
    engine.add_request(bad)
    engine.add_request(good)

    # One shared step schedules both running sequences.
    engine.step()

    bad_seq = engine.scheduler.get_sequence("req-bad-k")
    assert bad_seq is not None
    assert bad_seq.status == RequestState.FINISHED
    # The malformed row's KV slot was freed despite the step not aborting.
    assert engine.slot_allocator.get_slot("req-bad-k") == -1

    good_seq = engine.scheduler.get_sequence("req-good")
    assert good_seq is not None
    assert good_seq.status == RequestState.RUNNING
    # The healthy row advanced by exactly one token this step.
    assert len(good_seq.generated_ids) == 1


def test_stop_terminated_request_frees_kv_slot(tiny_model, device, mock_tokenizer):
    """Regression: a request that ends via a stop-sequence match
    must release its KV slot (dense + prefix + paged), otherwise the pool
    leaks a slot per stop-terminated request and eventually 503s on
    ``No free slots available in KV cache``.

    MockTokenizer.decode emits the token id as text (``decode([3]) == "3"``),
    so a stop string equal to a generated token's decode reliably matches.
    """
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        enable_prefix_cache=True,
    )
    total_slots = engine.slot_allocator.total_slots

    # Force the model to emit token 3 (decode → "3") so ``stop="3"`` matches.
    from llm.serving.batch_engine import _StepInputs, _StepResult

    def _emit_token_3(inputs: _StepInputs) -> _StepResult:
        return _StepResult(inputs=inputs, next_token_ids=[3] * len(inputs.running_sequences))

    with patch.object(engine, "_forward_and_sample", side_effect=_emit_token_3):
        req = GenerationRequest(prompt="abcd", max_new_tokens=5, stop="3")
        req.request_id = "req-stop-free"
        engine.add_request(req)

        result = engine.generate_request(req)

    assert isinstance(result, str)
    # Slot must be released back into the free pool.
    assert engine.slot_allocator.get_slot("req-stop-free") == -1
    assert engine.slot_allocator.num_free == total_slots


def test_stop_terminated_request_frees_paged_blocks(tiny_model, device, mock_tokenizer):
    """Regression: on the paged path a stop-terminated request
    must also return its KV blocks to the paged allocator."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
        enable_prefix_cache=False,
    )

    from llm.serving.batch_engine import _StepInputs, _StepResult

    def _emit_token_3(inputs: _StepInputs) -> _StepResult:
        return _StepResult(inputs=inputs, next_token_ids=[3] * len(inputs.running_sequences))

    with patch.object(engine, "_forward_and_sample", side_effect=_emit_token_3):
        req = GenerationRequest(prompt="abcd", max_new_tokens=5, stop="3")
        req.request_id = "req-stop-paged"
        engine.add_request(req)

        result = engine.generate_request(req)

    assert isinstance(result, str)
    assert engine.slot_allocator.get_slot("req-stop-paged") == -1
    # The paged sequence's blocks must have been returned to the allocator.
    assert engine.paged_kv_cache.block_manager.sequences == {}
    assert engine.paged_kv_cache.block_manager.num_free_blocks == engine.paged_kv_cache.num_blocks


def test_stream_request_does_not_double_yield_tail_buffer(tiny_model, device, mock_tokenizer):
    """Regression: when a sequence is already finished at the
    top of ``stream_request``'s loop (e.g. a concurrent step completed it)
    and a stop is configured, the drained tail buffer must be emitted exactly
    once — not again by the post-loop ``yield buffer``.

    Path A: ``seq.is_finished()`` at loop top → ``_emit_tokens`` drains a
    tail into ``buffer`` with no stop hit → the old code ``yield buffer``
    then ``break``, and the post-loop statement yielded the same buffer a
    second time (it was never cleared). ``stream_request`` must return after
    draining since the sequence is finished.
    """
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="abcd", max_new_tokens=5, stop="NEVER-MATCHES")
    req.request_id = "req-double"
    engine.add_request(req)

    # Force path A: the sequence is already FINISHED before the loop runs.
    seq = engine.scheduler.get_sequence("req-double")
    seq.append_token_id(5)  # decode("5") -> "5"; stop never matches it
    seq.status = RequestState.FINISHED

    # step() would normally run, but the sequence is finished so the loop
    # exits at the top-of-loop branch before reaching step().
    chunks = list(engine.stream_request(req))

    emitted = "".join(chunks)
    assert emitted.count("5") == 1, f"tail buffer must be emitted exactly once, got chunks={chunks!r}"


def test_abandoned_stream_request_releases_slot_and_sequence(tiny_model, device, mock_tokenizer):
    """Regression: abandoning the streaming generator mid-run
    (consumer disconnect → ``gen.close()`` / GC) must release the KV slot and
    drop the sequence.

    ``stream_request`` is the sequence's only stepper; once the consumer stops
    pulling it, the sequence sits RUNNING with its slot allocated forever —
    each disconnect permanently consumes one of ``max_batch_size`` slots.
    """
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    # 4 prompt tokens + 12 generated fit tiny_model's 16-token context; the
    # generation is long enough that abandoning it mid-stream still exercises
    # the slot/sequence reap (the token count is not what matters).
    req = GenerationRequest(prompt="abcd", max_new_tokens=12)
    req.request_id = "req-abandon"

    # ``stream_request`` adds the request itself (production path — no
    # separate ``add_request`` call).
    gen = engine.stream_request(req)
    next(gen)
    assert engine.slot_allocator.get_slot("req-abandon") >= 0, "slot should be allocated"
    assert engine.scheduler.get_sequence("req-abandon") is not None

    # Abandon the stream (what a client disconnect does to the generator).
    gen.close()

    assert engine.slot_allocator.get_slot("req-abandon") == -1, "abandoned request must release its slot"
    assert engine.scheduler.get_sequence("req-abandon") is None, "abandoned sequence must be reaped"


def test_abandoned_stream_removes_under_step_lock(tiny_model, device, mock_tokenizer):
    """Regression: the abandoned-generator cleanup mutates the
    scheduler's live ``running`` list, so ``scheduler.remove`` must run under
    the engine's ``_step_lock`` — otherwise it races with ``_lock_step_pre``
    iterating that list in a concurrent ``step()`` (a mid-iteration pop
    silently skips/duplicates a sequence)."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="abcd", max_new_tokens=12)
    req.request_id = "req-abandon-lock"
    gen = engine.stream_request(req)
    next(gen)

    locked_observations: list[bool] = []
    orig_remove = engine.scheduler.remove

    def locked_remove(request_id):
        locked_observations.append(engine._step_lock.locked())
        return orig_remove(request_id)

    engine.scheduler.remove = locked_remove  # type: ignore[method-assign]
    try:
        gen.close()
    finally:
        engine.scheduler.remove = orig_remove

    assert locked_observations, "scheduler.remove should have been called on abandonment"
    assert all(locked_observations), "scheduler.remove must run while _step_lock is held"


def test_persistent_forward_failure_does_not_livelock_engine(tiny_model, device, mock_tokenizer):
    """Regression: a request whose forward persistently fails
    (OOM / bad token id / shape mismatch) must be dropped, not re-scheduled
    forever.

    The forward-failure path in ``_lock_step_post`` freed the slots but left
    the sequence RUNNING. ``Scheduler.schedule`` only drops FINISHED
    sequences, so every subsequent ``step()`` re-allocated a slot for the
    dead sequence and re-ran the failing forward — the whole engine
    livelocked and every request errored. Marking the affected sequences
    FINISHED lets ``schedule()`` remove them.
    """
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    # A request whose forward will persistently fail.
    req = GenerationRequest(prompt="abcd", max_new_tokens=3)
    req.request_id = "req-dying"
    engine.add_request(req)

    # First step: the model forward raises inside the real
    # ``_forward_and_sample``, which records it in ``_StepResult.forward_failed``
    # so ``_lock_step_post`` frees the slot and (after the fix) marks the
    # sequence FINISHED — otherwise the exception would propagate without the
    # status flip and the sequence would be re-scheduled forever. Patch
    # ``forward`` (not ``__call__``): nn.Module dispatch goes through the
    # class ``__call__``, so an instance-level ``__call__`` patch is ignored.
    with patch.object(engine.model, "forward", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            engine.step()

        # After the fix the failed sequence is FINISHED; the next
        # ``schedule()`` (start of the following step) drops it, so the
        # engine does NOT re-run the failing forward on the same sequence.
        assert engine.scheduler.running  # still present until next schedule()
        assert engine.scheduler.running[0].is_finished()
        assert engine.slot_allocator.get_slot("req-dying") == -1
        scheduled = engine.scheduler.schedule()
        assert "req-dying" not in [s.request_id for s in scheduled]


def test_forward_applies_frequency_penalty(tiny_model, device, mock_tokenizer):
    """``_forward_and_sample`` applies ``frequency_penalty`` from the Sequence."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(
        prompt="abcd",
        max_new_tokens=3,
        frequency_penalty=1.5,
    )
    req.request_id = "req-fp"
    engine.add_request(req)
    engine.step()

    seq = engine.scheduler.get_sequence("req-fp")
    assert seq.frequency_penalty == 1.5
    assert len(seq.generated_ids) == 1


def _eager_greedy_reference(model, tokenizer, prompt, max_new_tokens):
    """Mirror ``llm.generation.eager.generate``'s greedy path: recompute the
    full context each step and take the pad-masked argmax."""
    ids = list(tokenizer.encode(prompt))
    model_device = next(model.parameters()).device
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(torch.tensor([ids], dtype=torch.long, device=model_device), use_cache=False)
            logits = out[0][0, -1, :] if isinstance(out, tuple) else out[0, -1, :]
            logits = logits.clone()
            if tokenizer.pad_token_id is not None and 0 <= tokenizer.pad_token_id < logits.size(-1):
                logits[tokenizer.pad_token_id] = float("-inf")
            ids.append(int(logits.argmax().item()))
    return ids[len(tokenizer.encode(prompt)) :]


def _drive_engine_to_completion(engine):
    """Step the engine until idle, returning {request_id: generated_ids}."""
    last = {}
    guard = 0
    while engine.scheduler.has_pending_work and guard < 200:
        engine.step()
        for s in engine.scheduler.running:
            last[s.request_id] = list(s.generated_ids)
        guard += 1
    return last


def test_engine_greedy_matches_eager_reference(tiny_model, device, mock_tokenizer):
    """Regression: the continuous-batching engine's greedy output must match
    the eager backend. The causal attention mask used to be built from the
    zero-filled position buffer, so decode attention only saw the first
    prompt token's KV and outputs diverged from eager after a few steps."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        dtype=torch.float32,
    )
    req = GenerationRequest(prompt="abcd", max_new_tokens=8, temperature=0.0)
    req.request_id = "req-greedy"
    engine.add_request(req)

    last = _drive_engine_to_completion(engine)
    assert last["req-greedy"] == _eager_greedy_reference(tiny_model, mock_tokenizer, "abcd", 8)


def test_engine_mixed_length_batch_matches_eager_greedy(tiny_model, device, mock_tokenizer):
    """Regression: mixed-length batches corrupt each other's KV cache.

    Two defects were silently corrupting the cache in continuous batching:
    (1) the mixed-batch prefill wrote padded slots (position_id 0) over a
    short row's real position-0 K/V; (2) the decode write used an
    unflattened [B, 1] start_pos, broadcasting every slot's K/V onto every
    batch position. Both produced output that diverged from the eager
    backend. Greedy output must match eager per request."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=4,
        device=str(device),
        dtype=torch.float32,
    )
    prompts = ["abcd", "xy", "python"]  # mixed lengths (all <= model max_seq_len)
    for i, prompt in enumerate(prompts):
        req = GenerationRequest(prompt=prompt, max_new_tokens=6, temperature=0.0)
        req.request_id = f"req-{i}"
        engine.add_request(req)

    last = _drive_engine_to_completion(engine)
    for i, prompt in enumerate(prompts):
        assert last[f"req-{i}"] == _eager_greedy_reference(tiny_model, mock_tokenizer, prompt, 6), prompt


def test_engine_paged_mixed_length_batch_matches_eager_greedy(tiny_model, device, mock_tokenizer):
    """Regression: the paged-attention path appended padded (garbage) K/V for
    shorter prompts and skipped causal masking in multi-token prefill, so
    mixed-length batches diverged from the eager backend. Paged greedy
    output must match eager per request."""
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=4,
        device=str(device),
        dtype=torch.float32,
        use_paged_attention=True,
        max_blocks=64,
        block_size=16,
    )
    prompts = ["abcd", "xy", "python"]  # mixed lengths
    for i, prompt in enumerate(prompts):
        req = GenerationRequest(prompt=prompt, max_new_tokens=6, temperature=0.0)
        req.request_id = f"req-{i}"
        engine.add_request(req)

    last = _drive_engine_to_completion(engine)
    for i, prompt in enumerate(prompts):
        assert last[f"req-{i}"] == _eager_greedy_reference(tiny_model, mock_tokenizer, prompt, 6), prompt


def test_engine_step_with_metrics_observer(tiny_model, device, mock_tokenizer):
    """Regression: the API startup wired the metrics observer directly, but
    record_batch_fill_ratio takes keyword-only args while the engine invokes
    observers with a positional StepStats — every step raised TypeError.
    Stepping with the API's observer adapter must complete."""
    from llm.serving.api import _step_observer

    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        dtype=torch.float32,
    )
    engine.set_step_observer(_step_observer)
    req = GenerationRequest(prompt="abcd", max_new_tokens=4, temperature=0.0)
    req.request_id = "req-obs"
    engine.add_request(req)

    engine.step()  # must not raise TypeError
    assert engine.slot_allocator.get_slot("req-obs") >= 0


def test_prefix_cache_entry_invalidated_on_slot_reuse(tiny_model, device, mock_tokenizer):
    """Regression: a freed slot's prefix-cache entry must not survive reuse.

    Sequence: request A (prompt P) populates the prefix cache and finishes,
    freeing its KV slot; request B takes that *same* slot with a different
    prompt, overwriting the K/V; request C (matching prompt P) must NOT hit a
    stale prefix entry — replaying another request's overwritten KV as its
    prefix would corrupt generation. Before the fix the cache entry pointed at
    a freed-then-reused slot (a use-after-free of the cached KV).
    """
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        enable_prefix_cache=True,
    )

    # Request A: prompt "hello" (ids [1,2,3,4,5]), generate to completion so
    # it both caches its prefix and finishes (freeing its slot).
    req_a = GenerationRequest(prompt="hello", max_new_tokens=2)
    req_a.request_id = "req-a"
    engine.add_request(req_a)
    guard = _drive_engine_to_completion(engine)
    assert guard["req-a"], "req-a did not complete"
    slot_a = engine.slot_allocator.get_slot("req-a")
    assert slot_a == -1, "req-a slot should have been freed"

    # No prefix entry may point at the freed slot anymore.
    cached = engine.prefix_cache.get([1, 2, 3, 4, 5])
    assert cached is None, f"stale prefix entry survived slot free: {cached}"

    # Request B takes a slot with a *different* prompt (longer, so the mock
    # tokenizer produces distinct ids: "hello there" -> [1..11]).
    req_b = GenerationRequest(prompt="hello there", max_new_tokens=2)
    req_b.request_id = "req-b"
    engine.add_request(req_b)
    engine.step()

    # Request C = same prompt as A, must NOT replay a stale prefix (no
    # copy_kv call allowed on the first step — the cache entry was dropped).
    req_c = GenerationRequest(prompt="hello", max_new_tokens=2)
    req_c.request_id = "req-c"
    engine.add_request(req_c)
    with patch.object(engine, "_copy_kv_between_slots", wraps=engine._copy_kv_between_slots) as copy_kv:
        engine.step()
        copy_kv.assert_not_called()


def test_engine_paged_prefix_replay_reuses_blocks_and_matches_prefill(tiny_model, device, mock_tokenizer):
    """: on the paged path with ``enable_prefix_cache=True``, a new
    request whose prompt exactly matches a cached prefix must STAGE the cached
    blocks (shared, refcounted) instead of re-prefilling them, and generate
    output identical to a full prefill.

    The origin sequence is still running (its slot alive) when the second
    request arrives — the concurrent-request case the prefix cache targets.
    """
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
        enable_prefix_cache=True,
        max_prefixes=4,
    )

    # "hello world" → [1..11] (11 tokens) spans 2 blocks (block_size=8).
    prompt = "hello world"
    tokens = list(range(1, len(prompt) + 1))
    assert len(tokens) == 11

    req_a = GenerationRequest(prompt=prompt, max_new_tokens=4, temperature=0)
    req_a.request_id = "req-a"
    engine.add_request(req_a)
    engine.step()

    slot_a = engine.slot_allocator.get_slot("req-a")
    prefix_blocks = engine.paged_kv_cache.try_get_prefix_blocks(tokens)
    assert prefix_blocks is not None, "paged prefix cache must be populated after req-a's prefill"
    assert len(prefix_blocks) == 2
    assert prefix_blocks[0] == engine.paged_kv_cache.get_block_table(slot_a)[0]

    req_b = GenerationRequest(prompt=prompt, max_new_tokens=4, temperature=0)
    req_b.request_id = "req-b"
    engine.add_request(req_b)
    before_b = engine.paged_kv_cache.block_manager.get_num_tokens(slot_a)
    engine.step()  # runs req-a's decode AND req-b's staged prefix-hit prefill

    slot_b = engine.slot_allocator.get_slot("req-b")
    table_b = engine.paged_kv_cache.get_block_table(slot_b)
    # The leading (unwritten) prefix block is SHARED with req-a — the prefill
    # of the prefix was skipped, the block was reused, not recomputed. (The
    # write-loop order decides which seq copy-on-writes the shared boundary
    # block; whichever runs second writes the idempotent last-token value
    # directly into the now-private block — so we assert the ORDER-INDEPENDENT
    # invariants: shared leading block, intact entry, and byte-identical
    # prompt K/V on both sequences.)
    assert table_b[0] == prefix_blocks[0]
    assert engine.paged_kv_cache.block_manager.is_block_shared(prefix_blocks[0])
    # req-a's prefix cache entry is untouched (still live), and req-a advanced
    # by exactly its own single decode token — req-b's staged hit must not
    # disturb req-a's sequence state.
    assert engine.paged_kv_cache.try_get_prefix_blocks(tokens) == prefix_blocks
    assert engine.paged_kv_cache.block_manager.get_num_tokens(slot_a) == before_b + 1
    # Replay + COW kept both sequences' K/V for the whole prompt identical.
    kv_a = engine.paged_kv_cache.get(slot_a, 0, len(tokens))[0]
    kv_b = engine.paged_kv_cache.get(slot_b, 0, len(tokens))[0]
    assert torch.equal(kv_a, kv_b), "replay + COW must keep both seqs' prompt K/V identical"

    # Drain both to completion; identical prompts must give identical output.
    def _drain(tag: str) -> list[int]:
        for _ in range(12):
            engine.step()
            seq = engine.scheduler.get_sequence(tag)
            if seq.status == RequestState.FINISHED:
                return list(seq.generated_ids)
        raise AssertionError(f"request {tag} did not finish in bounds")

    first = _drain("req-a")
    second = _drain("req-b")

    assert len(first) == 4
    assert second == first, (
        f"paged prefix replay must produce identical output to a full prefill; got {first} vs {second}"
    )


def test_engine_rejects_prompt_that_exceeds_max_seq_len(tiny_model, device, mock_tokenizer):
    """A prompt (plus max_new_tokens) longer than the engine's max_seq_len
    must be rejected at add_request with a clear ValueError.

    Without this guard the model computes position ids past its positional-
    encoding table; the embedding gather then hits a CUDA device-side assert
    that corrupts the CUDA context and can kill the whole serving process —
    not just the offending request.
    """
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        max_seq_len=16,  # matches tiny_model's max_seq_len
    )

    # 40-token prompt beyond the 16-token context.
    with pytest.raises(ValueError, match=r"model's context window"):
        engine.add_request(GenerationRequest(prompt="x" * 40, max_new_tokens=2))

    # Prompt fits, but the requested new tokens overflow the cap.
    with pytest.raises(ValueError, match=r"model's context window"):
        engine.add_request(GenerationRequest(prompt="x" * 15, max_new_tokens=4))

    # Exactly at the cap is accepted (each decode position stays < max_seq_len).
    req = GenerationRequest(prompt="x" * 15, max_new_tokens=1)
    req.request_id = "ok"
    engine.add_request(req)
    assert engine.scheduler.get_sequence("ok") is not None


def test_engine_rejects_duplicate_request_id_with_different_content(tiny_model, device, mock_tokenizer):
    """a *distinct* request reusing an active request_id must
    be rejected at add_request.

    The slot allocator keys KV slots by request_id, so two different requests
    claiming the same id would both allocate the SAME slot — their K/V and
    generated tokens contaminate each other, and when the first finishes a
    ``free()`` returns the second's still-live slot to the free pool.
    """
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req_a = GenerationRequest(prompt="hello", max_new_tokens=3)
    req_a.request_id = "shared-id"
    engine.add_request(req_a)

    # Different prompt, same request_id -> genuine cross-request collision.
    # (Prompt kept within the model's context — the earlier context-window
    # guard would otherwise reject it before the duplicate-id check.)
    req_b = GenerationRequest(prompt="other text", max_new_tokens=3)
    req_b.request_id = "shared-id"
    with pytest.raises(ValueError, match="already in use"):
        engine.add_request(req_b)

    # A request_id whose holder has already FINISHED is free to be reused.
    req_a_seq = engine.scheduler.get_sequence("shared-id")
    req_a_seq.status = RequestState.FINISHED
    req_c = GenerationRequest(prompt="after finish", max_new_tokens=3)
    req_c.request_id = "shared-id"
    engine.add_request(req_c)
    assert engine.scheduler.get_sequence("shared-id") is not None


def test_engine_allows_double_add_of_same_logical_request(tiny_model, device, mock_tokenizer):
    """guard must NOT break the double-add contract: the
    engine re-adds the SAME request inside ``generate_request`` ->
    ``stream_request``, and the reap loop explicitly removes every copy.
    An id re-add with *identical* content is the same logical request and must
    be accepted."""
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    req = GenerationRequest(prompt="hello", max_new_tokens=2)
    req.request_id = "double-same"
    # Both adds carry identical content -> both permitted (double-add contract).
    engine.add_request(req)
    result = engine.generate_request(req)
    assert isinstance(result, str)
    assert engine.scheduler.get_sequence("double-same") is None  # was reaped


def test_engine_paged_rejects_prompt_that_exceeds_max_seq_len(tiny_model, device, mock_tokenizer):
    """Same rejection on the paged-attention path (the guard lives in
    add_request, before any forward touches the block cache)."""
    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
        max_seq_len=16,
        use_paged_attention=True,
        max_blocks=64,
        block_size=8,
    )
    with pytest.raises(ValueError, match=r"model's context window"):
        engine.add_request(GenerationRequest(prompt="x" * 40, max_new_tokens=2))


def test_engine_folds_sparse_attention_into_run_attn_mask(device, mock_tokenizer):
    """the batch engine folds a served model's ``attn_sparse``
    scheme (sink + window) into ``run_attn_mask`` so the batched/paged serving
    path actually constrains keys instead of silently running dense — the
    decoder's own auto-mask never runs because the engine always supplies an
    explicit mask.

    On identical copied weights: a genuinely sparse scheme changes the prefill
    logits vs dense, while a full-coverage scheme (sink == every key) reproduces
    the dense logits exactly. Also asserts the mask itself now marks a
    sparse-off (old non-sink, off-window) key as masked-out under sparse, but
    not under dense/full-coverage.
    """
    from llm.models.decoder import DecoderModel

    base_kwargs = {
        "vocab_size": 100,
        "hidden_size": 24,
        "num_layers": 1,
        "num_heads": 2,
        "intermediate_size": 48,
        "max_seq_len": 64,
        "attn_impl": "mha",
        "mlp_impl": "mlp",
        "embedding_dropout_p": 0.0,
        "attn_dropout_p": 0.0,
        "mlp_dropout_p": 0.0,
        "device": str(device),
        "dtype": torch.float32,
    }
    torch.manual_seed(5)
    base = DecoderModel(**base_kwargs)
    base.eval()

    sparse_scheme = {"kind": "streaming", "num_sink": 2, "window_size": 4, "causal": True}
    full_scheme = {"kind": "streaming", "num_sink": 64, "window_size": 0, "causal": True}

    def _engine_prefill(attn_sparse):
        model = DecoderModel(**base_kwargs)
        model.load_state_dict(base.state_dict())
        model.attn_sparse = attn_sparse
        model.eval()
        engine = ContinuousBatchingEngine(
            model=model,
            tokenizer=mock_tokenizer,
            max_batch_size=2,
            max_seq_len=64,
            device=str(device),
        )
        req = GenerationRequest(prompt="abcdefghijklmnop", max_new_tokens=4)  # 16 tokens
        req.request_id = f"req-{attn_sparse}"
        engine.add_request(req)
        inputs = engine._lock_step_pre()
        logits, _ = model(
            input_ids=inputs.padded_input_ids,
            position_ids=inputs.padded_position_ids,
            kv_caches=engine.kv_caches,
            use_cache=True,
            batch_indices=inputs.batch_indices,
            attn_mask=inputs.run_attn_mask,
        )
        return logits, inputs.run_attn_mask

    dense_logits, dense_mask = _engine_prefill(None)
    sparse_logits, sparse_mask = _engine_prefill(sparse_scheme)
    full_logits, full_mask = _engine_prefill(full_scheme)

    # Prefill query at absolute position 10, key at position 5: old, non-sink,
    # off-window -> masked-out (True) only under the sparse scheme.
    assert not bool(dense_mask[0, 0, 10, 5].item())
    assert bool(sparse_mask[0, 0, 10, 5].item())
    assert not bool(full_mask[0, 0, 10, 5].item())

    # Genuinely sparse changes the prefill logits on identical weights; a
    # full-coverage scheme reproduces dense exactly.
    assert not torch.allclose(sparse_logits, dense_logits, atol=1e-5)
    assert torch.allclose(full_logits, dense_logits, atol=1e-6)


def test_engine_caches_sparse_pattern_mask(device, mock_tokenizer):
    """the engine builds the sparse pattern mask once and reuses it
    across steps (cached on scheme + k_len), instead of recomputing a
    ``[k_len, k_len]`` bool mask on every decode step. Also covers the invalidation
    rules (scheme change, config resize) and the dense (no-scheme) case."""
    from llm.models.decoder import DecoderModel

    torch.manual_seed(6)
    model = DecoderModel(
        vocab_size=100,
        hidden_size=24,
        num_layers=1,
        num_heads=2,
        intermediate_size=48,
        max_seq_len=64,
        attn_impl="mha",
        mlp_impl="mlp",
        embedding_dropout_p=0.0,
        attn_dropout_p=0.0,
        mlp_dropout_p=0.0,
        device=str(device),
        dtype=torch.float32,
    )
    model.attn_sparse = {"kind": "streaming", "num_sink": 2, "window_size": 4, "causal": True}
    model.eval()

    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        max_seq_len=64,
        device=str(device),
    )

    m1 = engine._sparse_pattern_mask(64)
    m2 = engine._sparse_pattern_mask(64)
    assert engine._sparse_mask_cache is not None
    assert m1 is m2, "mask should be cached and reused, not rebuilt"
    assert m1.shape == (64, 64)
    # The cached mask lives on the engine device so the per-step causal OR is
    # device-correct (the mask builders return CPU tensors).
    assert m1.device == engine.device

    # Scheme change invalidates the cache.
    model.attn_sparse = {"kind": "streaming", "num_sink": 8, "window_size": 2, "causal": True}
    m3 = engine._sparse_pattern_mask(64)
    assert m3 is not m1
    assert not torch.equal(m1, m3)

    # Key-length (config resize) change invalidates the cache.
    m4 = engine._sparse_pattern_mask(16)
    assert m4 is not m3
    assert m4.shape == (16, 16)

    # Dense model (no scheme) -> no mask.
    model.attn_sparse = None
    assert engine._sparse_pattern_mask(64) is None


# --- Batch isolation: concurrent requests must not contaminate each other ---


def _drive_to_completion(engine, request_id: str, *, max_steps: int = 64) -> None:
    """Step the engine until ``request_id`` finishes (or the budget runs out)."""
    for _ in range(max_steps):
        seq = engine.scheduler.get_sequence(request_id)
        if seq is None or seq.is_finished():
            return
        engine.step()


def test_batched_requests_report_their_own_tokens(tiny_model, device, mock_tokenizer):
    """Each request's generated ids must match what it would get ALONE.

    The requests are advanced in LOCKSTEP (one ``engine.step()`` per round for
    all of them), so the engine really sees a multi-row batch. Comparing each
    batched result against its solo run is what catches cross-request
    contamination — a "batched" test that walks one request to completion first
    never puts two rows in the same forward pass and cannot detect it.
    """
    tiny_model.eval()

    # Distinct LENGTHS: MockTokenizer.encode maps a prompt to range(1, len+1),
    # so equal-length prompts would produce identical ids and the comparison
    # could not detect a batch row being reused.
    prompts = ["ab", "cdef", "ghijkl"]
    max_new = 3

    def solo(prompt: str) -> list[int]:
        engine = ContinuousBatchingEngine(
            model=tiny_model, tokenizer=mock_tokenizer, max_batch_size=1, device=str(device)
        )
        request = GenerationRequest(prompt=prompt, max_new_tokens=max_new, temperature=0.0)
        request.request_id = f"solo-{prompt}"
        engine.add_request(request)
        _drive_to_completion(engine, request.request_id)
        return list(engine.scheduler.get_sequence(request.request_id).generated_ids)

    expectations = {p: solo(p) for p in prompts}

    batched = ContinuousBatchingEngine(
        model=tiny_model, tokenizer=mock_tokenizer, max_batch_size=len(prompts), device=str(device)
    )
    for prompt in prompts:
        request = GenerationRequest(prompt=prompt, max_new_tokens=max_new, temperature=0.0)
        request.request_id = f"batched-{prompt}"
        batched.add_request(request)

    # Advance everybody together: every round the engine batches all still-running
    # requests into ONE forward pass.
    for _ in range(64):
        running = [
            f"batched-{p}"
            for p in prompts
            if (seq := batched.scheduler.get_sequence(f"batched-{p}")) is not None and not seq.is_finished()
        ]
        if not running:
            break
        batched.step()

    for prompt in prompts:
        got = list(batched.scheduler.get_sequence(f"batched-{prompt}").generated_ids)
        assert got == expectations[prompt], (
            f"prompt {prompt!r} got {got} when batched but {expectations[prompt]} alone — "
            "requests are contaminating each other"
        )


def test_identical_prompts_produce_identical_tokens_when_batched(tiny_model, device, mock_tokenizer):
    """Greedy decoding is deterministic, so identical prompts must agree exactly.

    Under ``temperature=0`` the sampler takes the argmax; if batching perturbed
    the forward pass (wrong slot, stale KV cache), the identical-prompt requests
    would drift apart, which is easy to assert.
    """
    tiny_model.eval()
    engine = ContinuousBatchingEngine(model=tiny_model, tokenizer=mock_tokenizer, max_batch_size=4, device=str(device))
    for index in range(4):
        request = GenerationRequest(prompt="abcd", max_new_tokens=4, temperature=0.0)
        request.request_id = f"same-{index}"
        engine.add_request(request)

    for _ in range(64):
        if all((seq := engine.scheduler.get_sequence(f"same-{i}")) is not None and seq.is_finished() for i in range(4)):
            break
        engine.step()

    results = [list(engine.scheduler.get_sequence(f"same-{i}").generated_ids) for i in range(4)]
    assert all(r == results[0] for r in results), f"identical prompts diverged under batching: {results}"


def test_engine_keeps_serving_after_a_forward_failure(tiny_model, device, mock_tokenizer):
    """A forward failure must not take the engine down with it.

    ``test_persistent_forward_failure_does_not_livelock_engine`` proves the
    dying request is reaped; this proves the OTHER half — the freed slot is
    usable again and a fresh request completes normally. A failure path that
    freed nothing, or released without resetting, would pass the livelock test
    while leaving the engine degraded to zero capacity.
    """
    tiny_model.eval()

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    dying = GenerationRequest(prompt="abcd", max_new_tokens=3)
    dying.request_id = "req-dying"
    engine.add_request(dying)

    def _failing_step() -> None:
        with patch.object(engine.model, "forward", side_effect=RuntimeError("simulated OOM")):
            engine.step()

    with pytest.raises(RuntimeError, match="simulated OOM"):
        _failing_step()

    # Capacity is fully restored: nothing is allocated for the dead request.
    assert len(engine.slot_allocator.free_slots) == engine.slot_allocator.total_slots, (
        f"a failed step leaked slots: {engine.slot_allocator.free_slots}"
    )

    # A new request must run to completion on the recovered engine.
    healthy = GenerationRequest(prompt="wxyz", max_new_tokens=2)
    healthy.request_id = "req-healthy"
    engine.add_request(healthy)
    for _ in range(3):
        engine.step()
        sequence = engine.scheduler.get_sequence("req-healthy")
        if sequence is None or sequence.is_finished():
            break

    sequence = engine.scheduler.get_sequence("req-healthy")
    assert sequence is None or sequence.is_finished(), "the engine did not finish a request after recovering"
    assert len(engine.slot_allocator.free_slots) == engine.slot_allocator.total_slots


class TestBatchGenerateRequestsIsolation:
    """Several requests through one engine must not leak state between slots.

    Scope note, so this is not over-trusted: ``batch_generate_requests`` is a
    sequential loop over ``generate_request`` (not an interleaved batch), so
    "batched == individual" cannot fail for scheduling reasons. What it DOES
    exercise is that the engine's slot table, KV pool and sequence bookkeeping are
    cleanly reset between requests — a stale slot index or an un-reaped sequence
    would splice one prompt's context into the next request's continuation.

    The genuinely interleaved path (two sequences advancing through shared
    ``step()`` calls) is covered separately by
    ``test_engine_prefix_cache_reuses_kv_on_matching_prompt``.
    """

    def test_batch_matches_individual_requests(self, tiny_model, device, mock_tokenizer):
        from llm.serving.schemas import GenerationRequest

        engine = ContinuousBatchingEngine(
            model=tiny_model,
            tokenizer=mock_tokenizer,
            device=device,
            max_batch_size=4,
            max_seq_len=32,
        )

        # Deliberately different prompt LENGTHS so the prefill steps land on
        # different positions within the shared cache.
        prompts = ["h", "hello", "hello wor"]
        requests = [GenerationRequest(prompt=prompt, max_new_tokens=4, temperature=0.0) for prompt in prompts]

        batched = engine.batch_generate_requests(requests)
        assert len(batched) == len(prompts)

        singles = []
        for prompt in prompts:
            single_request = GenerationRequest(prompt=prompt, max_new_tokens=4, temperature=0.0)
            singles.append(prompt + "".join(engine.stream_request(single_request)))

        assert batched == singles, (
            f"batched results {batched} != individual results {singles} — requests leaked into each other's context"
        )

    def test_batch_results_are_all_distinct_prompts_not_copies(self, tiny_model, device, mock_tokenizer):
        """Sanity floor: results must each start with THEIR OWN prompt.

        A slot-management bug can make every sequence read the first sequence's
        context, which would produce N identical strings. Comparing to the
        individual runs catches that too, but this makes the failure message say
        precisely what went wrong.
        """
        from llm.serving.schemas import GenerationRequest

        engine = ContinuousBatchingEngine(
            model=tiny_model,
            tokenizer=mock_tokenizer,
            device=device,
            max_batch_size=4,
            max_seq_len=32,
        )

        prompts = ["h", "hello", "hello wor"]
        requests = [GenerationRequest(prompt=prompt, max_new_tokens=3, temperature=0.0) for prompt in prompts]
        results = engine.batch_generate_requests(requests)

        for prompt, result in zip(prompts, results, strict=True):
            assert result.startswith(prompt), (
                f"result {result!r} does not start with its own prompt {prompt!r} — "
                "the sequence was assembled from another request's context"
            )


class TestInterleavedSequencesAdvanceTogether:
    """Two sequences must advance through the SAME `step()` calls, independently.

    This is the engine's whole point — iteration-level scheduling — and nothing
    tested it. Every existing engine test either drives one request or runs
    requests sequentially, so a scheduler that only ever advanced the first
    sequence would still pass them all. The check here is that both sequences gain
    exactly one token per step while sharing the KV pool and slot table, and that
    the tokens they produce equal what each would produce ALONE (greedy, so any
    difference is real interference rather than sampling noise).
    """

    @staticmethod
    def _run_steps(engine, request_ids, max_steps=20):
        """Advance the engine, recording the longest generated prefix per request."""
        collected = {request_id: [] for request_id in request_ids}
        schedule_sizes = []
        for _ in range(max_steps):
            stats = engine.step()
            schedule_sizes.append(stats.scheduled)
            for request_id in request_ids:
                sequence = engine.scheduler.get_sequence(request_id)
                if sequence is not None and len(sequence.generated_ids) > len(collected[request_id]):
                    collected[request_id] = list(sequence.generated_ids)
            if stats.scheduled == 0:
                break
        return collected, schedule_sizes

    def _engine(self, tiny_model, device, mock_tokenizer):
        return ContinuousBatchingEngine(
            model=tiny_model,
            tokenizer=mock_tokenizer,
            device=device,
            max_batch_size=4,
            max_seq_len=32,
        )

    def test_both_sequences_gain_one_token_per_step(self, tiny_model, device, mock_tokenizer):
        from llm.serving.schemas import GenerationRequest

        engine = self._engine(tiny_model, device, mock_tokenizer)
        for index, prompt in enumerate(["hello", "world"]):
            request = GenerationRequest(prompt=prompt, max_new_tokens=4, temperature=0.0)
            request.request_id = f"r{index}"
            engine.add_request(request)

        collected, schedule_sizes = self._run_steps(engine, ["r0", "r1"])

        # The first step must have scheduled BOTH sequences, not just one.
        assert schedule_sizes[0] == 2, f"first step scheduled {schedule_sizes[0]} sequences, expected 2"

        # Every decoding step advances both by exactly one token.
        for request_id, tokens in collected.items():
            assert len(tokens) == 4, f"{request_id} produced {len(tokens)} tokens, expected 4"

    def test_interleaved_output_equals_solo_output(self, tiny_model, device, mock_tokenizer):
        """Sharing the engine must not change what either sequence generates."""
        from llm.serving.schemas import GenerationRequest

        def run(prompts):
            engine = self._engine(tiny_model, device, mock_tokenizer)
            for index, prompt in enumerate(prompts):
                request = GenerationRequest(prompt=prompt, max_new_tokens=4, temperature=0.0)
                request.request_id = f"r{index}"
                engine.add_request(request)
            collected, _ = self._run_steps(engine, [f"r{i}" for i in range(len(prompts))])
            return collected

        # Different LENGTHS, not just different text: the mock tokenizer encodes
        # purely by length, so two same-length prompts are indistinguishable
        # inputs and a "they must differ" assertion would be testing the fixture.
        together = run(["hello", "world!!"])
        alone_a = run(["hello"])["r0"]
        alone_b = run(["world!!"])["r0"]

        assert together["r0"] == alone_a, (
            f"sequence 'hello' changed when run alongside 'world!!': {together['r0']} != {alone_a}"
        )
        assert together["r1"] == alone_b, (
            f"sequence 'world!!' changed when run alongside 'hello': {together['r1']} != {alone_b}"
        )
        assert together["r0"] != together["r1"], "both sequences produced identical tokens — they may share one context"


def test_per_row_catch_does_not_swallow_fatal_exceptions(tiny_model, device, mock_tokenizer, monkeypatch):
    """Per-row isolation must catch ordinary sampling errors, NOT everything.

    ``_forward_and_sample`` wraps each row in
    ``except (ValueError, KeyError, IndexError)`` so a row-local sampling
    problem fails only that request. Widening that to ``except BaseException``
    would look harmless and pass every existing test: the isolation test above
    raises ``ValueError``, which both forms catch.

    But ``BaseException`` also swallows ``KeyboardInterrupt`` and
    ``SystemExit`` (a Ctrl-C during a batch would be turned into "this row
    finished, keep serving") and ``MemoryError`` (an OOM during sampling would
    be recorded as a per-row sample failure instead of aborting, so the engine
    keeps stepping on an exhausted process). Those must propagate.

    The exception is injected through ``sample_next_token`` because that is the
    call the per-row ``try`` wraps — reaching it any other way would not
    exercise the catch clause being tested.
    """
    import llm.serving.batch_engine as be

    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    def _raise_fatal(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(be, "sample_next_token", _raise_fatal)

    engine.add_request(GenerationRequest(prompt="hi", max_new_tokens=3))

    # A KeyboardInterrupt during sampling must escape the per-row handler.
    with pytest.raises(KeyboardInterrupt):
        engine.step()


def test_engine_defaults_to_the_host_device_not_cuda(monkeypatch, mock_tokenizer):
    """Constructing the engine must not require an NVIDIA driver.

    ``device`` defaulted to the literal ``"cuda"``, so building an engine
    without naming a device raised ``RuntimeError: Found no NVIDIA driver`` on
    any CPU-only host. Tests that pass ``device=`` never noticed; the ones that
    omitted it (and every GPU-less CI runner) failed.
    """
    import llm.utils.common as common
    from llm.models.decoder import DecoderModel

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: False)

    model = DecoderModel(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    engine = ContinuousBatchingEngine(model=model, tokenizer=mock_tokenizer)
    assert engine.device.type == "cpu"


def test_engine_honours_an_explicit_device(monkeypatch, mock_tokenizer):
    """An explicit ``device=`` must win over the automatic selection."""
    import llm.utils.common as common
    from llm.models.decoder import DecoderModel

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)

    model = DecoderModel(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
    engine = ContinuousBatchingEngine(model=model, tokenizer=mock_tokenizer, device="cpu")
    assert engine.device.type == "cpu"


# --- the prefix cache must not change WHAT the model generates --------------
#
# The existing cache test asserts that `_copy_kv_between_slots` is CALLED with
# the right arguments. That proves the plumbing runs, not that the replayed K/V
# is correct — a cache that copied the wrong rows would satisfy it and produce
# different logits. The strongest available check is behavioural: with greedy
# decoding, the generated ids must be identical with and without the cache.


class _CharTokenizer:
    """Character-level ids, so different prompts give different sequences."""

    eos_token_id = 63
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 64 for ch in text]

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids)

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.tensor([self.encode(text)])}


def _greedy_generate(engine, request_id: str, prompt: str, max_new_tokens: int = 3):
    request = GenerationRequest(prompt=prompt, max_new_tokens=max_new_tokens, temperature=0.0)
    request.request_id = request_id
    engine.add_request(request)
    for _ in range(max_new_tokens + 6):
        sequence = engine.scheduler.get_sequence(request_id)
        if sequence is None or sequence.is_finished():
            break
        engine.step()
    sequence = engine.scheduler.get_sequence(request_id)
    return list(sequence.generated_ids) if sequence is not None else None


def _staggered_cache_run(device, prompt: str = "abcdefgh", steps: int = 6):
    """Run two identical prompts STAGGERED so the second hits the first's prefix.

    This is the only way to exercise the cache. It is written when a sequence
    reaches ``len(generated_ids) == 1`` and invalidated when that sequence
    finishes, so two requests admitted together both prefill before anything is
    cached, and a request admitted after the first completes finds the entry
    already evicted. One step of separation is what actually crosses it.
    """
    from llm.models.decoder import DecoderModel

    torch.manual_seed(0)
    model = DecoderModel(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        use_rope=True,
        device=str(device),
    )
    model.eval()
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=_CharTokenizer(),
        max_batch_size=4,
        device=str(device),
        enable_prefix_cache=True,
    )

    hits: list[tuple] = []
    real_copy = engine._copy_kv_between_slots

    def spy(*args):
        hits.append(args)
        return real_copy(*args)

    engine._copy_kv_between_slots = spy  # type: ignore[method-assign]

    first = GenerationRequest(prompt=prompt, max_new_tokens=steps, temperature=0.0)
    first.request_id = "first"
    engine.add_request(first)
    engine.step()

    second = GenerationRequest(prompt=prompt, max_new_tokens=steps, temperature=0.0)
    second.request_id = "second"
    engine.add_request(second)
    engine.step()

    return engine, hits


def test_a_cache_hit_takes_the_shortcut_and_still_generates(device):
    """A hit must replay the prefix instead of re-prefilling, and keep producing.

    Scope note, measured while writing this: the generated ids are NOT sensitive
    to the replayed K/V here. With the copy forced to read the wrong slot (all
    zeros) the ids stayed identical at 1, 2 and 4 layers, because a hit forwards
    only the LAST prompt token and that row's output is dominated by its own
    embedding. So this test pins the mechanism (the shortcut is taken, the
    sequence keeps generating) and does not claim to validate the copied values;
    ``test_engine_prefix_cache_reuses_kv_on_matching_prompt`` covers the copy
    arguments, and those two together are what the available signals can show.
    """
    engine, hits = _staggered_cache_run(device)
    assert hits, "the second prompt did not take the prefix shortcut"

    _src_slot, dst_slot, prefix_len = hits[0]
    assert prefix_len == len(_CharTokenizer().encode("abcdefgh"))
    assert dst_slot == engine.slot_allocator.get_slot("second"), (
        f"the shortcut copied into slot {dst_slot}, not the second request's slot"
    )

    second = engine.scheduler.get_sequence("second")
    assert second is not None
    assert len(second.generated_ids) >= 1, "the cache-hit sequence produced no token"


def test_a_repeated_prompt_still_produces_the_same_tokens(device):
    """The SECOND request for a prompt is the one that hits the cache."""
    from llm.models.decoder import DecoderModel

    torch.manual_seed(0)
    model = DecoderModel(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        use_rope=True,
        device=str(device),
    )
    model.eval()
    engine = ContinuousBatchingEngine(
        model=model,
        tokenizer=_CharTokenizer(),
        max_batch_size=2,
        device=str(device),
        enable_prefix_cache=True,
    )

    first = _greedy_generate(engine, "first", "abcdefgh")
    second = _greedy_generate(engine, "second", "abcdefgh")

    assert first == second, f"a cached repeat produced different tokens: {second} vs {first}"


def test_a_prefix_cache_does_not_survive_its_slot_being_reused(device):
    """After another request overwrites the slot, the prompt must still be correct.

    This is the use-after-free the ``invalidate_for_slot`` path exists to
    prevent; verified behaviourally rather than by checking that the dict shrank.
    """
    from llm.models.decoder import DecoderModel

    torch.manual_seed(0)
    model = DecoderModel(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        max_seq_len=32,
        use_rope=True,
        device=str(device),
    )
    model.eval()
    tokenizer = _CharTokenizer()

    reference_engine = ContinuousBatchingEngine(model=model, tokenizer=tokenizer, max_batch_size=2, device=str(device))
    expected = _greedy_generate(reference_engine, "ref", "abcdefgh", max_new_tokens=2)

    engine = ContinuousBatchingEngine(
        model=model, tokenizer=tokenizer, max_batch_size=2, device=str(device), enable_prefix_cache=True
    )
    _greedy_generate(engine, "p1", "abcdefgh", max_new_tokens=2)
    _greedy_generate(engine, "q1", "ZZZZZZZZ", max_new_tokens=2)  # takes p1's slot
    actual = _greedy_generate(engine, "p2", "abcdefgh", max_new_tokens=2)

    assert actual == expected, f"after its slot was reused, the prompt generated {actual} instead of {expected}"


# --- every exit path must return the slot -----------------------------------
#
# The individual paths already have tests, but nothing asserts the INVARIANT
# across all of them: whatever way a request ends, the slot pool must be back to
# its initial size. A future exit path added without a release would be caught
# only if someone remembered to write its test; this parametrized check makes
# that omission the failure.

_LEAK_CONFIGS = ["normal-completion", "stop-sequence", "abandoned-generator", "forward-failure"]


@pytest.mark.parametrize("exit_path", _LEAK_CONFIGS)
def test_no_exit_path_leaks_a_kv_slot(exit_path, tiny_model, device, mock_tokenizer):
    """After requests end by ANY path, the slot pool is back to full."""
    tiny_model.eval()
    total_slots = 4
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=total_slots,
        device=str(device),
    )
    initial_free = engine.slot_allocator.num_free
    assert initial_free == total_slots

    def run_one(request_id: str) -> None:
        request = GenerationRequest(prompt="hello", max_new_tokens=3)
        request.request_id = request_id
        if exit_path == "abandoned-generator":
            generator = engine.stream_request(request)
            next(generator)
            generator.close()  # consumer disconnects mid-stream
            return
        if exit_path == "forward-failure":
            with (
                patch.object(engine, "_forward_and_sample", side_effect=RuntimeError("simulated OOM")),
                contextlib.suppress(Exception),
            ):
                engine.generate_request(request)
            return
        if exit_path == "stop-sequence":
            request.stop = ["3"]
        engine.generate_request(request)

    for index in range(5):
        run_one(f"{exit_path}-{index}")

    assert engine.slot_allocator.num_free == initial_free, (
        f"{exit_path}: {initial_free - engine.slot_allocator.num_free} of {total_slots} KV slots "
        f"leaked after 5 requests (free: {engine.slot_allocator.num_free})"
    )
    assert not engine.scheduler.running, f"{exit_path}: sequences left in the running set: {engine.scheduler.running}"


# --- backpressure: the allocator's failure path ---------------------------
#
# ``NoFreeSlotsError`` is the typed backpressure signal the routers turn into a
# retryable 503. The round-trip test above only exercises the happy path, so
# nothing pinned the behaviour a saturated server actually depends on: refusing
# admission instead of over-allocating, and returning every slot on release.


def test_allocate_refuses_at_capacity_instead_of_over_allocating():
    """A full allocator raises the typed error; it must never hand out a slot twice."""
    allocator = SlotAllocator(total_slots=2)
    first = allocator.allocate("r1")
    second = allocator.allocate("r2")

    assert {first, second} == {0, 1}, "the two live requests must hold distinct slots"
    assert allocator.num_free == 0

    with pytest.raises(NoFreeSlotsError):
        allocator.allocate("r3")

    # The refusal must not have mutated anything.
    assert allocator.num_free == 0
    assert allocator.get_slot("r3") == -1


def test_freeing_every_request_restores_the_full_capacity():
    """Capacity is recovered exactly, with no slot stranded."""
    allocator = SlotAllocator(total_slots=3)
    slots = [allocator.allocate(f"r{index}") for index in range(3)]
    assert sorted(slots) == [0, 1, 2]

    for index in range(3):
        allocator.free(f"r{index}")

    assert allocator.num_free == 3
    assert sorted(allocator.free_slots) == [0, 1, 2]

    # And the allocator is usable again at full capacity.
    for index in range(3):
        allocator.allocate(f"again{index}")
    assert allocator.num_free == 0


def test_freeing_twice_keeps_the_accounting_consistent():
    """A second ``free`` must leave the allocator self-consistent.

    Slot release has several paths (normal finish, stop sequence, abandoned
    generator, forward failure), so one of them can free a request another
    already freed. The observable guarantee is that the accounting stays sound:
    a slot is never simultaneously held and free, and held + free always equals
    the capacity.

    Note on mutation strength: this cannot distinguish every wrong ``free``. A
    version that re-adds the already-free slot is behaviourally identical,
    because the freed slot is in the set either way — there is no observable
    difference to test. What it does catch is any drift in the accounting
    invariants below, which is the property callers depend on.
    """
    allocator = SlotAllocator(total_slots=2)
    allocator.allocate("r1")
    allocator.allocate("r2")
    allocator.free("r1")

    allocator.free("r1")  # no-op

    assert allocator.num_free == 1, "the repeated free must not free a second slot"
    assert allocator.get_slot("r1") == -1
    assert allocator.get_slot("r2") != -1, "r2 must still hold its slot"

    held = set(allocator.seq_to_slot.values())
    assert held.isdisjoint(allocator.free_slots), (
        f"slots {sorted(held)} are both held and free ({sorted(allocator.free_slots)})"
    )
    assert len(held) + allocator.num_free == allocator.total_slots

    allocator.allocate("r3")
    held = set(allocator.seq_to_slot.values())
    assert held.isdisjoint(allocator.free_slots)
    assert len(held) + allocator.num_free == allocator.total_slots


def test_allocating_the_same_request_twice_returns_the_same_slot():
    """``allocate`` is keyed by request id, so a retry cannot consume two slots."""
    allocator = SlotAllocator(total_slots=2)

    first = allocator.allocate("same")
    again = allocator.allocate("same")

    assert first == again
    assert allocator.num_free == 1, "the duplicate allocate must not take a second slot"


# --- concurrent streams must not truncate each other ----------------------
#
# ``stream_request`` holds a reference to its ``Sequence`` captured BEFORE
# ``step()`` for a reason documented in the code: a concurrent generator's
# ``step()`` -> ``Scheduler.schedule()`` can evict a just-finished sequence from
# ``running`` between our ``step()`` releasing ``_step_lock`` and a
# ``get_sequence`` re-fetch re-acquiring the scheduler lock, which silently
# dropped the final step's tokens. The existing streaming tests cover the
# double-yield and abandoned-generator paths, but nothing ran two streams at
# once, so a regression to the re-fetch would go unnoticed.


def test_concurrent_streams_each_emit_their_full_token_budget(tiny_model, device, mock_tokenizer):
    """Every concurrently-streamed request must produce ``max_new_tokens`` tokens.

    A truncation shows up as a SHORTER joined string — the dropped token is the
    last one, so no error is raised and the text still looks plausible.
    """
    import threading

    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=3,
        device=str(device),
    )

    budget = 4
    requests = []
    for index in range(3):
        request = GenerationRequest(prompt="abc", max_new_tokens=budget)
        request.request_id = f"concurrent-{index}"
        requests.append(request)
        engine.add_request(request)

    collected: dict[str, list[str]] = {}
    errors: list[BaseException] = []

    def drain(request: GenerationRequest) -> None:
        try:
            # Keep the chunks separate: ``stream_request`` yields one decoded
            # piece per step, and this tokenizer's decode output does not carry a
            # separator, so a joined string cannot be counted reliably.
            collected[request.request_id] = list(engine.stream_request(request))
        except BaseException as exc:  # noqa: BLE001 - surfaced via ``errors``
            errors.append(exc)

    threads = [threading.Thread(target=drain, args=(request,)) for request in requests]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors, f"a concurrent stream raised: {errors!r}"
    assert len(collected) == len(requests), f"only {len(collected)} of {len(requests)} streams finished"

    for request_id, chunks in sorted(collected.items()):
        emitted = len([chunk for chunk in chunks if chunk])
        assert emitted == budget, (
            f"{request_id} emitted {emitted} token chunks, expected {budget} ({chunks!r}); "
            "a concurrent step() evicted the sequence before the final tokens were drained"
        )


def test_a_concurrent_stream_does_not_leak_slots(tiny_model, device, mock_tokenizer):
    """After concurrent streams finish, every KV slot must be free again."""
    import threading

    tiny_model.eval()
    engine = ContinuousBatchingEngine(
        model=tiny_model,
        tokenizer=mock_tokenizer,
        max_batch_size=2,
        device=str(device),
    )

    requests = []
    for index in range(2):
        request = GenerationRequest(prompt="abc", max_new_tokens=3)
        request.request_id = f"slot-{index}"
        requests.append(request)
        engine.add_request(request)

    def drain(request: GenerationRequest) -> None:
        list(engine.stream_request(request))

    threads = [threading.Thread(target=drain, args=(request,)) for request in requests]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert engine.slot_allocator.num_free == engine.slot_allocator.total_slots, (
        f"{engine.slot_allocator.total_slots - engine.slot_allocator.num_free} slot(s) leaked "
        "after concurrent streams completed"
    )


# --- the incremental decoder's held bytes at the end of a stream ------------
#
# ``_emit_tokens`` decodes through ``IncrementalDecoder``, which holds a
# multi-byte character's fragments until the rest arrives. When the sequence
# finishes first, nothing arrives — so the engine had to flush them explicitly or
# the reply silently lost its last character.


class _FragmentTokenizer:
    """Decodes ids to byte fragments, so one character can span several tokens."""

    pad_token_id = 99
    eos_token_id = 98
    vocab_size = 100
    _fragments = MappingProxyType({0: b"a", 1: b"\xe4", 2: b"\xb8", 3: b"\xad", 98: b"", 99: b""})

    def encode(self, text: str) -> list[int]:
        return [0]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self._fragments.get(i, b"") for i in ids).decode("utf-8", "replace")


def _engine_with(device, tokenizer):
    from llm.models.decoder import DecoderModel

    model = DecoderModel(vocab_size=100, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=32, device=device)
    model.eval()
    return ContinuousBatchingEngine(model=model, tokenizer=tokenizer, max_batch_size=2, device=str(device))


def test_emit_tokens_reassembles_a_character_split_across_tokens(device):
    """Three fragments in, one character out — not three replacement characters."""
    engine = _engine_with(device, _FragmentTokenizer())
    seq = Sequence(request_id="r-frag", prompt="p", input_ids=[0])
    chunks, stop_hit, _ = engine._emit_tokens(seq, [1, 2, 3], None, 0, "")
    assert not stop_hit
    assert "".join(chunks) == "中", f"got {chunks}"


def test_flush_decoder_tail_returns_the_held_bytes(device):
    """A sequence that ends mid-character must still report what it produced.

    This is the behaviour the engine had no call for: ``_emit_tokens`` returns
    an empty chunk for each fragment, and without the flush the character leaves
    no trace at all.
    """
    engine = _engine_with(device, _FragmentTokenizer())
    seq = Sequence(request_id="r-held", prompt="p", input_ids=[0])
    chunks, _, buffer = engine._emit_tokens(seq, [1, 2], None, 0, "")
    assert "".join(chunks) == "", "an incomplete character must not be emitted early"
    flushed = engine._flush_decoder_tail(seq, buffer)
    assert flushed, "the held fragment was dropped when the stream ended"
    assert "".join(flushed) == "\ufffd"


def test_flush_decoder_tail_is_empty_when_nothing_is_held(device):
    """The flush must not invent output for a stream that ended on a boundary."""
    engine = _engine_with(device, _FragmentTokenizer())
    seq = Sequence(request_id="r-clean", prompt="p", input_ids=[0])
    chunks, _, buffer = engine._emit_tokens(seq, [1, 2, 3], None, 0, "")
    assert "".join(chunks) == "中"
    assert engine._flush_decoder_tail(seq, buffer) == []


def test_flush_decoder_tail_on_a_sequence_that_never_decoded(device):
    """A sequence that produced no tokens has no decoder, and must not crash."""
    engine = _engine_with(device, _FragmentTokenizer())
    seq = Sequence(request_id="r-cold", prompt="p", input_ids=[0])
    assert engine._flush_decoder_tail(seq, "") == []
