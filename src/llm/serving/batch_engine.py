from __future__ import annotations

import array
import asyncio
import hashlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch
from torch.nn.utils.rnn import pad_sequence

from llm.core.kv_cache import KVCache
from llm.generation.sampling import (
    apply_penalties,
    mask_undecodable_logits,
    normalize_eos_ids,
    sample_next_token,
)
from llm.models.decoder import DecoderModel
from llm.serving.ids import new_request_id
from llm.serving.scheduler import Scheduler
from llm.serving.schemas import GenerationRequest, RequestState, Sequence
from llm.tokenization.tokenizer import BaseTokenizer
from llm.utils.common import resolve_device


@runtime_checkable
class _CacheSizedAttention(Protocol):
    """Minimal structural type for attention backends that expose the
    KV-cache sizing attributes (MHA / MLA / FlashAttention all do)."""

    num_kv_heads: int
    head_dim: int


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    pass


@dataclass(frozen=True)
class StepStats:
    """Per-step stats returned by :meth:`ContinuousBatchingEngine.step`.

    ``scheduled`` is the number of sequences that ran a forward pass in
    the step (a.k.a. effective batch size). ``total_active_slots`` is the
    engine's full slot pool — used as the denominator for the
    ``llm_batch_fill_ratio`` Prometheus gauge.
    """

    scheduled: int
    total_active_slots: int


@dataclass(slots=True)
class _StepInputs:
    """Inputs handed from the pre-compute (lock-protected) to the forward.

    Holds the dense batch tensors plus references to the running
    sequences — no Python-side state in the slot allocator or
    scheduler. The forward phase is free to mutate these tensors and
    produce a :class:`_StepResult` without holding the lock.
    """

    running_sequences: list[Sequence]
    batch_slots_list: list[int]
    seq_input_lengths: list[int]
    prefix_full_hits: list[bool]
    padded_input_ids: torch.Tensor
    padded_position_ids: torch.Tensor
    batch_indices: torch.Tensor
    run_attn_mask: torch.Tensor
    batch_size: int


@dataclass(slots=True)
class _StepResult:
    """Outputs handed from the forward (lock-free) to the post-compute.

    The post-compute mutates sequence status and frees slots, so it
    MUST re-acquire the lock before touching :class:`_StepResult`.
    """

    inputs: _StepInputs
    next_token_ids: list[int] = field(default_factory=list)
    forward_failed: BaseException | None = None
    #: Indices (into ``inputs.running_sequences``) whose per-row sampling /
    #: penalty step failed (a row-local validation or undecodable-token
    #: error). Those rows are FINISHED + slot-released by post-compute while
    #: the healthy rows continue — a single malformed request must not
    #: preempt every concurrent one on the shared step.
    failed_rows: list[int] = field(default_factory=list)


class SlotPrefixCache:
    """Maps token prefixes to KV cache slots for reuse across requests."""

    def __init__(self, max_prefixes: int = 10, min_prefix_len: int = 4) -> None:
        self.max_prefixes = max_prefixes
        self.min_prefix_len = min_prefix_len
        self._entries: OrderedDict[str, tuple[int, int]] = OrderedDict()

    @staticmethod
    def hash_tokens(tokens: list[int]) -> str:
        # Token ids from real tokenizers (BPE, SentencePiece) routinely
        # exceed 255 (vocabularies of 50 k-128 k are the norm).  ``bytes()``
        # rejects values outside ``[0, 256)`` and would crash the prefix
        # cache on the first request with a large vocabulary.  Use
        # ``array.array('i', ...)`` to pack each id as a 4-byte C int —
        # deterministic, collision-free for distinct lists, and works
        # across the full ``int`` range.
        return hashlib.sha256(array.array("i", tokens).tobytes()).hexdigest()

    def get(self, tokens: list[int]) -> tuple[int, int] | None:
        if len(tokens) < self.min_prefix_len:
            return None
        key = self.hash_tokens(tokens)
        if key in self._entries:
            # Promote to most-recently-used so LRU eviction evicts the
            # correct entry.
            self._entries.move_to_end(key)
            return self._entries[key]
        return None

    def put(self, tokens: list[int], slot: int, prefix_len: int) -> None:
        if len(tokens) < self.min_prefix_len:
            return
        key = self.hash_tokens(tokens)
        if len(self._entries) >= self.max_prefixes and key not in self._entries:
            self._entries.popitem(last=False)
        self._entries[key] = (slot, prefix_len)
        self._entries.move_to_end(key)

    def invalidate_for_slot(self, slot: int) -> None:
        """Drop every prefix entry that points at ``slot``.

        When a sequence finishes, its KV slot returns to the free pool and a
        later request may be allocated the same slot, overwriting the cached
        K/V.  If the stale prefix entry were left in place, a later request
        with the *same* prompt would hit the cache and replay another
        request's (now-overwritten or in-flight) K/V as its own prefix —
        a use-after-free of the cached KV.  Entries are removed rather than
        re-pointed so the most-recent-usage ordering is unaffected for the
        remaining prefixes.
        """
        if not self._entries:
            return
        stale = [key for key, (cached_slot, _len) in self._entries.items() if cached_slot == slot]
        for key in stale:
            del self._entries[key]


class NoFreeSlotsError(RuntimeError):
    """Raised when every KV-cache slot is taken.

    Typed for the same reason as :class:`~llm.serving.scheduler.QueueFullError`:
    a bare ``RuntimeError`` fell into the routers' generic catch-all and was
    reported as ``model_unavailable`` ("the model is broken, give up"), when the
    real condition is backpressure — the server is AT capacity and the same
    request will very likely succeed after the running batch drains. That is the
    difference between a client backing off and a client giving up, so it must
    not be inferred from a message string.

    ``QueueFullError`` and this are siblings: the queue bounds requests
    *waiting* to be admitted, slots bound those *holding KV memory*. Both are
    retryable and both surface as 503, but only one existed as a type.
    """


class SlotAllocator:
    """Manages allocation of KV cache slots."""

    def __init__(self, total_slots: int):
        self.total_slots = total_slots
        self.free_slots: set[int] = set(range(total_slots))
        self.seq_to_slot: dict[str, int] = {}  # request_id -> slot_id

    @property
    def num_free(self) -> int:
        """Number of available slots."""
        return len(self.free_slots)

    def allocate(self, request_id: str) -> int:
        if request_id in self.seq_to_slot:
            return self.seq_to_slot[request_id]
        if not self.free_slots:
            raise NoFreeSlotsError(f"all {self.total_slots} KV cache slots are in use")
        slot = self.free_slots.pop()
        self.seq_to_slot[request_id] = slot
        return slot

    def free(self, request_id: str):
        if request_id in self.seq_to_slot:
            slot = self.seq_to_slot.pop(request_id)
            self.free_slots.add(slot)

    def get_slot(self, request_id: str) -> int:
        return self.seq_to_slot.get(request_id, -1)

    def __repr__(self) -> str:
        """Show occupancy, which is what a stalled-batch bug hunt needs.

        The default ``<SlotAllocator object at 0x...>`` hides which requests
        hold which slots. When a batch stops admitting new requests, the first
        question is whether every slot is taken by a live sequence or leaked by
        one that was never freed — invisible without this.

        Only counts are printed, not the id mapping: the mapping can hold
        hundreds of request ids, and a repr that long is unusable in a log line
        or a debugger panel.
        """
        return f"SlotAllocator(total_slots={self.total_slots}, free={self.num_free}, in_use={len(self.seq_to_slot)})"


class ContinuousBatchingEngine:
    """
    Inference engine supporting continuous batching (iteration-level scheduling).

    This is the primary serving engine. It manages request states, schedules
    sequences at an iteration level, and orchestrates the forward pass.
    """

    def __init__(
        self,
        model: DecoderModel,
        tokenizer: BaseTokenizer,
        device: str | torch.device | None = None,
        max_batch_size: int = 16,
        max_seq_len: int = 512,
        dtype: torch.dtype = torch.float16,
        *,
        enable_prefix_cache: bool = False,
        max_prefixes: int = 10,
        use_paged_attention: bool = False,
        max_blocks: int = 256,
        block_size: int = 16,
    ):
        """
        Initialize the engine with an already-loaded model and tokenizer.

        Args:
            model: The loaded DecoderModel instance.
            tokenizer: The tokenizer instance (must have encode/decode methods).
            device: Target device ("auto", "cuda", "cpu", or torch.device).
                ``None`` (the default) and ``"auto"`` both select CUDA when
                this host has it and CPU otherwise.
            max_batch_size: Maximum number of concurrent sequences.
            max_seq_len: Maximum sequence length for KV cache.
            dtype: Data type for model and cache.
        """
        self.device = resolve_device(device)

        self.dtype = dtype
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.tokenizer = tokenizer

        # Model setup
        self.model = model
        self.model.to(self.device, dtype=self.dtype)
        self.model.eval()

        # Scheduler and Slot Allocator
        self.scheduler = Scheduler(max_batch_size=max_batch_size)
        self.slot_allocator = SlotAllocator(total_slots=max_batch_size)

        # Initialize KV Cache Pool. The dense ``KVCache`` pool is only
        # built when paged attention is disabled — when enabled, the
        # block-allocator pool below replaces it for the model forward
        # path (and building both would waste memory).
        self.kv_caches: list[KVCache] = []
        if not use_paged_attention:
            first_attn = self.model.transformer_blocks[0].self_attn
            if not isinstance(first_attn, _CacheSizedAttention):
                raise TypeError(f"attention backend {type(first_attn).__name__} must expose num_kv_heads/head_dim")
            self.kv_caches = KVCache.from_model_config(
                max_batch_size=self.max_batch_size,
                max_seq_len=self.max_seq_len,
                num_layers=len(self.model.transformer_blocks),
                num_kv_heads=first_attn.num_kv_heads,
                head_dim=first_attn.head_dim,
                device=self.device,
                dtype=self.dtype,
            )

        self.enable_prefix_cache = enable_prefix_cache
        self.prefix_cache = SlotPrefixCache(max_prefixes=max_prefixes) if enable_prefix_cache else None
        self.paged_kv_cache = None
        if use_paged_attention:
            from llm.core.paged_attention.paged_kv_cache import PagedKVCache

            paged_attn = self.model.transformer_blocks[0].self_attn
            if not isinstance(paged_attn, _CacheSizedAttention):
                raise TypeError(f"attention backend {type(paged_attn).__name__} must expose num_kv_heads/head_dim")
            self.paged_kv_cache = PagedKVCache(
                num_layers=len(self.model.transformer_blocks),
                num_kv_heads=paged_attn.num_kv_heads,
                head_dim=paged_attn.head_dim,
                num_blocks=max_blocks,
                block_size=block_size,
                device=str(self.device),
                dtype=self.dtype,
                enable_prefix_cache=enable_prefix_cache,
                max_prefixes=max_prefixes,
            )

        # Concurrency control. ``step()`` mutates Python bookkeeping
        # (``self._seq_len``, ``self.free_slots``, ``self.kv_caches``, prefix
        # cache) that is not thread-safe. FastAPI's ``run_in_threadpool`` calls
        # ``service.generate`` from multiple worker threads, so we serialize.
        # PyTorch CUDA ops have their own internal serialization; this lock
        # only guards the Python-side state machine. Future async refactors
        # should release this lock during the inner model forward.
        self._step_lock = threading.Lock()
        # Cache for the served model's sparse/streaming pattern mask: built once on first use and reused across decode steps
        # instead of recomputing a ``[k_len, k_len]`` boolean mask every step.
        # Immutable for the engine's lifetime, keyed on (scheme, k_len) so a
        # scheme change or config resize invalidates it.
        self._sparse_mask_cache: tuple | None = None
        # Optional callback invoked once per ``step()`` with the resulting
        # :class:`StepStats`. The serving tier uses it to publish
        # ``llm_batch_fill_ratio``. Called under ``self._step_lock`` so the
        # callback sees consistent post-step state.
        self._on_step: Callable[[StepStats], None] | None = None

    def _sparse_pattern_mask(self, k_len: int) -> torch.Tensor | None:
        """Return the served model's sparse pattern mask-out tensor over ``k_len``
        keys (``True`` = mask out), cached across steps; ``None`` when the model
        has no ``attn_sparse`` scheme.

        The pattern is folded into the per-step causal ``run_attn_mask``. It is absolute-position based and constant for the engine's
        lifetime, so it is built once and cached keyed on (scheme, k_len) — a
        scheme change or a config resize invalidates the cache.
        The cached tensor lives on ``self.device`` so the OR with the causal
        mask is device-correct (the builders return CPU tensors).
        """
        spar = getattr(self.model, "attn_sparse", None) if self.model is not None else None
        if not spar:
            self._sparse_mask_cache = None
            return None
        key = (tuple(sorted(spar.items())), k_len)
        cached = self._sparse_mask_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        from llm.core.attn.sparse import build_sparse_attention_mask

        _params = dict(spar)
        _kind = _params.pop("kind")
        _params.pop("causal", None)  # causality comes from the causal mask
        _allow = build_sparse_attention_mask(_kind, k_len, causal=False, **_params)
        mask_out = (~_allow).bool().to(self.device)
        self._sparse_mask_cache = (key, mask_out)
        return mask_out

    @classmethod
    def from_serving_config(cls, config, model: DecoderModel, tokenizer: BaseTokenizer) -> ContinuousBatchingEngine:
        """Build an engine from ServingConfig flags.

        Paged Attention is fully wired through the continuous batching
        forward path (``docs/adr/004-paged-attention-serving.md`` was
        flipped to "Accepted" with this slice). When
        ``config.use_paged_attention=True`` the engine builds a
        :class:`PagedKVCache`, passes it to the model forward, and
        frees per-request blocks on sequence completion.
        """
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=config.device,
            max_batch_size=config.max_concurrent_requests,
            max_seq_len=config.max_seq_len,
            enable_prefix_cache=config.enable_prefix_cache,
            max_prefixes=config.max_prefixes,
            use_paged_attention=config.use_paged_attention,
            max_blocks=config.max_blocks,
            block_size=config.block_size,
        )

    def _copy_kv_between_slots(self, src_slot: int, dst_slot: int, length: int) -> None:
        if self.paged_kv_cache is not None:
            # Prefix replay on the paged path does not copy K/V between dense
            # slots — ``_lock_step_pre`` instead stages the cached blocks into
            # the new sequence via ``PagedKVCache.stage_prefix`` (shared, no
            # data copy). Nothing to do here.
            return
        for cache in self.kv_caches:
            cache.k_cache[dst_slot, :, :length, :] = cache.k_cache[src_slot, :, :length, :].clone()
            cache.v_cache[dst_slot, :, :length, :] = cache.v_cache[src_slot, :, :length, :].clone()

    def add_request(self, request: GenerationRequest) -> str:
        """Add a request to the engine."""
        encoded = self.tokenizer.encode(request.prompt)
        if isinstance(encoded, list):
            input_ids = encoded
        elif isinstance(encoded, torch.Tensor):
            input_ids = encoded.tolist()
            if isinstance(input_ids[0], list):
                input_ids = input_ids[0]
        else:
            input_ids = list(encoded)

        # Reject requests that would outgrow the context window BEFORE they
        # are scheduled. The model computes a position id for every prompt and
        # generated token; past the capacity the positional-encoding table is
        # indexed out of bounds, which surfaces on CUDA as a device-side
        # assert that corrupts the CUDA context and can crash the whole
        # serving process, not just this request.
        #
        # The hard ceiling is the MODEL's positional capacity, not the engine's
        # KV-window budget — the engine window may be configured (or resized)
        # larger than the checkpoint's ``max_seq_len``, and a request that fits
        # the engine budget but exceeds the model capacity used to crash in the
        # positional-encoding range check (serving deep-dive:
        # ``max_seq_len=128`` engine serving a ``max_seq_len=8`` model).
        budget = min(getattr(self.model, "max_seq_len", self.max_seq_len), self.max_seq_len)
        if len(input_ids) + request.max_new_tokens > budget:
            raise ValueError(
                f"Prompt has {len(input_ids)} tokens and max_new_tokens="
                f"{request.max_new_tokens}, but the model's context window is "
                f"{budget}; the request would exceed the context window and "
                "crash the forward pass"
            )

        req_id = request.request_id or new_request_id()

        seq = Sequence(
            request_id=req_id,
            prompt=request.prompt,
            input_ids=input_ids,
            status=RequestState.WAITING,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            logit_bias=request.logit_bias,
            logits_processor=request.logits_processor,
            stop=request.stop,
        )

        # Reject a *different* request that reuses an active request_id. The slot allocator keys KV slots by request_id, so two
        # distinct requests claiming the same id would both write into the
        # same slot — cross-request contamination plus a freed-slot reuse when
        # the first finishes. We must NOT reject unconditionally: the engine's
        # own ``generate_request`` -> ``stream_request`` re-adds the SAME
        # logical request (double-add contract), and the streaming reap loop
        # explicitly removes every copy. Only a request whose content differs
        # from the active holder's is a genuine collision.
        if request.request_id is not None:
            added = self.scheduler.add_sequence_if_not_conflicting(
                seq,
                matches=lambda existing: (
                    existing.prompt == seq.prompt
                    and existing.max_new_tokens == seq.max_new_tokens
                    and existing.temperature == seq.temperature
                    and existing.top_k == seq.top_k
                    and existing.top_p == seq.top_p
                    and existing.repetition_penalty == seq.repetition_penalty
                    and existing.frequency_penalty == seq.frequency_penalty
                    and existing.presence_penalty == seq.presence_penalty
                    and existing.logit_bias == seq.logit_bias
                    and existing.stop == seq.stop
                ),
            )
            if not added:
                raise ValueError(
                    f"request_id '{req_id}' is already in use by a different active "
                    "request; duplicate request ids would share one KV slot"
                )
        else:
            self.scheduler.add_sequence(seq)
        return req_id

    def _emit_tokens(
        self,
        sequence: Sequence,
        new_token_ids: list[int],
        stops: list[str] | None,
        max_stop_len: int,
        buffer: str,
    ) -> tuple[list[str], bool, str]:
        """Decode ``new_token_ids`` into text chunks, honouring stop sequences.

        Shared by both the finished-sequence drain and the post-step token
        emission paths in :meth:`stream_request`. ``buffer`` carries over
        any un-yielded tail from the previous call (the last
        ``<max_stop_len>`` characters, held for cross-token-boundary suffix
        checking). Returns a triple:

        - ``chunks``: list of text chunks to yield to the caller.
        - ``stop_hit``: True when a stop sequence matched as a suffix — the
          caller should terminate the streaming generator.
        - ``buffer``: remaining un-yielded buffer text for the next call.

        When ``stops`` is None / empty, each decoded chunk is returned
        directly and the buffer is returned unchanged (it stays empty).
        """
        chunks: list[str] = []
        stop_hit = False

        # Normalize to a tuple — HF tokenizers can expose ``eos_token_id`` as a
        # list, and an int-vs-list equality never fires (list-eos
        # regression): the drain would emit the EOS token's text.
        eos_ids = normalize_eos_ids(getattr(self.tokenizer, "eos_token_id", None))
        for token_id in new_token_ids:
            # The EOS token ends generation; never emit its decoded text
            # (parity with the eager/speculative backends).
            # ``_lock_step_post`` already appended it and marked the sequence
            # FINISHED, so the drain here simply stops short of the EOS.
            if eos_ids and token_id in eos_ids:
                break
            # Decode the sequence's ids as a growing document, so a character
            # split across tokens is emitted whole instead of as U+FFFD.
            if sequence._decoder is None:
                from llm.tokenization.tokenizer import IncrementalDecoder

                sequence._decoder = IncrementalDecoder(self.tokenizer)
            text_chunk = sequence._decoder.push(token_id)
            if stops and text_chunk:
                buffer += text_chunk
                for s in stops:
                    if buffer.endswith(s):
                        prefix = buffer[: len(buffer) - len(s)]
                        if prefix:
                            chunks.append(prefix)
                        sequence.status = RequestState.FINISHED
                        stop_hit = True
                        return chunks, stop_hit, ""
                # No stop match — yield the safe prefix (everything beyond
                # the last max_stop_len characters) and keep the tail.
                if len(buffer) > max_stop_len:
                    safe_len = len(buffer) - max_stop_len
                    chunks.append(buffer[:safe_len])
                    buffer = buffer[safe_len:]
            else:
                chunks.append(text_chunk)

        return chunks, stop_hit, buffer

    def _flush_decoder_tail(self, sequence: Sequence | None, buffer: str) -> list[str]:
        """Text the sequence's incremental decoder still holds, ready to yield.

        A stream that ends on EOS or on the token budget can stop in the middle
        of a multi-byte character; the decoder holds those bytes until the rest
        arrives, and nothing ever arrives. Dropping them truncates the reply, so
        every exit path in :meth:`stream_request` funnels through here.

        ``sequence`` is optional because the loop can leave without a sequence in
        hand (the scheduler dropping it mid-stream); there is then no decoder to
        flush and an empty result is correct.
        """
        if sequence is None or sequence._decoder is None:
            return []
        tail = sequence._decoder.finalize()
        pending = buffer + tail
        return [pending] if pending else []

    def stream_request(
        self,
        request: GenerationRequest,
    ):
        """Run a request to completion, yielding decoded text chunks.

        Honours ``stop`` sequences: when the accumulated generated text
        (post-prompt) ends with any stop string, generation halts and the
        stop string itself is excluded from the yielded output (OpenAI
        semantics).
        """
        req_id = self.add_request(request)
        from llm.generation.eager import _normalize_stop

        stops = _normalize_stop(request.stop)
        max_stop_len = max((len(s) for s in stops), default=0) if stops else 0
        buffer = ""
        emitted = 0
        try:
            while True:
                seq = self.scheduler.get_sequence(req_id)
                if seq is None:
                    break
                if seq.is_finished():
                    chunks, stop_hit, buffer = self._emit_tokens(
                        seq, seq.generated_ids[emitted:], stops, max_stop_len, buffer
                    )
                    yield from chunks
                    if stop_hit:
                        # A stop-sequence match finished the request/sequence
                        # *outside* a step, so ``_lock_step_post`` never ran its
                        # free path — release the slot here or it leaks.
                        with self._step_lock:
                            self._release_request_slot_by_id(req_id)
                        return
                    # The sequence is already finished, so after draining the tail
                    # buffer there is nothing left to stream. Return (not
                    # ``break``) for the same reason as before: the post-loop
                    # flush would emit the SAME tail a second time. The decoder's
                    # held bytes are drained here because this is an exit path.
                    yield from self._flush_decoder_tail(seq, buffer)
                    return
                self.step()
                # Reuse the ``seq`` reference captured BEFORE the step (from
                # the ``get_sequence`` at the top of this iteration). The
                # post-step re-fetch was a race: a concurrent generator's
                # ``step()`` -> ``Scheduler.schedule()`` can evict a just-
                # finished sequence from ``running`` between our ``step()``
                # releasing ``_step_lock`` and this ``get_sequence``
                # re-acquiring the scheduler lock, so the re-fetch returned
                # ``None`` and the final step's token(s) were silently
                # dropped (concurrent stream truncation). The
                # ``Sequence`` object itself is never destroyed until the
                # ``finally`` reap below, and ``step()`` appended this
                # iteration's tokens to ``seq.generated_ids`` in place, so
                # the already-held reference drains them correctly.
                chunks, stop_hit, buffer = self._emit_tokens(
                    seq, seq.generated_ids[emitted:], stops, max_stop_len, buffer
                )
                yield from chunks
                if stop_hit:
                    # Same leak vector as above.
                    with self._step_lock:
                        self._release_request_slot_by_id(req_id)
                    return
                emitted = len(seq.generated_ids)
                if seq.is_finished():
                    break
            yield from self._flush_decoder_tail(seq, buffer)
        finally:
            # Cleanup for ANY exit path — including an *abandoned* generator.
            # ``stream_request`` is the sequence's only stepper; when the
            # consumer disconnects (gen.close() / GC) it can never advance the
            # sequence again, so a RUNNING sequence with its slot allocated
            # would otherwise leak one ``max_batch_size`` slot per disconnect
            # . Reap the sequence and release its slot here;
            # ``_release_request_slot_by_id`` is a no-op if it was already
            # freed (normal completion, stop-halt, forward failure). Loop
            # because a caller may have added the request twice (a stray
            # ``add_request`` before streaming) — every copy must be reaped.
            #
            # ``scheduler.remove`` mutates the LIVE ``running``/``waiting``
            # lists, so it MUST run under ``_step_lock`` like every other
            # engine mutation — otherwise it races with ``_lock_step_pre``
            # iterating the ``running`` list a concurrent ``step()`` returned,
            # and the mid-iteration pop silently skips/duplicates a sequence
            # for that step (a regression the fix
            # originally left un-serialized).
            with self._step_lock:
                while self.scheduler.remove(req_id) is not None:
                    self._release_request_slot_by_id(req_id)

    def generate_request(self, request: GenerationRequest) -> str:
        """Run a request to completion and return prompt + generated text."""
        chunks = list(self.stream_request(request))
        return request.prompt + "".join(chunks)

    def batch_generate_requests(self, requests: list[GenerationRequest]) -> list[str]:
        """Run multiple requests sequentially through the batching engine."""
        return [self.generate_request(request) for request in requests]

    @torch.no_grad()
    def step(self) -> StepStats:
        """Run one inference step (sync wrapper).

        The whole step — pre-compute, model forward, post-compute — holds
        ``self._step_lock`` so two concurrent ``step()`` calls can never both
        run the forward against the same slots and append two tokens to the
        same sequence from one logical step (a real corruption when the
        ``batched`` backend serves concurrent HTTP requests from FastAPI's
        threadpool). Holding the lock across the forward does NOT serialize
        request enqueueing: :meth:`add_request` never takes the step lock, so
        new requests still arrive in parallel. The forward is the only code
        that mutates the KV caches / slot bookkeeping the post step reads, so
        this is exactly what the lock needs to guard.

        Returns:
            :class:`StepStats` describing the step. ``scheduled`` is the
            effective batch size; ``total_active_slots`` is the engine's
            full slot pool (denominator for ``llm_batch_fill_ratio``).
        """
        with self._step_lock:
            inputs = self._lock_step_pre()
            if inputs is None:
                stats = StepStats(scheduled=0, total_active_slots=self.slot_allocator.total_slots)
            else:
                result = self._forward_and_sample(inputs)
                stats = self._lock_step_post(result)
            if self._on_step is not None:
                self._on_step(stats)
        return stats

    async def step_async(self) -> StepStats:
        """Run one inference step, yielding to the event loop during the forward.

        Identical contract to :meth:`step`, but the model forward runs
        in a worker thread via :func:`asyncio.to_thread`. The lock is
        only held for the bookkeeping portions (pre + post). This lets
        the FastAPI event loop keep processing I/O (other requests,
        health checks, /metrics scrapes) while a forward pass runs.

        .. warning::
           On the PAGED path (``paged_kv_cache`` set) the forward mutates the
           block manager (allocation / extension / copy-on-write of shared
           prefix blocks) which is NOT thread-safe. Two
           overlapping ``step_async`` calls would interleave those mutations
           and corrupt the block table. Production serving uses the
           synchronous :meth:`step` (which holds the lock across the whole
           forward) via ``run_in_threadpool``; callers that enable paged
           attention + prefix caching must use :meth:`step`, not
           ``step_async``, until the cache is externally synchronized.

        Raises:
            RuntimeError: On the paged path. The warning above used to be
                documentation only, and a caller that missed it got no signal at
                all: four overlapping ``step_async`` calls on a
                ``use_paged_attention=True, enable_prefix_cache=True`` engine
                returned four normal ``StepStats``. On CPU the GIL serialises
                every ``torch`` call, so that specific run happened not to
                corrupt anything — which is exactly why an unenforced
                prohibition is dangerous: it looks fine until the forwards
                actually overlap. This refuses instead of relying on the reader,
                matching how the rest of the file treats its lock contract.

        Returns:
            :class:`StepStats` (same fields as :meth:`step`).
        """
        if self.paged_kv_cache is not None:
            raise RuntimeError(
                "step_async is not safe with use_paged_attention: the forward mutates the paged "
                "block manager (allocation / extension / copy-on-write of shared prefix blocks) "
                "outside the step lock, so overlapping calls corrupt the block table. Use step() "
                "instead, which holds the lock across the whole forward."
            )
        with self._step_lock:
            inputs = self._lock_step_pre()
        if inputs is None:
            stats = StepStats(scheduled=0, total_active_slots=self.slot_allocator.total_slots)
        else:
            result = await asyncio.to_thread(self._forward_and_sample, inputs)
            with self._step_lock:
                stats = self._lock_step_post(result)
        if self._on_step is not None:
            with self._step_lock:
                self._on_step(stats)
        return stats

    def _lock_step_pre(self) -> _StepInputs | None:
        """Acquire work from the scheduler and build the dense batch.

        Caller MUST hold ``self._step_lock``. Returns ``None`` when
        there is no work to do (idle engine).
        """
        running_sequences = self.scheduler.schedule()
        if not running_sequences:
            return None

        batch_size = len(running_sequences)

        batch_input_ids_list: list[list[int]] = []
        batch_position_ids_list: list[list[int]] = []
        batch_slots_list: list[int] = []
        seq_input_lengths: list[int] = []
        prefix_full_hits: list[bool] = []

        for seq in running_sequences:
            slot = self.slot_allocator.allocate(seq.request_id)
            batch_slots_list.append(slot)
            prefix_full_hit = False

            if len(seq.generated_ids) == 0:
                # Dense path prefix replay: ``_copy_kv_between_slots`` copies
                # the cached K/V into a fresh slot and only the final prompt
                # token runs through the model.
                use_prefix_shortcut = self.prefix_cache is not None and self.paged_kv_cache is None
                cached = self.prefix_cache.get(seq.input_ids) if use_prefix_shortcut else None
                if cached is not None and cached[1] == len(seq.input_ids):
                    src_slot, prefix_len = cached
                    if src_slot != slot:
                        self._copy_kv_between_slots(src_slot, slot, prefix_len)
                    ids = [seq.input_ids[-1]]
                    pos_ids = [prefix_len - 1]
                    prefix_full_hit = True
                elif (
                    self.paged_kv_cache is not None
                    and self.paged_kv_cache.enable_prefix_cache
                    and len(seq.input_ids) > 0
                ):
                    # Paged path prefix replay. An exact
                    # full-prompt match stages the cached blocks into the new
                    # sequence SHARED (refcounted — ``stage_prefix`` forks
                    # them) and runs only the final prompt token, mirroring
                    # the dense shortcut: the model re-writes that token's K/V
                    # at position N-1, which is idempotent with the cached
                    # value, and ``PagedKVCache.update`` copy-on-writes if the
                    # boundary block is still shared so the cache owner's K/V
                    # is never corrupted.
                    prefix_blocks = self.paged_kv_cache.try_get_prefix_blocks(seq.input_ids)
                    if prefix_blocks is not None:
                        self.paged_kv_cache.stage_prefix(slot, prefix_blocks, len(seq.input_ids) - 1)
                        ids = [seq.input_ids[-1]]
                        pos_ids = [len(seq.input_ids) - 1]
                        prefix_full_hit = True
                    else:
                        ids = seq.input_ids
                        pos_ids = list(range(len(ids)))
                else:
                    ids = seq.input_ids
                    pos_ids = list(range(len(ids)))
            else:
                ids = [seq.generated_ids[-1]]
                pos_val = seq.total_len - 1
                pos_ids = [pos_val]

            batch_input_ids_list.append(ids)
            batch_position_ids_list.append(pos_ids)
            seq_input_lengths.append(len(ids))
            prefix_full_hits.append(prefix_full_hit)

        max_len = max(seq_input_lengths)
        pad_id = 0
        if hasattr(self.tokenizer, "pad_token_id") and self.tokenizer.pad_token_id is not None:
            pad_id = self.tokenizer.pad_token_id

        # Build the padded batch on CPU and transfer it in ONE copy per tensor.
        # The previous loop allocated a CUDA tensor per row and copied each into
        # the padded matrix (2B small H2D copies per step); at batch 32 that was
        # measurable in the engine's pre-step. ``pad_sequence`` keeps the same
        # pad value semantics and produces the identical [B, max_len] arrays.
        padded_input_ids = pad_sequence(
            [torch.tensor(ids, dtype=torch.long) for ids in batch_input_ids_list],
            batch_first=True,
            padding_value=pad_id,
        ).to(self.device)
        padded_position_ids = pad_sequence(
            [torch.tensor(positions, dtype=torch.long) for positions in batch_position_ids_list],
            batch_first=True,
            padding_value=0,
        ).to(self.device)
        batch_indices = torch.tensor(batch_slots_list, dtype=torch.long, device=self.device)

        q_len = max_len
        k_len = self.max_seq_len

        col_indices = torch.arange(k_len, device=self.device).reshape(1, 1, 1, -1)
        # The causal attention mask must be built from the *real* position
        # ids, which are only known after the per-row fill below. Building
        # it from the freshly-allocated (all-zero) ``padded_position_ids``
        # collapsed every query row to q_pos=0, so decode attention could
        # only ever see the first prompt token's KV and outputs diverged
        # from the eager backend after a few decode steps. All-True
        # (masked) by default; the visible causal region for each query
        # row is set after the fill.
        run_attn_mask = torch.ones((batch_size, 1, q_len, k_len), dtype=torch.bool, device=self.device)

        # Sparse/streaming scheme: when the served model carries an
        # ``attn_sparse`` scheme, fold its sink+window pattern into the mask so the
        # batched/paged serving path actually constrains keys instead of silently
        # running dense (the decoder's own auto-mask is bypassed here because the
        # engine always supplies an explicit ``attn_mask``). The pattern is
        # absolute-position based over the full key window; per query row it is
        # indexed by the real position id below and OR-ed with the causal mask.
        sparse_mask_out = self._sparse_pattern_mask(k_len)

        # Build the causal overlay for the whole batch in one broadcast:
        # True = mask out columns > position[s] (the sdpa wrapper's
        # convention), so each query position s sees keys 0..position[s].
        # Padded query columns (j >= real row length) are masked fully.
        # The previous per-row loop wrote one [q_len, k_len] slice per row;
        # at batch 32 this was one of the larger pre-step costs.
        run_attn_mask = col_indices > padded_position_ids[:, None, :, None]
        real_query_columns = torch.arange(q_len, device=self.device).reshape(1, q_len, 1) < (
            torch.tensor(seq_input_lengths, dtype=torch.long, device=self.device).reshape(-1, 1, 1)
        )
        run_attn_mask = run_attn_mask | (~real_query_columns)[:, None, :, :]
        if sparse_mask_out is not None:
            # Fold the sparse pattern for each query row's real absolute
            # position (sink + window), on top of the causal mask.
            run_attn_mask = run_attn_mask | sparse_mask_out[padded_position_ids].unsqueeze(1)

        return _StepInputs(
            running_sequences=running_sequences,
            batch_slots_list=batch_slots_list,
            seq_input_lengths=seq_input_lengths,
            prefix_full_hits=prefix_full_hits,
            padded_input_ids=padded_input_ids,
            padded_position_ids=padded_position_ids,
            batch_indices=batch_indices,
            run_attn_mask=run_attn_mask,
            batch_size=batch_size,
        )

    def _forward_and_sample(self, inputs: _StepInputs) -> _StepResult:
        """Run the model forward and sampling WITHOUT holding the lock.

        This is the expensive path: ~ ms of GPU/CPU work depending on
        batch size and model size. The lock is released for the entire
        duration so other threads can pre-/post-compute in parallel.

        On forward failure we record the exception in the result so
        the caller can free slots + clean up state under the lock
        (so the engine stays consistent even when a forward raises).
        """
        try:
            if self.model is None:
                raise RuntimeError("engine model was unloaded")
            logits, _ = self.model(
                input_ids=inputs.padded_input_ids,
                position_ids=inputs.padded_position_ids,
                kv_caches=self.kv_caches if self.paged_kv_cache is None else None,
                paged_kv_cache=self.paged_kv_cache,
                use_cache=True,
                batch_indices=inputs.batch_indices,
                attn_mask=inputs.run_attn_mask,
            )
        except BaseException as exc:  # noqa: BLE001 - propagate via result
            # A model-forward failure (OOM, kernel error, unloaded engine) is
            # shared by every row in the batch and must abort the whole step.
            return _StepResult(inputs=inputs, forward_failed=exc)

        next_token_ids: list[int] = [-1] * len(inputs.seq_input_lengths)
        failed_rows: list[int] = []
        prepared: list[tuple[int, Sequence, torch.Tensor]] = []

        def fail_row(row: int, exc: BaseException) -> None:
            # A PER-ROW sampling / penalty failure (a bad sampling param that
            # slipped past schema validation, an undecodable token, a
            # non-finite row) is row-local: FINISHED + slot-released by
            # post-compute while healthy rows continue. Log loud so operators
            # see the 4xx-class cause; it is not a shared forward failure.
            logger.error(
                "batched engine: row %d (request %s) sampling failed: %s: %s",
                row,
                getattr(inputs.running_sequences[row], "request_id", "?"),
                type(exc).__name__,
                exc,
            )
            failed_rows.append(row)

        for i, length in enumerate(inputs.seq_input_lengths):
            try:
                seq = inputs.running_sequences[i]
                seq_logits = logits[i, length - 1, :]
                # The pad token must never be emitted (the eager backend
                # masks it the same way); without this the engine can
                # sample pad and diverge from eager. But when pad == eos
                # (GPT-2/Qwen2.5 HF tokenizers, or the HFTokenizer
                # fallback), masking the shared id would suppress the EOS
                # halt signal and every request would run to
                # max_new_tokens.
                pad_id = getattr(self.tokenizer, "pad_token_id", None)
                if pad_id is not None and 0 <= pad_id < seq_logits.size(-1):
                    eos_ids = normalize_eos_ids(getattr(self.tokenizer, "eos_token_id", None))
                    if not (eos_ids and pad_id in eos_ids):
                        seq_logits = seq_logits.clone()
                        seq_logits[pad_id] = float("-inf")
                # Sample only tokenizer-decodable ids: a padded-vocab or
                # BPE/HF model served with a smaller-vocab tokenizer would
                # otherwise sample a tail id and crash in ``_emit_tokens`` at
                # ``tokenizer.decode([id])`` (KeyError), while eager and
                # speculative mask it on every step.
                mask_undecodable_logits(seq_logits, getattr(self.tokenizer, "vocab_size", None))
                context_ids = seq.input_ids + seq.generated_ids
                seq_logits = apply_penalties(
                    seq_logits,
                    context_ids,
                    repetition_penalty=seq.repetition_penalty,
                    frequency_penalty=seq.frequency_penalty,
                    presence_penalty=seq.presence_penalty,
                    logit_bias=seq.logit_bias,
                )
                # Constrained decoding, applied where the eager backend applies
                # it: after the additive penalties and before sampling, so a
                # penalty can never resurrect a masked token. Dropping this
                # made ``response_format`` inert on the batched backend — the
                # shipped production config — returning unconstrained prose
                # with a 200.
                if seq.logits_processor is not None:
                    # The processor's contract is ``(logits, text_so_far)``.
                    # ``seq.output_text`` is only filled in by the emission
                    # drain, which runs in post-compute — one step behind this
                    # sampling loop — so the text is derived from the ids
                    # generated so far instead, matching what the eager backend
                    # accumulates.
                    produced = self.tokenizer.decode(seq.generated_ids) if seq.generated_ids else ""
                    seq_logits = seq.logits_processor(seq_logits, produced)
                prepared.append((i, seq, seq_logits))
            except (ValueError, KeyError, IndexError) as exc:
                fail_row(i, exc)

        # Validate the whole prepared batch with ONE host read. The sampler's
        # per-row guard would synchronise once per row (measured 3 syncs/row
        # before it was folded to one); at batch 32 that was a measurable part
        # of a decode step. ``-inf`` mask entries remain legal here: they are
        # how pad/undecodable ids are represented.
        finite_rows: list[bool] = []
        if prepared:
            stacked = torch.stack([entry[2] for entry in prepared])
            finite = torch.isfinite(stacked)
            bad_rows = (~finite.any(dim=-1)) | torch.isnan(stacked).any(dim=-1) | torch.isposinf(stacked).any(dim=-1)
            finite_rows = (~bad_rows).tolist()

        for (row, seq, seq_logits), row_is_finite in zip(prepared, finite_rows, strict=True):
            if not row_is_finite:
                fail_row(row, ValueError("logits must contain finite entries and no NaN/+inf"))
                continue
            try:
                next_token_ids[row] = sample_next_token(
                    seq_logits,
                    temperature=seq.temperature,
                    top_k=seq.top_k,
                    top_p=seq.top_p,
                    validate=False,
                )
            except (ValueError, KeyError, IndexError) as exc:
                fail_row(row, exc)
        if failed_rows and len(failed_rows) == len(next_token_ids):
            # Every row in the batch failed — roll it up into a forward
            # failure so the engine-level livelock guard marks
            # the whole batch FINISHED instead of re-scheduling it forever.
            return _StepResult(
                inputs=inputs,
                forward_failed=RuntimeError(f"all {len(failed_rows)} batched rows failed to sample a token"),
            )

        return _StepResult(inputs=inputs, next_token_ids=next_token_ids, failed_rows=failed_rows)

    def _release_request_slots(self, request_id: str, slot: int) -> None:
        """Return a request's KV slot, prefix-cache entry and paged blocks.

        Shared by the finished-in-step path (:meth:`_lock_step_post`), the
        stop-sequence termination path (:meth:`stream_request`) and the
        forward-failure path. Omitting this anywhere leaves the slot
        permanently leaked: the scheduler filters FINISHED
        sequences out of ``running`` without ever freeing their slot, so a
        slot leaked per stop-terminated request eventually exhausts the pool
        and every ``allocate()`` raises ``No free slots available in KV
        cache``.
        """
        self.slot_allocator.free(request_id)
        if self.prefix_cache is not None:
            # The slot is back in the free pool; a later request may reuse it
            # and overwrite the cached K/V. A leftover prefix entry would
            # replay stale/in-flight K/V on a prompt match.
            self.prefix_cache.invalidate_for_slot(slot)
        if self.paged_kv_cache is not None:
            # ``seq_id`` == slot id in the paged path.
            self.paged_kv_cache.free(slot)

    def _release_request_slot_by_id(self, request_id: str) -> None:
        """Release a request's slot, resolving the slot id from the allocator.

        Caller MUST hold ``self._step_lock`` (the same contract as
        :meth:`_lock_step_post`) — this mutates the shared allocator /
        prefix cache / paged pool. No-op when the request no longer holds a
        slot (e.g. it already finished inside a step and was released there).
        """
        slot = self.slot_allocator.get_slot(request_id)
        if slot < 0:
            return
        self._release_request_slots(request_id, slot)

    def _lock_step_post(self, result: _StepResult) -> StepStats:
        """Append sampled tokens, free slots, mark finished sequences.

        Caller MUST hold ``self._step_lock``. If the forward failed,
        we free the slots we allocated in pre but don't append any
        token — the sequences are left in their previous state.
        """
        inputs = result.inputs
        if result.forward_failed is not None:
            # Free the slots we allocated in pre, and mark the sequences
            # FINISHED so the next ``schedule()`` drops them. Without the
            # status flip a persistently-failing sequence (OOM, bad token
            # id, shape mismatch) stays RUNNING and is re-scheduled every
            # step — re-allocated, re-forwarded, re-failed — livelocking
            # the whole engine past the first error.
            for i, seq in enumerate(inputs.running_sequences):
                seq.status = RequestState.FINISHED
                self._release_request_slots(seq.request_id, inputs.batch_slots_list[i])
            raise result.forward_failed

        # Normalized EOS ids for the finish check below (see the comment at
        # the comparison site for the list-eos regression).
        eos_ids = normalize_eos_ids(getattr(self.tokenizer, "eos_token_id", None))
        failed = set(result.failed_rows)
        for i, seq in enumerate(inputs.running_sequences):
            if i in failed:
                # Per-row sampling failure: fail ONLY this
                # request — release its slot and mark it FINISHED so the next
                # ``schedule()`` drops it, mirroring the forward-failure
                # handling above without touching the healthy rows.
                seq.status = RequestState.FINISHED
                self._release_request_slots(seq.request_id, inputs.batch_slots_list[i])
                continue
            token_id = result.next_token_ids[i]
            seq.append_token_id(token_id)

            # Dense path maintains the dense SlotPrefixCache; the paged path
            # maintains its own block cache via PagedKVCache.add_prefix.
            if (
                self.prefix_cache
                and self.paged_kv_cache is None
                and len(seq.generated_ids) == 1
                and not inputs.prefix_full_hits[i]
            ):
                self.prefix_cache.put(seq.input_ids, inputs.batch_slots_list[i], len(seq.input_ids))

            if (
                self.paged_kv_cache is not None
                and self.paged_kv_cache.enable_prefix_cache
                and len(seq.generated_ids) == 1
                and not inputs.prefix_full_hits[i]
            ):
                # Register the just-prefilled prompt's blocks for future
                # replay. At this instant the block table holds exactly the
                # prompt's blocks (decode has not extended it yet), so the
                # cached prefix is the full prompt. Skipped for a prefix-hit
                # sequence (it shared the owner's blocks — re-registering the
                # same hash to this seq would make its free() wrongly evict
                # the owner's entry).
                slot = inputs.batch_slots_list[i]
                self.paged_kv_cache.add_prefix(slot, seq.input_ids, self.paged_kv_cache.get_block_table(slot))

            if (
                # Normalize to a tuple — HF tokenizers can expose
                # ``eos_token_id`` as a list, and an int-vs-list equality
                # never fires (list-eos regression; the drain above was
                # fixed the same way, this comparison was missed).
                (eos_ids is not None and token_id in eos_ids)
                or len(seq.generated_ids) >= seq.max_new_tokens
                or seq.total_len >= self.max_seq_len
            ):
                seq.status = RequestState.FINISHED
                self._release_request_slots(seq.request_id, inputs.batch_slots_list[i])

        return StepStats(
            scheduled=inputs.batch_size,
            total_active_slots=self.slot_allocator.total_slots,
        )

    def set_step_observer(self, callback: Callable[[StepStats], None] | None) -> None:
        """Install or clear a per-step observer (used for metric publishing).

        The callback runs at the end of every :meth:`step` call, under
        ``self._step_lock``, with the :class:`StepStats` for that step.
        Pass ``None`` to remove a previously installed observer.
        """
        self._on_step = callback

    def unload_model(self):
        """Release model, KV caches and all scheduler state.

        Clears model weights, both legacy and paged KV caches, prefix
        cache, slot allocator mappings, and scheduler queues so that
        GPU memory is freed and the engine is reusable after this call.
        """
        self.model = None
        self.kv_caches = []
        self.paged_kv_cache = None
        self._on_step = None

        self.scheduler.clear()
        self.slot_allocator.seq_to_slot.clear()
        self.slot_allocator.free_slots = set(range(self.slot_allocator.total_slots))

        if self.prefix_cache is not None:
            self.prefix_cache._entries.clear()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
