"""Shared token sampling utilities for generation backends."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

import torch


def normalize_eos_ids(
    eos_token_id: int | list[int] | tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Return the tokenizer's EOS id(s) as a plain tuple of ints.

    HF tokenizers can expose ``eos_token_id`` as a list/sequence; a raw
    ``token_id == eos_id`` int-vs-list comparison silently never matches, so
    every generation backend would run to ``max_new_tokens`` with post-EOS
    junk folded into the output (the same shape the RLHF trainer guards with
    ``_normalize_eos_ids``). ``None`` becomes ``()`` (no
    EOS halting, e.g. the serving fallback character tokenizer).
    """
    if eos_token_id is None:
        return ()
    if isinstance(eos_token_id, (list, tuple)):
        return tuple(int(e) for e in eos_token_id)
    return (int(eos_token_id),)


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: list[int],
    repetition_penalty: float,
) -> torch.Tensor:
    """Apply repetition penalty in-place on 1D logits.

    Token ids outside ``[0, vocab_size)`` are silently dropped, matching
    the other penalty helpers (:func:`apply_frequency_penalty`,
    :func:`apply_presence_penalty`, :func:`apply_logit_bias`). Without
    this the ``torch.gather`` below raises an out-of-bounds error for any
    id that is not representable in these logits (e.g. a truncation or
    API boundary passing ids the model's vocabulary never produced).
    """
    # ``repetition_penalty <= 0`` silently corrupts the distribution: 0 divides
    # by zero (inf) and a negative value flips each seen score's sign,
    # producing non-finite or inverted logits. Values in (0, 1) legitimately
    # *encourage* repetition, so only reject <= 0. The guard
    # must run BEFORE the empty ``token_ids`` early-return below, or the
    # direct-API path with an empty history silently accepts a corrupt penalty
    # .
    if not math.isfinite(repetition_penalty):
        # NaN fails both `<= 0` and `== 1.0`, so it passed the guard below and the
        # early return, then wrote NaN into every seen token's score (measured:
        # 3 of 20 entries became NaN). The softmax that follows then produces a
        # NaN distribution and generation dies far from the cause.
        raise ValueError(f"repetition_penalty must be finite, got {repetition_penalty!r}")
    if repetition_penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty!r}")
    if repetition_penalty == 1.0 or not token_ids:
        return logits

    vocab_size = logits.size(-1)
    valid_ids = [tid for tid in token_ids if 0 <= tid < vocab_size]
    if not valid_ids:
        return logits

    adjusted = logits.clone()
    device = adjusted.device
    ids = torch.tensor(valid_ids, device=device)
    scores = torch.gather(adjusted, 0, ids)
    scores = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
    adjusted.scatter_(0, ids, scores)
    return adjusted


def apply_frequency_penalty(
    logits: torch.Tensor,
    token_ids: list[int],
    frequency_penalty: float,
) -> torch.Tensor:
    """Subtract ``frequency_penalty * count(token)`` from each seen token's logit.

    Implements the OpenAI-compatible ``frequency_penalty`` semantics
    (see https://platform.openai.com/docs/api-reference/chat/create):
    positive values penalise tokens in proportion to how often they
    have already appeared in the generated text. Zero (the default)
    is a no-op so callers don't need to special-case the off state.

    Args:
        logits: 1D ``[vocab_size]`` tensor. Not mutated.
        token_ids: List of token ids generated so far (may include
            duplicates; duplicates count toward the penalty).
        frequency_penalty: Penalty coefficient. ``0.0`` disables the
            adjustment; values typically live in ``[-2.0, 2.0]``.

    Returns:
        A new 1D tensor with the per-frequency penalty subtracted.
    """
    if not math.isfinite(frequency_penalty):
        # NaN compares False against == 0.0, so it slipped past the early return
        # and `-nan * counts` wrote NaN into every seen token's score.
        raise ValueError(f"frequency_penalty must be finite, got {frequency_penalty!r}")
    if frequency_penalty == 0.0 or not token_ids:
        return logits

    counts = Counter(token_ids)
    vocab_size = logits.size(-1)
    # Drop ids that fall outside the vocab — they're not representable
    # in these logits, so penalising them is meaningless and would
    # raise an index error on the scatter below.
    valid_ids = {tid: c for tid, c in counts.items() if 0 <= tid < vocab_size}
    if not valid_ids:
        return logits

    adjusted = logits.clone()
    device = adjusted.device
    ids = torch.tensor(list(valid_ids), device=device, dtype=torch.long)
    penalties = torch.tensor([valid_ids[tid] for tid in valid_ids], device=device, dtype=adjusted.dtype)
    adjusted.scatter_add_(
        0,
        ids,
        -frequency_penalty * penalties,
    )
    return adjusted


def apply_presence_penalty(
    logits: torch.Tensor,
    token_ids: list[int],
    presence_penalty: float,
) -> torch.Tensor:
    """Subtract a flat ``presence_penalty`` from each **seen** token's logit.

    Implements the OpenAI-compatible ``presence_penalty`` semantics
    (see https://platform.openai.com/docs/api-reference/chat/create):
    positive values penalise tokens that have appeared **at least
    once** in the generated text, encouraging the model to talk
    about new topics. The penalty is **flat** — a token that
    appeared 5 times is penalised the same as one that appeared
    once. That is the key distinction from
    :func:`apply_frequency_penalty`, which scales by count.

    Negative values *boost* seen tokens (less common, but valid per
    OpenAI's spec — useful when you want the model to stay on
    topic).

    Args:
        logits: 1D ``[vocab_size]`` tensor. Not mutated.
        token_ids: List of token ids generated so far. Order and
            duplicates are ignored — only the **set** matters.
        presence_penalty: Penalty coefficient. ``0.0`` is a no-op;
            values typically live in ``[-2.0, 2.0]``.

    Returns:
        A new 1D tensor with the flat per-presence penalty applied.
    """
    if not math.isfinite(presence_penalty):
        # Same NaN hole as the other helpers: `nan == 0.0` is False, so the early
        # return did not fire and `-nan` was scattered into every seen score.
        raise ValueError(f"presence_penalty must be finite, got {presence_penalty!r}")
    if presence_penalty == 0.0 or not token_ids:
        return logits

    vocab_size = logits.size(-1)
    # Only the set of seen ids matters, not the counts.
    seen = {tid for tid in token_ids if 0 <= tid < vocab_size}
    if not seen:
        return logits

    adjusted = logits.clone()
    device = adjusted.device
    ids = torch.tensor(list(seen), device=device, dtype=torch.long)
    adjusted.scatter_add_(
        0,
        ids,
        -presence_penalty * torch.ones(len(seen), device=device, dtype=adjusted.dtype),
    )
    return adjusted


def apply_logit_bias(
    logits: torch.Tensor,
    logit_bias: Mapping[Any, float] | None,
) -> torch.Tensor:
    """Add a per-token additive bias to 1D logits before sampling.

    Implements the OpenAI-compatible ``logit_bias`` semantics
    (see https://platform.openai.com/docs/api-reference/chat/create):
    the bias is added to the affected token's logit prior to
    sampling. Negative values discourage the token (down to ``-100``
    for a hard ban in OpenAI's spec); positive values encourage it
    (up to ``+100`` for near-exclusive selection).

    The bias is applied **after** the penalty helpers
    (:func:`apply_repetition_penalty`,
    :func:`apply_frequency_penalty`,
    :func:`apply_presence_penalty`). Rationale: a penalty subtracts
    to discourage repetition, and the bias is a user-intent override
    — applying it last lets the bias dominate any natural penalty
    the model would otherwise impose. This matches OpenAI's
    reference ordering (logit-bias is the final logit-stage
    modification before sampling).

    Args:
        logits: 1D ``[vocab_size]`` tensor. Not mutated.
        logit_bias: Mapping ``{token_id: bias}`` to add. Keys may
            be ``int`` (internal use) or ``str`` (JSON boundary —
            OpenAI's spec uses string keys because JSON object keys
            are always strings). String keys are coerced via
            ``int()`` and invalid entries are silently dropped.
            ``None`` or empty disables the adjustment.

    Returns:
        A new 1D tensor with the per-token bias added.
    """
    if not logit_bias:
        return logits
    # A non-finite bias makes the logit itself non-finite, and the softmax then
    # produces a NaN distribution. Unlike the nucleus filter, where NaN silently
    # disabled truncation, here nothing downstream can repair it: `nan` added to a
    # logit stays NaN. The spec bounds the value at -100..+100, so reject anything
    # that is not a finite number rather than letting it reach the sampler.
    for bias_value in logit_bias.values():
        if not math.isfinite(bias_value):
            raise ValueError(f"logit_bias values must be finite, got {bias_value!r}")

    vocab_size = logits.size(-1)
    # Drop ids that fall outside the vocab — they're not
    # representable in these logits, so biasing them is meaningless
    # and would raise an index error on the scatter below. Coerce
    # str→int for the JSON-boundary case (OpenAI's spec uses string
    # keys because JSON object keys are always strings).
    valid: dict[int, float] = {}
    for tid, bias in logit_bias.items():
        try:
            tid_int = int(tid)
        except TypeError, ValueError:
            continue
        if 0 <= tid_int < vocab_size:
            valid[tid_int] = float(bias)
    if not valid:
        return logits

    adjusted = logits.clone()
    device = adjusted.device
    ids = torch.tensor(list(valid), device=device, dtype=torch.long)
    biases = torch.tensor(list(valid.values()), device=device, dtype=adjusted.dtype)
    adjusted.index_add_(0, ids, biases)
    return adjusted


def apply_penalties(
    logits: torch.Tensor,
    token_ids: list[int],
    *,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    logit_bias: Mapping[Any, float] | None = None,
) -> torch.Tensor:
    """Apply the OpenAI logit-stage penalty pipeline in a single fused pass.

    Runs :func:`apply_repetition_penalty`, :func:`apply_frequency_penalty`,
    :func:`apply_presence_penalty` and :func:`apply_logit_bias` in the exact
    ordering and with identical semantics, but clones the ``[vocab]`` logits
    only once and builds the id/penalty tensors a single time instead of once
    per helper. The decode-loop hot paths (``stream_generate`` /
    ``batch_generate`` / continuous-batching / speculative) call this once per
    token; chaining the four helpers pays up to four full-vocab clones and up
    to six Python->tensor rebuilds (each a device sync) per token.

    Args:
        logits: 1D ``[vocab_size]`` tensor. Not mutated (it is cloned before
            any adjustment).
        token_ids: List of token ids generated so far. Duplicates count toward
            the frequency penalty; only their set matters for repetition and
            presence.
        repetition_penalty: ``> 0``; ``== 1.0`` (the default) disables it.
            Values in ``(0, 1)`` legitimately encourage repetition. ``<= 0``
            raises ``ValueError`` (matches :func:`apply_repetition_penalty`).
        frequency_penalty: OpenAI per-frequency penalty; ``0.0`` (the default)
            disables it.
        presence_penalty: OpenAI flat per-presence penalty; ``0.0`` (the
            default) disables it.
        logit_bias: OpenAI ``{token_id: bias}`` map; keys may be ``int`` or
            ``str`` (coerced via ``int()``; invalid entries dropped). ``None``
            or empty disables it.

    Returns:
        A new 1D tensor with every active penalty applied — identical to
        applying the four helpers in sequence. ``logits`` itself is returned
        unchanged when no penalty is active.
    """
    # Repetition-penalty validation must fire BEFORE the empty-``token_ids``
    # early return: every other penalty is a no-op on an empty history, but a
    # ``<= 0`` repetition penalty would corrupt sampling even when nothing has
    # been seen. Mirrors apply_repetition_penalty's guard ordering.
    if repetition_penalty != 1.0 and repetition_penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty!r}")
    # The same non-finite checks the four standalone helpers carry. This fused
    # path is the one the decode loops actually call, so leaving it unguarded
    # would make the helpers' guards decorative: measured, all four arguments
    # written as NaN reach the logits here and produce a NaN distribution.
    for label, value in (
        ("repetition_penalty", repetition_penalty),
        ("frequency_penalty", frequency_penalty),
        ("presence_penalty", presence_penalty),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
    if logit_bias:
        for bias_value in logit_bias.values():
            if not math.isfinite(bias_value):
                raise ValueError(f"logit_bias values must be finite, got {bias_value!r}")

    hist_active = repetition_penalty != 1.0 or frequency_penalty != 0.0 or presence_penalty != 0.0
    # logit_bias does not depend on the history: it must still be applied even
    # when ``token_ids`` is empty.
    if not logit_bias and not (hist_active and token_ids):
        return logits

    adjusted = logits.clone()
    device = adjusted.device
    vocab_size = adjusted.size(-1)

    if hist_active and token_ids:
        # One Counter pass yields every token we touch plus its multiplicity
        # (frequency needs the count; repetition/presence use just the id set).
        # Out-of-vocab ids are dropped — penalising them is meaningless and the
        # scatter below would index out of range.
        valid: dict[int, int] = {t: c for t, c in Counter(token_ids).items() if 0 <= t < vocab_size}
        if valid:
            ids = torch.tensor(list(valid), device=device, dtype=torch.long)
            if repetition_penalty != 1.0:
                scores = torch.gather(adjusted, 0, ids)
                scores = torch.where(
                    scores < 0,
                    scores * repetition_penalty,
                    scores / repetition_penalty,
                )
                adjusted.scatter_(0, ids, scores)
            if frequency_penalty != 0.0:
                counts = torch.tensor([valid[t] for t in valid], device=device, dtype=adjusted.dtype)
                adjusted.scatter_add_(0, ids, -frequency_penalty * counts)
            if presence_penalty != 0.0:
                adjusted.scatter_add_(
                    0,
                    ids,
                    -presence_penalty * torch.ones(len(valid), device=device, dtype=adjusted.dtype),
                )

    if logit_bias:
        bias_valid: dict[int, float] = {}
        for tid, bias in logit_bias.items():
            try:
                tid_int = int(tid)
            except TypeError, ValueError:
                continue
            if 0 <= tid_int < vocab_size:
                bias_valid[tid_int] = float(bias)
        if bias_valid:
            bias_ids = torch.tensor(list(bias_valid), device=device, dtype=torch.long)
            biases = torch.tensor(list(bias_valid.values()), device=device, dtype=adjusted.dtype)
            adjusted.index_add_(0, bias_ids, biases)

    return adjusted


def mask_undecodable_logits(logits: torch.Tensor, tokenizer_vocab_size: int | None) -> None:
    """Mask every logit whose token id the tokenizer cannot decode.

    ``sample_next_token`` returns any id in ``[0, model_vocab)``; when the
    model's vocabulary is *larger* than the tokenizer's (a padded vocab, or a
    BPE/HF model served with a char tokenizer), sampling a tail id used to
    crash mid-stream — ``tokenizer.decode([token_id])`` raises ``KeyError``
    after part of the text was already yielded. The penalty
    helpers already guard out-of-range ids; the sampled id itself must be
    bounded to the tokenizer's decodeable range too, by zeroing the tail
    probability mass (equivalently pinning those logits to ``-inf``).

    Args:
        logits: 1D ``[vocab_size]`` or ``[B, vocab_size]`` logits. Mutated
            in place.
        tokenizer_vocab_size: The tokenizer's decodeable vocabulary size.
            ``None`` or ``>=`` the logits' vocab means nothing to mask.
    """
    if tokenizer_vocab_size is None:
        return
    vocab_size = logits.size(-1)
    if tokenizer_vocab_size >= vocab_size:
        return
    if logits.dim() == 1:
        logits[tokenizer_vocab_size:] = -float("inf")
    else:
        logits[:, tokenizer_vocab_size:] = -float("inf")


def _require_finite_logits(logits: torch.Tensor) -> None:
    """Reject non-finite logits before they become a sampling distribution.

    ``softmax`` of a row containing ``nan``/``+inf`` is ``nan``; greedy sampling
    then silently returns index 0 (``argmax`` of NaN), and non-greedy sampling
    dies later inside ``torch.multinomial`` with a message that names neither
    the logits nor the model. A NaN forward pass must be reported at the
    boundary instead of being turned into a token.
    """
    # ``-inf`` is a legitimate mask value: the serving engine masks pad tokens
    # and ``mask_undecodable_logits`` masks ids the tokenizer cannot decode, both
    # before calling the sampler. Reject only NaN and +inf, and reject a row
    # with no finite entry at all (an all-``-inf`` row has no token to choose).
    # Both predicates are reduced on-device and read with ONE host sync; doing
    # them as separate ``bool(...)`` calls costs two extra synchronizations per
    # sampled row (measured 3 syncs per row in the batched engine).
    finite = torch.isfinite(logits)
    flags = torch.stack(
        (
            finite.any(dim=-1).all(),
            torch.isnan(logits).any() | torch.isposinf(logits).any(),
        )
    )
    has_finite_row, has_invalid = flags.tolist()
    if not has_finite_row:
        raise ValueError("logits must contain at least one finite entry per row")
    if has_invalid:
        raise ValueError("logits must not contain NaN or +inf")


def sampling_probs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    validate: bool = True,
) -> torch.Tensor:
    """Return the exact softmax distribution ``sample_next_token`` draws from.

    Applies temperature scaling, top-k and top-p filtering identically to
    :func:`sample_next_token` and returns the full-vocab probability vector
    (masked-out tokens carry zero mass). Used by speculative decoding to
    score acceptance ratios against the **same filtered distributions** the
    draft/target samplers actually propose from — scoring against the raw
    full-vocab softmax would make the accepted-token set diverge from the
    eager backend's output.

    Args:
        logits: Batched logits of shape ``[..., vocab_size]`` (typically 1D
            ``[vocab_size]`` or the speculative backend's per-draft-position
            ``[gamma, vocab_size]``). Top-k/top-p filtering is applied
            **per row** along the last dim. Not mutated.
        temperature: Sampling temperature. Must be non-zero — the
            caller handles the ``temperature == 0`` (greedy) case via
            ``argmax``.
        top_k: Top-k filter; only the ``top_k`` largest logits survive.
        top_p: Nucleus filter; the smallest tokens whose cumulative
            probability exceeds ``top_p`` are masked out. ``top_p >= 1.0``
            (and ``None``) disable the filter — they draw from the full
            distribution, matching OpenAI's "1.0 means no truncation" default.
        validate: When False, skip the finite-logits guard. Internal callers
            that already validated a whole batch in one host read may set this;
            public callers should leave it True.
    """
    # A non-positive temperature would silently invert the logits (anti-greedy)
    # or divide by zero. ``temperature == 0`` is the caller's greedy case
    # (handled in :func:`sample_next_token` before this is reached), so any
    # value here must be positive — reject instead of emitting a corrupt
    # distribution.
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    if not math.isfinite(temperature):
        # NaN passes both <= 0 and > 0 (every comparison with NaN is False), so
        # it reached the division and produced a NaN distribution; +inf flattened
        # every logit to 0 and produced a uniform one, i.e. a valid sampler over
        # an arbitrary distribution. Neither is a temperature a caller can mean.
        raise ValueError(f"temperature must be finite, got {temperature!r}")
    # ``top_k <= 0`` makes torch.topk's ``k`` out of range and surfaces as a new
    # cryptic IndexError; reject it with a clear message.
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 when set, got {top_k!r}")
    # ``top_p <= 0`` is the only invalid value: ``top_p=0`` (the greedy
    # analog) would draw non-deterministically because the nucleus filter's
    # ``0.0 < top_p < 1.0`` guard would silently skip it and draw from the
    # full distribution. ``top_p >= 1.0`` is EXPLICITLY valid (OpenAI client
    # default; the serving schemas document it as "no truncation") and is a
    # no-op for the filter, so only the degenerate non-positive range is
    # rejected.
    if top_p is not None and math.isnan(top_p):
        # NaN is neither <= 0 nor inside (0, 1), so it passed the check below AND
        # the `0.0 < top_p < 1.0` filter condition -- the nucleus filter was
        # silently skipped and the draw came from the untruncated distribution.
        # Measured: top_p=nan leaves all 100 of 100 tokens reachable, identical to
        # top_p=1.0, so the caller believes nucleus sampling is on when it is not.
        raise ValueError(f"top_p must be a number, got {top_p!r}")
    if top_p is not None and top_p <= 0:
        raise ValueError(f"top_p must be > 0 when set (1.0 or None disables nucleus filtering), got {top_p!r}")

    # Compute the distribution in float32. The logits arrive in the MODEL's
    # dtype, which for a half-precision serving setup is float16/bfloat16; there
    # the division below overflows long before the mathematics does. Measured on
    # the demo model: fp16 logits ~1.5 with temperature 1e-5 give ``inf`` (fp16
    # max finite is 65504) and the softmax then returns NaN, surfacing as
    # ``RuntimeError: probability tensor contains either `inf`, `nan` or element
    # < 0`` from torch.multinomial — an error naming neither temperature nor
    # dtype. Sampling is a tiny fraction of forward cost, so widening is free in
    # practice and makes small-but-valid temperatures behave the same at every
    # precision.
    if validate:
        _require_finite_logits(logits)
    next_logits = logits.float() / temperature

    if top_k is not None:
        vocab_size = next_logits.size(-1)
        values, _ = torch.topk(next_logits, min(top_k, vocab_size), dim=-1)
        # `next_logits` is a fresh ``logits / temperature`` tensor (never a
        # view of the caller's input), so masking it in place is safe — the
        # clone here was redundant and cost a full-vocab allocation per call.
        # ``values[..., -1:]`` is the per-row top-k threshold: ``[:, -1]``
        # would pick only the LAST row's threshold and blow the broadcast.
        next_logits[next_logits < values[..., -1:]] = -torch.inf

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        # The right-shift ("keep the first token above threshold") and the
        # first-position keep must run along the LAST dim, or a batched input
        # masks the wrong axis (row 0 of every gamma row instead of the first
        # vocab position).
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        # Scatter the sort-space mask back to ORIGINAL positions so the
        # ``-inf`` lands on the right vocab ids of each row. The naive
        # ``next_logits[sorted_indices[sorted_indices_to_remove]]`` only
        # works on 1D logits — for ``[gamma, vocab]`` the flattened index
        # list indexes the gamma axis and goes out of bounds.
        remove_mask = torch.zeros_like(next_logits, dtype=torch.bool)
        remove_mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
        # `next_logits` is still a fresh tensor owned by this function (the
        # division result or the top-k branch's in-place mask), so masking it
        # in place is safe; the clone here was redundant.
        next_logits[remove_mask] = -float("inf")

    return torch.softmax(next_logits, dim=-1)


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    validate: bool = True,
) -> int:
    """Sample one token id from 1D logits.

    ``validate=False`` skips the finite-logits guard for callers (the batched
    engine) that validated the whole batch in one host read.
    """
    if temperature == 0:
        if validate:
            _require_finite_logits(logits)
        return int(torch.argmax(logits, dim=-1).item())
    if not math.isfinite(temperature):
        # NaN compares False against BOTH == 0 and < 0, so it slipped past the
        # two checks below and failed later inside torch.multinomial with
        # "probability tensor contains either `inf`, `nan` or element < 0" -- a
        # message naming neither temperature nor sampling. +inf is worse: the
        # division flattens every logit to 0, so the distribution becomes uniform
        # and generation returns a random token with no error at all.
        raise ValueError(f"temperature must be finite, got {temperature!r}")
    if temperature < 0:
        # A negative temperature silently inverts the logits, making the
        # sampler anti-greedy (draw the lowest-logit token) with no error.
        # Reject it so silent generation corruption is impossible.
        raise ValueError(f"temperature must be >= 0, got {temperature!r}")

    probs = sampling_probs(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        validate=validate,
    )
    return int(torch.multinomial(probs, num_samples=1).item())
