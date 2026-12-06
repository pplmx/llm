from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class BaseTokenizer(Protocol):
    """
    Abstract base class for all tokenizers.
    """

    # Read-only by design: a tokenizer's id space is derived from its
    # vocabulary, so these are exposed as properties rather than writable
    # attributes. Declaring them as plain attributes here made the protocol
    # unsatisfiable for every implementation in this package (they all use
    # @property), which surfaced as `invalid-argument-type` wherever a concrete
    # tokenizer was passed to `tokenizer: BaseTokenizer`. Nothing in the repo
    # assigns to these, so the writable form was never needed.
    @property
    def vocab_size(self) -> int: ...
    @property
    def pad_token_id(self) -> int | None: ...
    @property
    def bos_token_id(self) -> int | None: ...
    @property
    def eos_token_id(self) -> int | None: ...

    def encode(self, text: str) -> list[int]:
        """Encodes a string into a list of token IDs."""
        ...

    def decode(self, tokens: list[int]) -> str:
        """Decodes a list of token IDs back into a string."""
        ...


class DecodeOnly(Protocol):
    """The minimum :class:`IncrementalDecoder` needs: a ``decode`` method.

    Deliberately narrower than :class:`BaseTokenizer`. The generation backends
    accept their own ``TokenizerLike`` protocol (id -> text plus optional pad/eos
    ids) and a narrow duck-typed contract is what lets one decoder serve all of
    them, including the stateful test doubles the stop-sequence tests rely on.
    """

    def decode(self, tokens: list[int], /) -> str: ...


class HFTokenizer:
    """
    Wrapper for HuggingFace Transformers Tokenizers.
    """

    def __init__(self, model_name_or_path: str, *, revision: str | None = None):
        from transformers import AutoTokenizer

        self._tokenizer: PreTrainedTokenizerBase = cast(
            "PreTrainedTokenizerBase",
            AutoTokenizer.from_pretrained(model_name_or_path, revision=revision),
        )

        # Ensure pad token exists
        if self._tokenizer.pad_token is None and isinstance(self._tokenizer.eos_token, str):
            self._tokenizer.pad_token = self._tokenizer.eos_token

    @property
    def vocab_size(self) -> int:
        """Size of the id space the tokenizer can actually emit.

        ``len(self._tokenizer)`` rather than ``.vocab_size``: the latter counts
        only the BASE vocabulary and excludes tokens added after loading
        (special tokens registered by ``add_tokens``, which is what real
        checkpoints routinely carry). Measured on a tiny WordLevel tokenizer:
        after ``add_tokens(["<NEW>"])`` the wrapper reported ``vocab_size == 3``
        while ``len(tokenizer) == 4`` and ``encode("<NEW>")`` returned id 3 — so
        a model sized from ``vocab_size`` would be built with an embedding that
        cannot index its own tokenizer's output.
        """
        return len(self._tokenizer)

    @property
    def pad_token_id(self) -> int | None:
        return self._tokenizer.pad_token_id

    @property
    def bos_token_id(self) -> int | None:
        return self._tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int | None:
        return self._tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        # Return simple list of ints
        return self._tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        decoded = self._tokenizer.decode(tokens)
        assert isinstance(decoded, str)  # noqa: S101
        return decoded

    def save_pretrained(self, save_directory: str):
        self._tokenizer.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, path: str) -> HFTokenizer:
        return cls(path)


class IncrementalDecoder:
    """Decode a token stream into text without ever emitting half a character.

    ``decode([token_id])`` per token is not equivalent to ``decode(ids)`` for a
    byte-level BPE tokenizer: a multi-byte character is routinely split across
    several tokens, and each fragment decodes ALONE to U+FFFD. Measured on a
    byte-level vocabulary: ``中`` encodes to three tokens whose individual decodes
    are ``'�', '�', '�'``, while ``decode`` of all three is ``'中'``. Every
    streaming path here accumulated text that way, so a Chinese (or emoji, or
    accented) reply streamed as replacement characters while a non-streamed
    reply spelled it correctly.

    The rule is to decode the whole prefix each step and emit only the part that
    grew. A trailing run of U+FFFD means the prefix ends mid-character, so it is
    held back until more tokens complete it. The prefix decode is O(n) and runs
    once per token, so a stream is O(n^2) in decode cost — measured at 3.8 ms for
    a 162-token stream against 0.4 ms for the per-token form, which is the price
    of correct text and is paid only by callers that decode incrementally.

    ``finalize`` must be called when generation ends: a stream that stops
    mid-character (truncated by the token budget) is reported then, rather than
    silently dropped.
    """

    def __init__(self, tokenizer: DecodeOnly, *, resync_fragments: bool = True):
        self._tokenizer = tokenizer
        self._ids: list[int] = []
        self._emitted = ""
        # True while text is being held back, which forces the next push onto the
        # prefix-decode path. Without it the fast path would append a later token
        # straight onto ``_emitted`` and strand whatever was held.
        self._held = False
        # Prefix re-decoding calls ``decode`` more than once per token, which only
        # a tokenizer whose ``decode`` is a pure function of the ids can survive.
        # Test doubles that emit their next character per CALL (a stateful
        # ``decode``) turn it off and keep the historical one-decode-per-token
        # contract; a real byte-level tokenizer keeps it on and the caller gets
        # whole characters.
        self._resync_fragments = resync_fragments

    def push(self, token_id: int) -> str:
        """Append one token id and return the text that is now complete."""
        self._ids.append(token_id)
        if not self._held:
            piece = self._tokenizer.decode([token_id])
            if "\ufffd" not in piece or not self._resync_fragments:
                # The common case: this token decodes on its own, so one small
                # decode is enough and the per-token contract every caller and
                # test double here assumes still holds.
                self._emitted += piece
                return piece
        # A replacement character means this token is (part of) a character whose
        # bytes are split across tokens, and a fragment alone can never be turned
        # back into text. It may also be a GENUINE U+FFFD the text itself
        # contains, which the prefix decode reproduces — so the prefix decode is
        # the decider, and only a trailing run of U+FFFD (an incomplete character
        # at the end) is held back.
        prefix = self._tokenizer.decode(self._ids)
        stable = prefix.rstrip("\ufffd")
        if len(stable) > len(self._emitted) and stable.startswith(self._emitted):
            new_text = stable[len(self._emitted) :]
            self._emitted = stable
            self._held = stable != prefix
            return new_text
        # Still mid-character (nothing new is complete), or the completed text
        # contradicts what was already sent and cannot be retracted.
        self._held = True
        return ""

    def finalize(self) -> str:
        """Return any text still held back, and close this decoder."""
        if not self._held:
            # Nothing was held back, so everything is already emitted. Re-decoding
            # here would be a pointless extra ``decode`` call -- and for a
            # tokenizer whose ``decode`` is not a pure function of its ids (test
            # doubles that emit their next character per call) it would consume a
            # value that no token produced.
            return ""
        decoded = self._tokenizer.decode(self._ids)
        if len(decoded) <= len(self._emitted):
            return ""
        new_text = decoded[len(self._emitted) :] if decoded.startswith(self._emitted) else ""
        self._emitted = decoded
        self._held = False
        return new_text

    @property
    def text(self) -> str:
        """Everything emitted so far."""
        return self._emitted

    @property
    def full_text(self) -> str:
        """The exact decode of every id pushed, including a trailing fragment.

        The constrained-decoding grammar is a function of the whole document, so
        it must see this rather than ``text``: a half-received character is not
        something a JSON automaton can check, and feeding it U+FFFD in its place
        would make the grammar fail on text the model never produced.
        """
        return self._tokenizer.decode(self._ids) if self._ids else ""
