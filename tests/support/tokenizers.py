"""Lightweight tokenizer stand-ins for tests that do not need real vocabularies."""


class StubTokenizer:
    """Fixed token-id tokenizer for generation and serving tests."""

    pad_token_id: int = 0
    eos_token_id: int = 99

    def __init__(self, token_ids: list[int] | None = None, decode_char: str = "x"):
        self._token_ids = token_ids or [1, 2, 3]
        self._decode_char = decode_char

    def encode(self, text: str) -> list[int]:
        return list(self._token_ids)

    def decode(self, ids: list[int]) -> str:
        return self._decode_char


class LineTokenizer:
    """Ord-based tokenizer for streaming dataset tests."""

    def __init__(self, modulus: int = 50, pad_token_id: int = 0):
        self.modulus = modulus
        self._pad_token_id = pad_token_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_token_id

    def encode(self, text: str) -> list[int]:
        return [ord(char) % self.modulus for char in text]


class CharTokenizer:
    """Printable-ASCII tokenizer whose ``encode``/``decode`` are exact inverses.

    ``StubTokenizer.decode`` returns one fixed character for every id list, so
    it cannot show that a decoded string *grows* — which is exactly what a
    constrained-decoding hook (``logits_processor(logits, text_so_far)``), a
    stop sequence, or any incremental-emission test needs to observe. Here one
    character is one id, so ``decode(generated_ids)`` is the text those ids
    spell.

    The mapping is ``id = ord(char) - 32`` over printable ASCII (space .. ``~``),
    giving ids 0..94; ``eos_token_id`` sits just past that range. Id 0 is the
    space character, which the engine masks like a pad token, so a test that
    pins a token should pick an id whose character matters (``3`` → ``#``).
    """

    eos_token_id: int = 99

    def __init__(self, pad_token_id: int | None = None):
        self._pad_token_id = pad_token_id

    @property
    def pad_token_id(self) -> int | None:
        return self._pad_token_id

    def encode(self, text: str) -> list[int]:
        return [ord(char) - 32 for char in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i + 32) for i in ids)


class CharBoundTokenizer(LineTokenizer):
    """Ord-based tokenizer with bounded encode length (e.g. PPO prompt tasks)."""

    def __init__(self, max_len: int = 16, modulus: int = 50, eos_token_id: int | None = None, pad_token_id: int = 0):
        super().__init__(modulus=modulus, pad_token_id=pad_token_id)
        self.max_len = max_len
        # ``eos_token_id`` is the tokenizer API convention (the old ``eos_id``
        # attr matched nothing — rollouts never stopped). Default
        # None so existing tests are unchanged (no early-stop).
        self.eos_token_id = eos_token_id

    def encode(self, text: str) -> list[int]:
        return [ord(c) % self.modulus for c in text[: self.max_len]]

    def decode(self, ids: list[int]) -> str:
        return "x"
