"""Property tests for the prefix-cache token hash.

Bug (commit ``5d748c32``): the hash packed token ids as ``bytes(tokens)``, which
only accepts ``0..255``. Real tokenizers have 50k-128k vocabularies, so the
prefix cache crashed on the first request whose ids exceeded a byte. The fix
packs each id as a 4-byte C int, which is deterministic, collision-free for
distinct lists, and covers the full ``int`` range.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from llm.serving.batch_engine import SlotPrefixCache

_TOKEN = st.integers(min_value=0, max_value=2**31 - 1)


@settings(max_examples=80, deadline=None)
@given(tokens=st.lists(_TOKEN, min_size=1, max_size=8))
def test_ids_past_the_byte_range_hash_without_crashing(tokens: list[int]) -> None:
    key = SlotPrefixCache.hash_tokens(tokens)
    assert isinstance(key, str)
    assert len(key) == 64
    assert key == SlotPrefixCache.hash_tokens(list(tokens)), "the hash must be deterministic"


@settings(max_examples=60, deadline=None)
@given(value=st.integers(min_value=0, max_value=2**31 - 1 - 256))
def test_ids_that_differ_past_the_byte_range_do_not_collide(value: int) -> None:
    """``bytes([256])`` and ``bytes([0])`` were the same byte; integers must differ."""
    assert SlotPrefixCache.hash_tokens([value]) == SlotPrefixCache.hash_tokens([value])
    assert SlotPrefixCache.hash_tokens([256 + value]) != SlotPrefixCache.hash_tokens([value])


@settings(max_examples=40, deadline=None)
@given(
    prefix=st.lists(_TOKEN, min_size=1, max_size=6),
    slot=st.integers(min_value=0, max_value=64),
    prefix_len=st.integers(min_value=1, max_value=64),
)
def test_cache_lookup_round_trips_any_prefix_ids(prefix: list[int], slot: int, prefix_len: int) -> None:
    cache = SlotPrefixCache(max_prefixes=4, min_prefix_len=1)
    cache.put(prefix, slot, prefix_len)
    assert cache.get(prefix) == (slot, prefix_len)
    # A different prefix (even one that collided modulo 256) is a miss.
    other = [*prefix[:-1], (prefix[-1] + 256) % (2**31)]
    if other != prefix:
        assert cache.get(other) is None
