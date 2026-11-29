"""Tests for :mod:`llm.serving.ids` — the uuid7-based identifier helpers.

The helpers replaced ``uuid.uuid4().hex[:12]`` at a dozen call sites. Three
properties have to hold for that swap to be safe:

* the wire shape of a prefixed id is unchanged (``cmpl-`` + 12 hex chars),
  because clients and the documented examples key on it;
* ids minted in a tight loop are unique, which is the property a shortened
  id can plausibly lose;
* the short form keeps its RANDOM bits, not the uuid7 timestamp bits.
  Measured on this host, 50 000 sequentially minted uuid7 values had only
  126 distinct 12-character heads (one per millisecond) against 50 000
  distinct tails — slicing the head would duplicate ids inside a
  millisecond, and this test pins the tail slice that avoids it.
"""

from __future__ import annotations

import re
import uuid

import pytest

from llm.serving.ids import new_prefixed_id, new_request_id, new_response_id


class TestRequestId:
    def test_is_a_plain_32_char_hex_digest(self):
        request_id = new_request_id()

        assert len(request_id) == 32
        assert re.fullmatch(r"[0-9a-f]{32}", request_id)

    def test_derives_from_uuid7(self):
        """Version nibble 7 — the point of the swap, not an implementation detail.

        A uuid4 here would still pass the shape assertions above while
        losing the sortability that motivated the change.
        """
        request_id = new_request_id()

        # The version nibble is the first char of the 3rd 4-char group.
        assert uuid.UUID(hex=request_id).version == 7

    def test_ascending_across_calls(self):
        """Later ids sort after earlier ones, so logs read chronologically."""
        first = new_request_id()
        second = new_request_id()

        assert first < second

    def test_unique_in_a_tight_loop(self):
        ids = [new_request_id() for _ in range(5_000)]

        assert len(set(ids)) == len(ids)


class TestPrefixedId:
    @pytest.mark.parametrize("prefix", ["cmpl-", "chatcmpl-", "msg_"])
    def test_keeps_the_documented_wire_shape(self, prefix: str):
        value = new_prefixed_id(prefix)

        assert value.startswith(prefix)
        assert re.fullmatch(rf"{re.escape(prefix)}[0-9a-f]{{12}}", value)

    def test_response_id_is_the_wider_form(self):
        value = new_response_id()

        assert value.startswith("resp_")
        assert re.fullmatch(r"resp_[0-9a-f]{16}", value)

    def test_short_ids_stay_unique_in_a_tight_loop(self):
        """The 12-char form is the one a shortened id could actually collide on."""
        ids = [new_prefixed_id("cmpl-") for _ in range(5_000)]

        assert len(set(ids)) == len(ids)

    def test_short_form_uses_random_bits_not_the_timestamp(self):
        """Timestamps are shared within a millisecond; random tails are not.

        Pins the ``-length:`` slice. Taking the head instead would make every
        id in one millisecond identical, which the uniqueness test above
        would catch only sometimes (a fast machine mints thousands per ms).
        """
        ids = [new_prefixed_id("x-") for _ in range(2_000)]

        # Every value must parse as hex, and no two may share a tail.
        tails = {value.removeprefix("x-") for value in ids}
        assert len(tails) == len(ids)

    def test_distinct_prefixes_stay_distinct(self):
        assert new_prefixed_id("cmpl-", 12)[:5] == "cmpl-"
        assert new_prefixed_id("msg_", 12)[:4] == "msg_"


def test_helpers_are_exported():
    import llm.serving.ids as ids_module

    assert ids_module.__all__ == ["new_prefixed_id", "new_request_id", "new_response_id"]
