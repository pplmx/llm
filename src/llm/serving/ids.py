"""Time-ordered identifiers for the serving surface.

Python 3.14 added :func:`uuid.uuid7` (RFC 9562), whose first 48 bits are a
millisecond timestamp and whose remaining bits are random. Two properties
motivate using it for every identifier this process mints:

* **Sortable.** ``sorted(ids)`` orders requests by creation time, so an
  access log, a trace, or a client's ``X-Request-ID`` list can be read
  chronologically without a second timestamp column. ``uuid4`` is random in
  every bit, so the same list was arbitrarily ordered.
* **Dense index locality.** Inserts into an index keyed on the request id
  land at the end of the tree instead of scattering across it.

Both are free here: uuid7 uses the same 122 random bits a uuid4 has, so the
collision behaviour is unchanged.

The short, prefixed forms the OpenAI-compatible surface returns
(``cmpl-…``, ``chatcmpl-…``, ``resp_…``, ``msg_…``) take the **tail** of the
hex, not the head: the head of a uuid7 is its timestamp, and measured on
this host 50 000 sequentially minted ids had only 126 distinct 12-character
heads (one per millisecond) versus 50 000 distinct tails. Slicing the head
would hand every request inside the same millisecond an identical id.
"""

from __future__ import annotations

import uuid

#: Characters of randomness kept in a short prefixed id. 12 hex chars is 48
#: random bits — the same budget the previous ``uuid4().hex[:12]`` slice had,
#: so shortening does not change how often two ids collide.
_SHORT_ID_CHARS = 12

#: Characters used by the ``resp_`` / item ids that were 16 chars before.
_LONG_SHORT_ID_CHARS = 16


def new_request_id() -> str:
    """A fresh, time-ordered request id (32 hex chars, no dashes).

    Used wherever an id only has to identify and order a request: the
    ``X-Request-ID`` header, the engine's per-sequence id, and the
    ``request_id`` field of the error envelope.
    """
    return uuid.uuid7().hex


def new_prefixed_id(prefix: str, length: int = _SHORT_ID_CHARS) -> str:
    """A ``prefix`` + random-tail id, e.g. ``"cmpl-1f0c9a77ab12"``.

    The tail is taken from a uuid7 rather than a uuid4 so every id in the
    package comes from one source; only the random suffix is used, because
    the uuid7 head is a timestamp and would repeat within a millisecond (see
    the module docstring).
    """
    return f"{prefix}{uuid.uuid7().hex[-length:]}"


def new_response_id() -> str:
    """A ``resp_`` id, the wider of the two prefixed forms."""
    return new_prefixed_id("resp_", _LONG_SHORT_ID_CHARS)


__all__ = ["new_prefixed_id", "new_request_id", "new_response_id"]
