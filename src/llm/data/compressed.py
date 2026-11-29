"""Transparent decompression for corpus files.

Pretraining corpora are distributed compressed far more often than not —
``allenai/c4`` and the Pile ship ``.jsonl.gz`` / ``.jsonl.zst`` shards, and a
locally-prepared corpus is usually gzipped to save disk. Before this module
every reader opened its file with ``Path.open()`` and a corpus in any
compressed form failed with a ``UnicodeDecodeError`` from deep inside the
tokenizer, which names neither the file nor the real cause.

Python 3.14 promoted the compression modules into a single
:mod:`compression` namespace (:mod:`compression.zstd`, plus re-exports of
gzip/bz2/lzma) and gave :func:`compression.zstd.open` the same
``open(file, mode, *, encoding=...)`` signature as :func:`gzip.open`. That is
what makes the dispatch below one call per format instead of a bespoke reader
per format: every branch returns a *text-mode* handle that yields ``str``
lines, so callers keep writing ``for line in handle``.

Format detection is by magic number, not by extension. A corpora directory
routinely contains ``shard-00000.jsonl`` files that are actually gzipped
(and vice versa), and a wrong-extension file should read correctly rather
than fail confusingly.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
from pathlib import Path
from typing import IO

try:  # pragma: no cover - the availability check is trivial; behaviour is tested
    from compression import zstd
except ImportError:  # pragma: no cover - Python < 3.14
    zstd = None  # type: ignore[assignment]

#: Leading bytes that identify each supported container.
_GZIP_MAGIC = b"\x1f\x8b"
_BZ2_MAGIC = b"BZh"
_XZ_MAGIC = b"\xfd7zXZ\x00"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

#: Bytes read from the head of a file to detect its container.
_MAGIC_PROBE_BYTES = 6


def detect_compression(path: str | Path) -> str | None:
    """Return ``"gzip"`` / ``"bz2"`` / ``"xz"`` / ``"zstd"``, or ``None``.

    ``None`` means "plain text" — the caller's normal ``Path.open`` path.
    Detection reads at most six bytes, so this stays cheap on a
    multi-gigabyte shard.
    """
    with Path(path).open("rb") as handle:
        head = handle.read(_MAGIC_PROBE_BYTES)
    if head.startswith(_GZIP_MAGIC):
        return "gzip"
    if head.startswith(_BZ2_MAGIC):
        return "bz2"
    if head.startswith(_XZ_MAGIC):
        return "xz"
    if head.startswith(_ZSTD_MAGIC):
        return "zstd"
    return None


def open_text(path: str | Path, *, encoding: str = "utf-8") -> IO[str]:
    """Open ``path`` for reading as text, decompressing if it is compressed.

    The returned handle is always a text stream: gzip/bz2/xz/zstd handles and
    a plain :class:`io.TextIOWrapper` look the same to the caller, so
    ``for line in open_text(p)`` works for every supported container.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ImportError: The file is zstd-compressed on a build without
            :mod:`compression.zstd` (3.14 ships it; a stripped-down build may
            not). The message names the file so the cause is obvious.
    """
    resolved = Path(path)
    match detect_compression(resolved):
        case "gzip":
            return gzip.open(resolved, mode="rt", encoding=encoding)
        case "bz2":
            return bz2.open(resolved, mode="rt", encoding=encoding)
        case "xz":
            return lzma.open(resolved, mode="rt", encoding=encoding)
        case "zstd":
            if zstd is None:
                raise ImportError(
                    f"{resolved} is zstd-compressed but this Python build has no "
                    "'compression.zstd' module (Python 3.14+ ships one). "
                    "Decompress it first, e.g. `zstd -d <file>`, or run on Python 3.14+."
                )
            return zstd.open(resolved, mode="rt", encoding=encoding)
        case _:
            return resolved.open(mode="r", encoding=encoding)


def compression_label(path: str | Path) -> str:
    """A short, human-readable label for the container of ``path``.

    Used in fingerprints and log lines: ``"none"`` for plain text. Kept
    separate from :func:`detect_compression` so a caller can compose it into
    a message without re-reading the file.
    """
    return detect_compression(path) or "none"


__all__ = ["compression_label", "detect_compression", "open_text"]
