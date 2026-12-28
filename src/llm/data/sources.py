"""Pluggable text sources for streaming data pipelines."""

from __future__ import annotations

import abc
import functools
import hashlib
import logging
import re
from collections.abc import Callable, Iterator
from importlib import import_module
from pathlib import Path
from typing import Any, override

from llm.data.compressed import open_text
from llm.runtime.plugins import load_entry_point_registry
from llm.runtime.registry import Registry

TextSourceBuilder = Callable[[Any], "TextSource"]

SOURCE_REGISTRY: Registry[TextSourceBuilder] = Registry("TextSource")

_sources_registered = False


logger = logging.getLogger(__name__)


class TextSource(abc.ABC):
    """Abstract source of text records for streaming datasets."""

    @abc.abstractmethod
    def iter_texts(self, skip: int = 0) -> Iterator[str]:
        """Yield non-empty text records, optionally skipping the first ``skip`` records."""
        pass

    def source_fingerprint(self) -> dict[str, Any]:
        """Return metadata for validating checkpoint resume against the same source."""
        return {"type": self.__class__.__name__}


class LocalLineTextSource(TextSource):
    """Stream UTF-8 text line-by-line from a local file."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

    @override
    def source_fingerprint(self) -> dict[str, Any]:
        return {
            "type": "local",
            "dataset_path": str(self.file_path.resolve()),
        }

    @override
    def iter_texts(self, skip: int = 0) -> Iterator[str]:
        skipped = 0
        emitted = 0
        with open_text(self.file_path) as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                if skipped < skip:
                    skipped += 1
                    continue
                emitted += 1
                yield stripped
        if emitted == 0 and skip == 0:
            # A source that yields nothing makes the whole streaming pipeline a
            # no-op: the dataset iterates zero rows and the engine only notices
            # when its step budget fails to fill ("streaming corpus is empty") —
            # minutes later, after the run has already started. Warn here, where
            # the file is in hand, mirroring ``TextDataset``'s empty-corpus
            # warning.
            #
            # Checked per ``iter_texts`` call rather than in ``__init__``: the
            # source re-reads the file each time, so a corpus that is empty now
            # may be appended to before the next pass, and rejecting it at
            # construction would break that legitimate workflow.
            logger.warning(
                "Text source %s yielded 0 non-blank lines: the dataset will produce no "
                "rows and training/evaluation over it does nothing. Check the "
                "data.dataset_path value and whether the corpus downloaded correctly.",
                self.file_path,
            )


class HFStreamTextSource(TextSource):
    """Stream text from a HuggingFace dataset in streaming mode."""

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        text_column: str = "text",
        dataset_config: str | None = None,
    ):
        self.dataset_name = dataset_name
        self.split = split
        self.text_column = text_column
        self.dataset_config = dataset_config

    @override
    def source_fingerprint(self) -> dict[str, Any]:
        return {
            "type": "hf",
            "dataset_name": self.dataset_name,
            "dataset_config": self.dataset_config,
            "dataset_split": self.split,
            "text_column": self.text_column,
        }

    @override
    def iter_texts(self, skip: int = 0) -> Iterator[str]:
        try:
            datasets = import_module("datasets")
        except ImportError as exc:
            raise ImportError(
                "HF streaming requires the 'datasets' package. Install with: uv sync --extra streaming"
            ) from exc

        dataset = datasets.load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split,
            streaming=True,
        )
        # ``skip`` counts **survivors** (rows that carry non-empty text), the
        # same contract as :class:`LocalLineTextSource` and the
        # ``StreamingTextDataset`` resume cursor (``state.line_index``).
        # Delegating to ``dataset.skip(n)`` would fast-forward RAW rows *before*
        # the empty/missing-row filter, so any blank row made a mid-stream
        # resume start too late in raw space and re-emit the already-consumed
        # tail — silent training-data duplication on resume (deep-dive agent
        # finding). Walking from the raw head mirrors the local-source pattern
        # and stays lazy (HF streaming does not materialize anything).
        skipped = 0
        for row in dataset:
            text = row.get(self.text_column)
            if not (isinstance(text, str) and text.strip()):
                continue
            if skipped < skip:
                skipped += 1
                continue
            yield text.strip()


_WHITESPACE_RE = re.compile(r"\s+")


def _default_dedup_normalize(text: str) -> str:
    """Strip and collapse internal whitespace runs.

    Intentionally case-sensitive: case-only differences carry semantic
    meaning ("Apple" vs "apple"), and conflating them would silently
    drop legitimate records.
    """
    return _WHITESPACE_RE.sub(" ", text.strip())


def _stable_callable_descriptor(func: Any) -> str:
    """Return a deterministic, process-independent descriptor for a callable.

    Used to fingerprint the ``normalize`` strategy so a given pipeline is
    reproducibly keyed for DVC data-versioning and streaming checkpoint
    resume validation.

    The previous ``repr()`` fallback embedded the callable's heap address
    (e.g. for a :class:`functools.partial` or a ``__call__`` instance),
    which made :meth:`DedupTextSource.source_fingerprint` differ across
    processes for byte-identical pipelines — silently breaking the DVC
    version key and triggering spurious ``fingerprint mismatch`` failures
    on resume.
    """
    if isinstance(func, functools.partial):
        args = ", ".join(_stable_callable_descriptor(a) if callable(a) else repr(a) for a in func.args)
        kwargs = ", ".join(
            f"{k}=" + (_stable_callable_descriptor(v) if callable(v) else repr(v))
            for k, v in sorted((func.keywords or {}).items())
        )
        inner = ", ".join(x for x in (args, kwargs) if x)
        return f"partial({_stable_callable_descriptor(func.func)})" + (f"[{inner}]" if inner else "")
    qualname = getattr(func, "__qualname__", None)
    if qualname is not None:
        return qualname
    name = getattr(func, "__name__", None)
    if name is not None:
        return name
    # Callable instance implementing ``__call__`` with no stable name: use
    # its type instead of ``repr()``, which would leak a heap address.
    return type(func).__qualname__


class DedupTextSource(TextSource):
    """TextSource wrapper that drops duplicate records by content hash.

    Useful for pretraining data preparation where web-crawl-derived
    corpora contain substantial exact duplicates. The wrapper:

    - hashes the normalized text and drops records whose hash has
      already been yielded this run;
    - optionally loads a pre-populated "seen hashes" file on
      construction so dedup state is shared across runs / shards;
    - optionally appends new hashes to that file so dedup state grows
      monotonically;
    - exposes a stable :meth:`source_fingerprint` that includes the
      inner source's fingerprint plus the dedup strategy, so
      :func:`validate_source_fingerprint` catches configuration drift
      on checkpoint resume.

    Args:
        inner: The wrapped source. Records yielded by
            ``inner.iter_texts`` flow through the dedup filter.
        normalize: Optional callable that normalizes text before
            hashing. Default: :func:`_default_dedup_normalize` (strip +
            collapse internal whitespace runs). **Case-sensitive by
            default.**
        seen_hashes_path: Optional path to a file containing previously
            seen hashes (one per line, hex-encoded). If the file exists
            when the wrapper is constructed, its contents are loaded
            into the seen-set so dedup state survives across runs.
        write_seen_hashes: If True, append new hashes to
            ``seen_hashes_path`` as they are discovered. Requires
            ``seen_hashes_path``. Defaults to False.
        hash_algo: Name of any algorithm accepted by :func:`hashlib.new`
            (e.g. ``"sha256"``, ``"sha1"``, ``"md5"``). Default: SHA-256.

    Example::

        >>> src = LocalLineTextSource("data.txt")  # doctest: +SKIP
        >>> dedup = DedupTextSource(src, seen_hashes_path="seen.txt")  # doctest: +SKIP
        >>> unique_texts = list(dedup.iter_texts())  # doctest: +SKIP
    """

    def __init__(
        self,
        inner: TextSource,
        *,
        normalize: Callable[[str], str] | None = None,
        seen_hashes_path: str | Path | None = None,
        write_seen_hashes: bool = False,
        hash_algo: str = "sha256",
    ):
        self.inner = inner
        self.normalize = normalize if normalize is not None else _default_dedup_normalize
        self.seen_hashes_path = Path(seen_hashes_path) if seen_hashes_path is not None else None
        self.write_seen_hashes = write_seen_hashes
        self.hash_algo = hash_algo
        if write_seen_hashes and self.seen_hashes_path is None:
            raise ValueError("write_seen_hashes=True requires seen_hashes_path to be set")
        # ``hashlib.new`` raises ValueError synchronously for unknown
        # algos; fail fast at construction time so users see the error
        # before iterating.
        hashlib.new(self.hash_algo)
        # Hashes loaded from ``seen_hashes_path`` at construction — the
        # cross-run dedup baseline. Deliberately a fixed snapshot for the
        # life of the source: it makes the dedup scope *per iteration
        # pass*, never lifetime-wide. Streaming pretraining cycles the
        # corpus until its step budget is met; a lifetime-scoped seen-set
        # would classify the whole corpus as duplicates on the second
        # pass and raise "streaming corpus is empty".
        self._persisted: set[str] = set()
        # Hashes appended to ``seen_hashes_path`` during this session.
        # Tracks what we have already written so a corpus cycle does not
        # append the same hash twice to the file.
        self._written: set[str] = set()
        self._load_seen_hashes()

    def _load_seen_hashes(self) -> None:
        if self.seen_hashes_path is None or not self.seen_hashes_path.exists():
            return
        with self.seen_hashes_path.open(encoding="utf-8") as handle:
            self._persisted.update(line.strip() for line in handle if line.strip())

    def reset_cross_run_seen(self) -> None:
        """Forget the persisted cross-run seen-set so the next pass re-yields
        the corpus (scoped to per-pass in-memory dedup again).

        The engine calls this when a streaming corpus is exhausted and reset
        before ``steps_per_epoch``: without it, a corpus whose entire content
        was consumed and hashed in an earlier run would classify every record
        as already-seen on the *first* pass of the next run and raise
        ``"streaming corpus is empty; nothing to train on"``.

        ``_written`` is kept (hashes already persisted this session stay
        persisted); only the *baseline* used to seed per-pass ``seen`` is
        cleared, so in-memory per-pass dedup still removes in-corpus
        duplicates while a recycled corpus can be consumed again.
        """
        self._persisted = set()

    def _should_persist_writes(self) -> bool:
        """True when this process may append hashes to the shared file.

                Only rank 0 may write it: every DDP rank walks the *whole* raw corpus
                (dedup happens before the dataset's per-rank sharding), so without
                this guard each surviving digest is appended once per rank and the
                file grows up to world_size times the corpus size (
        ).  Rank 0 alone persists every record (it sees
                them all too), and the other ranks keep deduping against the durable
                file, so cross-run dedup is unchanged.
        """
        if not self.write_seen_hashes:
            return False
        try:
            import torch.distributed as dist
        except ImportError:  # pragma: no cover - torch is always present here
            return True
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
        return True

    @override
    def iter_texts(self, skip: int = 0) -> Iterator[str]:
        # The ``skip`` contract is the one StreamingTextDataset relies on
        # for checkpoint resume: "skip the first ``skip`` records *of this
        # source*". BOTH modes count **survivors of this source** — the records
        # the caller already observed — and both walk the raw stream from the
        # head to do it:
        #
        # * Persisted-append mode (``seen_hashes_path`` + ``write_seen_hashes``):
        #   the durable seen-set covers every record consumed by earlier runs, so
        #   a resume re-examines them without re-yielding. ``skip`` is NOT
        #   delegated to the inner source as a raw-record fast-forward: the
        #   skipped records would never enter ``seen``, and a duplicate of one of
        #   them later in the file would then look new (`_iter_persisted`
        #   documents the measurement). This previously DID fast-forward, which is
        #   why the paragraph below describes the historical behavior.
        #
        # * In-memory mode (no file / read-only baseline): there is no durable
        #   seen-set, so the skipped survivors are re-hashed from the start so
        #   the rebuilt seen-set matches the
        #   pre-resume session exactly; otherwise a resumed pass re-processes
        #   the tail of the consumed window as fresh data and the streaming
        #   cursor (which counts survivors) diverges from the raw-record skip
        # .
        #
        # Dedup is scoped to this single pass: the seen-set is seeded
        # from the construction-time ``_persisted`` snapshot (cross-run
        # dedup), not from hashes accumulated by earlier passes. Records
        # already persisted stay dropped, while a corpus cycle re-yields
        # everything else — without re-appending their hashes to the
        # file. Internal duplicates *within* one pass are still dropped.
        if self.seen_hashes_path is not None and self.write_seen_hashes:
            return self._iter_persisted(skip)
        return self._iter_inmemory(skip)

    def _iter_persisted(self, skip: int) -> Iterator[str]:
        """Persisted-append mode: survivor-counted skip + durable seen-set.

        Performance note: the seen-hashes file is opened **once per
        iteration pass** rather than once per surviving record. On a
        web-scale pretraining corpus (tens of millions of records) the
        old per-record ``open()/write()/close()`` cost billions of
        syscalls and became a real I/O bottleneck. Each write is still
        immediately flushed so a checkpoint resume observed the same
        persisted hashes as before (durability semantics unchanged),
        and the handle is closed when the pass ends.
        """
        seen = set(self._persisted)
        # Walk the raw stream from the START and count SURVIVORS, exactly like
        # ``_iter_inmemory``. Delegating ``skip`` to the inner source as a raw
        # fast-forward is wrong: the skipped records never enter ``seen``, so a
        # duplicate of one of them later in the file looks new. Measured on
        # ``a b a c b d a e`` -- after ``skip=2`` the second ``a`` (raw index 2)
        # survived as a fresh record and the output was ``b a c d e``, where the
        # correct resume is ``c d e`` with ``b`` re-emitted ahead of it only
        # because it too had been forgotten.
        #
        # The cost is re-hashing the consumed prefix, which the docstring above
        # used to call out as the reason for the fast-forward. Correctness wins:
        # a resumed shard that re-yields already-seen text is silent data
        # corruption, while the re-read is bounded by one pass over the prefix.
        skipped = 0
        counted_baseline: set[str] = set()
        handle = None
        try:
            for text in self.inner.iter_texts():
                normalized = self.normalize(text)
                digest = hashlib.new(self.hash_algo, normalized.encode("utf-8")).hexdigest()
                if digest in seen:
                    # A persisted baseline record is a survivor the previous run
                    # may already have consumed before the checkpoint. Count
                    # each baseline survivor toward ``skip`` once, so a partial
                    # resume does not skip the persisted prefix twice and drop
                    # fresh rows (a,b persisted -> skip=2 yielded e,f).
                    if digest in self._persisted and digest not in counted_baseline and skipped < skip:
                        counted_baseline.add(digest)
                        skipped += 1
                    continue
                if skipped < skip:
                    # A survivor the caller already consumed before the
                    # checkpoint: record it so duplicates stay dropped, but do
                    # not yield it.
                    seen.add(digest)
                    skipped += 1
                    continue
                seen.add(digest)
                if self._should_persist_writes() and self.seen_hashes_path is not None and digest not in self._written:
                    if handle is None:
                        handle = self.seen_hashes_path.open("a", encoding="utf-8")
                    handle.write(digest + "\n")
                    handle.flush()
                    self._written.add(digest)
                yield text
        finally:
            if handle is not None:
                handle.close()

    def _iter_inmemory(self, skip: int) -> Iterator[str]:
        """In-memory mode: survivor-count skip with a rebuilt seen-set.

        ``skip`` counts the survivors this source yielded to the caller
        before a checkpoint; the whole raw stream is walked from the start
        so the seen-set reproduces the pre-resume session and the first
        ``skip`` survivors are not re-yielded. This is the only way to
        keep a checkpoint resume exact when there is no durable seen-set;
        for very deep resumes the cost is re-hashing the already-consumed
        prefix (steer such runs to ``seen_hashes_path`` +
        ``write_seen_hashes=True`` for the fast-forward path).
        """
        seen = set(self._persisted)
        skipped = 0
        for text in self.inner.iter_texts():
            normalized = self.normalize(text)
            digest = hashlib.new(self.hash_algo, normalized.encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            if skipped < skip:
                skipped += 1
                continue
            yield text

    @override
    def source_fingerprint(self) -> dict[str, Any]:
        fp: dict[str, Any] = {
            "type": "dedup",
            "inner": self.inner.source_fingerprint(),
            "hash_algo": self.hash_algo,
            "normalize": _stable_callable_descriptor(self.normalize),
        }
        if self.seen_hashes_path is not None:
            fp["seen_hashes_path"] = str(self.seen_hashes_path.resolve())
        return fp


def _build_local_source(data_config: Any) -> TextSource:
    if not data_config.dataset_path:
        raise ValueError("data.dataset_path is required when data_source='local'")
    return LocalLineTextSource(data_config.dataset_path)


def _build_hf_source(data_config: Any) -> TextSource:
    dataset_name = getattr(data_config, "dataset_name", None)
    if not dataset_name:
        raise ValueError("data.dataset_name is required when data_source='hf'")
    return HFStreamTextSource(
        dataset_name=dataset_name,
        split=getattr(data_config, "dataset_split", "train"),
        text_column=getattr(data_config, "text_column", "text"),
        dataset_config=getattr(data_config, "dataset_config", None),
    )


def _resolve_dedup_kwargs(data_config: Any) -> dict[str, Any]:
    """Pull the dedup-related fields off a DataConfig with safe defaults.

    Returns an empty dict when none of the fields are set so the
    underlying :class:`DedupTextSource` falls back to in-memory exact
    dedup with no on-disk persistence.
    """
    kwargs: dict[str, Any] = {}
    seen_hashes_path = getattr(data_config, "seen_hashes_path", None)
    if seen_hashes_path is not None:
        kwargs["seen_hashes_path"] = seen_hashes_path
    write_seen_hashes = getattr(data_config, "write_seen_hashes", False)
    if write_seen_hashes:
        kwargs["write_seen_hashes"] = True
    hash_algo = getattr(data_config, "hash_algo", None)
    if hash_algo:
        kwargs["hash_algo"] = hash_algo
    return kwargs


def _build_dedup_local_source(data_config: Any) -> TextSource:
    if not getattr(data_config, "dataset_path", None):
        raise ValueError("data.dataset_path is required when data_source='dedup_local'")
    return DedupTextSource(
        LocalLineTextSource(data_config.dataset_path),
        **_resolve_dedup_kwargs(data_config),
    )


def _build_dedup_hf_source(data_config: Any) -> TextSource:
    dataset_name = getattr(data_config, "dataset_name", None)
    if not dataset_name:
        raise ValueError("data.dataset_name is required when data_source='dedup_hf'")
    return DedupTextSource(
        HFStreamTextSource(
            dataset_name=dataset_name,
            split=getattr(data_config, "dataset_split", "train"),
            text_column=getattr(data_config, "text_column", "text"),
            dataset_config=getattr(data_config, "dataset_config", None),
        ),
        **_resolve_dedup_kwargs(data_config),
    )


def ensure_sources_registered() -> None:
    global _sources_registered
    if _sources_registered:
        return

    # Built-in dedup variants are registered explicitly rather than
    # via setuptools entry points so a fresh checkout can use them
    # without an editable install of an external plugin. Third-party
    # dedup strategies (MinHash / SimHash / ...) are still welcome via
    # the ``llm.data_sources`` entry-point group.
    SOURCE_REGISTRY.register("dedup_local", _build_dedup_local_source)
    SOURCE_REGISTRY.register("dedup_hf", _build_dedup_hf_source)

    load_entry_point_registry("llm.data_sources", SOURCE_REGISTRY)
    _sources_registered = True


def build_text_source(data_config: Any) -> TextSource:
    """Resolve TextSource from DataConfig via SOURCE_REGISTRY."""
    ensure_sources_registered()
    source_type = getattr(data_config, "data_source", "local")
    return SOURCE_REGISTRY.get(source_type)(data_config)


def source_fingerprint_from_config(data_config: Any) -> dict[str, Any]:
    """Build a stable fingerprint for the configured text source without loading data."""
    return build_text_source(data_config).source_fingerprint()


def validate_source_fingerprint(expected: dict[str, Any] | None, actual: dict[str, Any]) -> None:
    """Raise if checkpoint source metadata does not match the active DataModule config."""
    if not expected:
        return
    if expected != actual:
        raise ValueError(
            "Streaming checkpoint source fingerprint mismatch. "
            f"expected={expected}, actual={actual}. "
            "Use the same dataset configuration when resuming."
        )
