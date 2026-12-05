"""Generic plugin registry for runtime extensibility."""

from __future__ import annotations

import threading
from collections.abc import Callable


class Registry[T]:
    """Name-to-object registry with explicit registration and lookup."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._entries: dict[str, T] = {}
        self._warmup: Callable[[], None] | None = None
        self._warmed: bool = False
        # Re-entrancy marker for the thread RUNNING the bootstrap. The
        # bootstrap legitimately calls back into this registry
        # (``register``/``__contains__``), and without this the inner read would
        # re-enter ``_ensure_warm`` and deadlock.
        self._warming = False
        # Which thread holds ``_warming``. As a bare instance flag, any OTHER
        # thread reading during a cold start saw "someone is warming" and
        # returned immediately — reading the half-populated registry: an empty
        # list, or ``{"layer_norm"}`` before ``"rms_norm"`` landed, which reads
        # as "that built-in does not exist". The lock makes a concurrent reader
        # wait for the bootstrap instead.
        self._warming_thread: int | None = None
        # Held for the duration of a bootstrap so concurrent readers block
        # rather than observe partial state. Re-entrant because the bootstrap
        # legitimately re-enters this registry.
        self._warm_lock = threading.RLock()

    def set_warmup(self, warmup: Callable[[], None]) -> None:
        """Attach an idempotent bootstrap that runs before the first read.

        Lazy registries declare their built-ins in a separate ``ensure_*``
        function so that importing the registry does not pull in every
        implementation. That works for code that remembers to call it, but
        ``names()`` and ``get()`` are public API: a user following the docs
        (``PEFT_REGISTRY.names()``) or probing an unknown name saw an EMPTY
        registry and a misleading ``Available: `` message, concluding nothing
        was available.

        The bootstrap is expected to be idempotent (the ``ensure_*`` functions
        already are, with double-checked locking), so calling it on every read
        is safe and keeps the "import stays light" property: it runs on first
        READ, never at import time.
        """
        self._warmup = warmup

    def _ensure_warm(self) -> None:
        """Run the bootstrap once, without recursing back into itself.

        The ``ensure_*`` functions are NOT re-entrant: they hold a lock and
        call ``register``/``__contains__`` on this same registry. Now that
        ``__contains__`` triggers the bootstrap, an unguarded call deadlocks on
        the non-reentrant lock (observed: ``PEFT_REGISTRY.names()`` hung until
        killed). Clearing ``_warmup`` for the duration turns the inner read into
        a plain lookup, which is exactly the pre-existing semantics.

        The re-entrancy marker is per-thread, so it suppresses recursion on the
        thread doing the bootstrap and nothing else: another thread calling
        ``names()``/``get()``/``__contains__`` waits on ``_warm_lock`` and then
        sees the finished registry, instead of reading whatever had been
        registered so far.
        """
        warmup = self._warmup
        if warmup is None or self._warmed:
            return
        # This thread is already inside the bootstrap: take the plain lookup
        # path rather than re-entering (the ``ensure_*`` functions are not
        # re-entrant).
        if self._warming and self._warming_thread == threading.get_ident():
            return
        with self._warm_lock:
            # Re-check under the lock: another thread may have completed the
            # bootstrap while this one was waiting.
            if self._warmup is None or self._warmed:
                return
            if self._warming and self._warming_thread == threading.get_ident():
                return
            self._warming = True
            self._warming_thread = threading.get_ident()
            try:
                self._warmup()
                # Marked only on success: a bootstrap that raised must be
                # retried by the next read rather than leaving the registry
                # permanently empty with no way to recover.
                self._warmed = True
            finally:
                self._warming = False
                self._warming_thread = None

    def reset_for_testing(self) -> None:
        """Return the registry to the cold state a fresh process starts in.

        Clears the entries, the completed marker and the re-entrancy flag
        together. Tests used to clear ``_entries`` alone, which was sufficient
        while the bootstrap ran on every read; now that a completed bootstrap is
        remembered, clearing only the entries would leave the registry
        permanently empty.
        """
        self._entries.clear()
        self._warmed = False
        self._warming = False
        self._warming_thread = None

    def has_raw(self, name: str) -> bool:
        """Membership test that never triggers the warm-up bootstrap.

        Internal infrastructure (``load_entry_point_registry``) reads a registry
        precisely WHILE its ``ensure_*`` bootstrap is populating it. Routing that
        read through ``__contains__`` re-entered ``ensure_*`` and deadlocked on
        the non-reentrant registration lock — observed as ``import
        llm.serving`` hanging forever, because ``ServingConfig`` validates
        ``generation_backend`` at module import.
        """
        return name in self._entries

    def register(self, name: str, entry: T) -> T:
        if name in self._entries:
            raise ValueError(f"'{name}' is already registered in {self._name} registry.")
        self._entries[name] = entry
        return entry

    def replace(self, name: str, entry: T) -> T:
        """Register ``entry`` under ``name``, overwriting any existing entry.

        Unlike :meth:`register`, this does not raise on a duplicate — it is
        the explicit-override path used by
        :func:`llm.runtime.plugins.load_entry_point_registry(overwrite=True)`
        so third-party plugins can override a built-in implementation. For an unknown name it behaves exactly like ``register``.
        """
        self._entries[name] = entry
        return entry

    def get(self, name: str) -> T:
        self._ensure_warm()
        if name not in self._entries:
            available = ", ".join(sorted(self._entries))
            raise ValueError(f"'{name}' not found in {self._name} registry. Available: {available}")
        return self._entries[name]

    def names(self) -> list[str]:
        self._ensure_warm()
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        self._ensure_warm()
        return name in self._entries


def decorator_register(registry: Registry[type]) -> Callable[[str], Callable[[type], type]]:
    """Class decorator factory compatible with legacy register_model usage."""

    def register(name: str) -> Callable[[type], type]:
        def wrapper(cls: type) -> type:
            registry.register(name, cls)
            return cls

        return wrapper

    return register
