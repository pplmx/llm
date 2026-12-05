"""Tests for setuptools entry point plugin discovery."""

from unittest.mock import MagicMock, patch

import pytest

from llm.runtime.plugins import load_entry_point_hooks, load_entry_point_registry
from llm.runtime.registry import Registry

# The placeholder values below are CALLABLES, not strings. The loader's
# docstring says it loads callables, every real registry is typed to a
# factory/builder, and `load_entry_point_registry` now rejects a non-callable
# entry point the same way `load_entry_point_hooks` always has. Strings used to
# work here only because the registry is generically typed `Registry[str]`.


def test_load_entry_point_registry_skips_existing_names():
    registry: Registry[str] = Registry("test")
    registry.register("builtin", lambda: "factory-a")

    ep = MagicMock()
    ep.name = "builtin"
    ep.load.return_value = lambda: "factory-b"

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        loaded = load_entry_point_registry("llm.test_group", registry)

    assert loaded == []
    assert registry.get("builtin")() == "factory-a"


def test_load_entry_point_registry_warns_on_skipped_collision(caplog):
    """Regression: a plugin claiming a built-in's name is
    silently dropped by the default ``overwrite=False`` path. The
    ``export/registry.py`` docstring claims this "raises loudly", but the
    loader used to skip with no log line — a packaging conflict that went
    completely unnoticed. The skip must at least emit a warning."""
    registry: Registry[str] = Registry("test")
    registry.register("onnx", lambda: "builtin-onnx")

    ep = MagicMock()
    ep.name = "onnx"
    ep.load.return_value = lambda: "plugin-onnx"

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        loaded = load_entry_point_registry("llm.export_backends", registry)

    assert loaded == []
    assert registry.get("onnx")() == "builtin-onnx"
    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("onnx" in r.getMessage() for r in warning_records), "collision must be logged"
    assert any("already registered" in r.getMessage() for r in warning_records)


def test_load_entry_point_registry_overwrite_replaces_existing_names():
    """Regression: ``overwrite=True`` must REPLACE a
    pre-registered name instead of crashing.

    The old loader skipped the existence guard when ``overwrite=True`` but
    still called ``Registry.register``, which raises
    ``ValueError: 'X' is already registered`` — so the documented override
    mechanism could never overwrite anything."""
    registry: Registry[str] = Registry("test")
    registry.register("builtin", lambda: "factory-a")

    ep = MagicMock()
    ep.name = "builtin"
    ep.load.return_value = lambda: "factory-b"

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        loaded = load_entry_point_registry("llm.test_group", registry, overwrite=True)

    assert loaded == ["builtin"]
    assert registry.get("builtin")() == "factory-b"


def test_load_entry_point_registry_registers_new_plugins():
    registry: Registry[str] = Registry("test")

    ep = MagicMock()
    ep.name = "custom"
    ep.load.return_value = lambda: "custom-factory"

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        loaded = load_entry_point_registry("llm.test_group", registry)

    assert loaded == ["custom"]
    assert registry.get("custom")() == "custom-factory"


def test_load_entry_point_hooks_invokes_callables():
    hook = MagicMock()

    ep = MagicMock()
    ep.name = "register_tasks"
    ep.load.return_value = hook

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        invoked = load_entry_point_hooks("llm.tasks")

    hook.assert_called_once_with()
    assert invoked == ["register_tasks"]


def test_load_entry_point_registry_isolates_broken_plugin():
    """one plugin failing to import must not abort the loop — the
    healthy plugins still register, and the registry is usable."""
    registry: Registry[str] = Registry("test")
    registry.register("builtin", lambda: "factory-builtin")

    broken = MagicMock()
    broken.name = "zzz_broken"
    broken.load.side_effect = ImportError("broken module")

    healthy = MagicMock()
    healthy.name = "healthy"
    healthy.load.return_value = lambda: "factory-healthy"

    eps = [broken, healthy]
    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=eps):
        loaded = load_entry_point_registry("llm.test_group", registry)

    # The healthy plugin registered; the builtin is untouched; the broken one
    # was skipped (not fatal).
    assert loaded == ["healthy"]
    assert registry.get("healthy")() == "factory-healthy"
    assert registry.get("builtin")() == "factory-builtin"
    assert "zzz_broken" not in registry


def test_load_entry_point_hooks_isolates_broken_hook():
    """a hook raising must not prevent later hooks from running."""
    good = MagicMock()
    good.name = "good"
    good.load.return_value = good  # any callable

    bad = MagicMock()
    bad.name = "bad"
    bad.load.return_value = type("_R", (), {"__call__": lambda self: (_ for _ in ()).throw(RuntimeError("boom"))})()

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[bad, good]):
        invoked = load_entry_point_hooks("llm.tasks")

    assert invoked == ["good"]


# --- Lazy registries must answer public reads, without deadlocking ---


def test_lazy_registry_names_trigger_the_bootstrap():
    """``names()`` on a lazy registry must list the built-ins, not [].

    The docs tell users to run ``PEFT_REGISTRY.names()`` to discover methods,
    but the registry is populated lazily by an ``ensure_*`` function. Following
    the docs in a fresh process used to return an EMPTY list, so the documented
    workflow reported that no methods existed.
    """
    from llm.core.peft import registry as peft_registry

    # Force the cold state a fresh process starts in.
    peft_registry._methods_registered = False
    peft_registry.PEFT_REGISTRY.reset_for_testing()

    names = peft_registry.PEFT_REGISTRY.names()
    assert names, "names() returned an empty list for a lazily-populated registry"
    assert "lora" in names


def test_lazy_registry_unknown_get_lists_the_builtins():
    """An unknown lookup must name the real alternatives, not an empty string."""
    from llm.core.peft import registry as peft_registry

    peft_registry._methods_registered = False
    peft_registry.PEFT_REGISTRY.reset_for_testing()

    with pytest.raises(ValueError, match="not found") as excinfo:
        peft_registry.PEFT_REGISTRY.get("definitely_not_a_method")
    message = str(excinfo.value)
    assert "lora" in message, f"the error should list the available methods, got: {message}"


def test_bootstrap_does_not_deadlock_with_the_warmup_hook():
    """Calling ``ensure_*`` directly must not re-enter through a read.

    The ``ensure_*`` functions hold a non-reentrant lock and then check
    membership on the registry they are filling. Once reads trigger the
    bootstrap, that inner check re-enters the lock and deadlocks — observed as
    ``import llm.serving`` (and every test in ``test_peft_registry.py``)
    hanging forever.
    """
    from llm.core.peft import registry as peft_registry
    from llm.generation.registry import BACKEND_REGISTRY, ensure_backends_registered

    peft_registry._methods_registered = False
    peft_registry.PEFT_REGISTRY.reset_for_testing()

    # Must return promptly; the surrounding test would hang otherwise.
    peft_registry.ensure_methods_registered()
    ensure_backends_registered()
    assert "lora" in peft_registry.PEFT_REGISTRY.names()
    assert "eager" in BACKEND_REGISTRY.names()


def test_infrastructure_reads_bypass_the_bootstrap():
    """``has_raw`` must never trigger the warm-up (it runs during the bootstrap)."""
    from llm.runtime.registry import Registry

    calls: list[str] = []
    registry: Registry[int] = Registry("RawProbe")

    def warmup() -> None:
        calls.append("warmup")
        registry.register("from_warmup", 1)

    registry.set_warmup(warmup)

    assert registry.has_raw("from_warmup") is False, "has_raw triggered the bootstrap"
    assert calls == []
    # A normal read does populate it.
    assert registry.names() == ["from_warmup"]
    assert calls == ["warmup"]


def test_a_plugin_cannot_take_a_builtin_exporter_name(caplog):
    """Built-ins win: the docstring's "reference implementation" guarantee, for real.

    ``ensure_exporters_registered`` claims the built-ins are registered before
    the entry-point load precisely so a plugin claiming ``onnx`` cannot replace
    the reference exporter. That is load-order logic with no direct test on the
    real registry — the generic ``load_entry_point_registry`` cases above use a
    throwaway one.
    """
    from unittest.mock import MagicMock, patch

    from llm.export.registry import EXPORT_REGISTRY, ensure_exporters_registered

    ensure_exporters_registered()
    builtin = EXPORT_REGISTRY.get("onnx")

    hijack = MagicMock()
    hijack.name = "onnx"
    hijack.load.return_value = "hijacked-exporter"

    with (
        patch("llm.runtime.plugins._iter_group_entry_points", return_value=[hijack]),
        caplog.at_level("WARNING"),
    ):
        loaded = load_entry_point_registry("llm.export_backends", EXPORT_REGISTRY)

    assert loaded == [], "the plugin should not have been registered"
    assert EXPORT_REGISTRY.get("onnx") is builtin, "the built-in exporter was replaced by a plugin"
    assert any("onnx" in record.getMessage() for record in caplog.records), "the collision must be logged"


def test_registering_a_third_party_backend_makes_it_config_valid():
    """A plugin's backend name must pass ``ServingConfig`` validation — and only it.

    ``generation_backend`` is validated against ``BACKEND_REGISTRY`` at config
    load. If that check read a stale/empty registry, a freshly registered plugin
    would be rejected as unknown; if it passed everything through, a typo would
    reach the server and 500 on the first request. Both directions are asserted
    so the test cannot pass on a no-op validator.
    """
    from llm.generation.registry import BACKEND_REGISTRY, ensure_backends_registered

    ensure_backends_registered()

    # Baseline: an unregistered name is rejected (the guard is live).
    from llm.serving.config import ServingConfig

    with pytest.raises(ValueError, match="generation_backend"):
        ServingConfig(generation_backend="_test_plugin_backend")

    BACKEND_REGISTRY.replace("_test_plugin_backend", lambda **_kwargs: None)
    try:
        assert ServingConfig(generation_backend="_test_plugin_backend").generation_backend == "_test_plugin_backend"
    finally:
        BACKEND_REGISTRY._entries.pop("_test_plugin_backend", None)

    # Once removed it is rejected again, proving the lookup is not cached per name.
    with pytest.raises(ValueError, match="generation_backend"):
        ServingConfig(generation_backend="_test_plugin_backend")


def test_load_entry_point_registry_rejects_a_non_callable_plugin(caplog):
    """A non-callable entry point must be refused, exactly as hooks refuse it.

    `load_entry_point_hooks` has always checked `callable`; the registry path did
    not, so an entry point resolving to a module or a string was REGISTERED and
    reported as healthy, then blew up at first use far from the plugin that
    caused it. Measured: `load()` returning a string produced
    `loaded == ['bad']` with the string stored in the registry.
    """
    registry: Registry[object] = Registry("test")

    ep = MagicMock()
    ep.name = "bad"
    ep.load.return_value = "not-callable"

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        loaded = load_entry_point_registry("llm.test_group", registry)

    assert loaded == [], "a non-callable plugin must not be reported as loaded"
    assert not registry.has_raw("bad"), "a non-callable plugin must not enter the registry"
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("not callable" in r.getMessage() for r in errors), "the skip must be logged"


def test_both_loader_paths_agree_on_rejecting_a_non_callable():
    """The two loaders must not disagree about what a valid plugin looks like."""
    registry: Registry[object] = Registry("test")

    ep = MagicMock()
    ep.name = "bad"
    ep.load.return_value = 42

    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        registry_loaded = load_entry_point_registry("llm.test_group", registry)
    with patch("llm.runtime.plugins._iter_group_entry_points", return_value=[ep]):
        hooks_invoked = load_entry_point_hooks("llm.test_group")

    assert registry_loaded == []
    assert hooks_invoked == []


# --- a concurrent reader must not see a half-populated registry ------------
#
# The bootstrap's re-entrancy marker was a plain instance attribute, so a
# second thread calling names()/get() during a cold start saw "someone is
# warming", returned immediately, and read whatever had been registered so far
# — an empty list, or {"layer_norm"} before "rms_norm" landed, which the model
# config validator then reports as "Unknown norm_impl 'rms_norm'".


def test_a_concurrent_reader_waits_for_the_bootstrap():
    """A reader arriving mid-bootstrap must block, not read partial state."""
    import threading
    import time

    from llm.runtime.registry import Registry

    started = threading.Event()
    release = threading.Event()
    registry = Registry("Concurrent")

    def bootstrap() -> None:
        started.set()
        release.wait(5)
        registry.register("first", 1)
        registry.register("second", 2)

    registry.set_warmup(bootstrap)

    observed: dict[str, list[str]] = {}

    def reader(tag: str) -> None:
        # No ``started.wait`` here: the OWNER is the thread that triggers the
        # bootstrap, so waiting for the event inside it would deadlock before
        # anything ran.
        observed[tag] = sorted(registry.names())

    owner = threading.Thread(target=reader, args=("owner",))
    concurrent = threading.Thread(target=reader, args=("concurrent",))
    owner.start()
    # Let the owner enter the bootstrap (the event is set from inside it), then
    # start the competitor while the bootstrap is still holding the registry.
    assert started.wait(5), "the owner never entered the bootstrap"
    concurrent.start()
    time.sleep(0.2)

    assert "concurrent" not in observed, "a second thread read the registry while the bootstrap was running"

    release.set()
    owner.join(5)
    concurrent.join(5)

    assert observed["owner"] == ["first", "second"]
    assert observed["concurrent"] == ["first", "second"], (
        f"the concurrent reader saw {observed['concurrent']!r} instead of the finished registry"
    )


def test_the_bootstrap_runs_once_across_threads():
    """Two readers must not each run a non-idempotent bootstrap."""
    import threading

    from llm.runtime.registry import Registry

    registry = Registry("OnceOnly")
    calls = []

    def bootstrap() -> None:
        calls.append(1)
        registry.register("only", 1)

    registry.set_warmup(bootstrap)

    threads = [threading.Thread(target=registry.names) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert calls == [1], f"the bootstrap ran {len(calls)} times"


def test_a_failed_bootstrap_is_retried_rather_than_remembered():
    """A raising bootstrap must not leave the registry permanently empty."""
    from llm.runtime.registry import Registry

    registry = Registry("Retry")
    attempts = []

    def flaky() -> None:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("transient")
        registry.register("later", 1)

    registry.set_warmup(flaky)

    with pytest.raises(RuntimeError, match="transient"):
        registry.names()

    # The next read must try again.
    assert registry.names() == ["later"]
    assert len(attempts) == 2


def test_reset_for_testing_restores_the_cold_state():
    """Clearing the entries alone is not enough once a bootstrap is remembered."""
    from llm.runtime.registry import Registry

    registry = Registry("Reset")
    registry.set_warmup(lambda: registry.register("builtin", 1))
    assert registry.names() == ["builtin"]

    registry.reset_for_testing()

    assert registry.names() == ["builtin"], "the registry stayed empty after a reset"
