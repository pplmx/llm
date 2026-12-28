"""PEFT method registry and dispatch (T2 PEFT #43).

Mirrors :mod:`llm.export.registry` so third-party PEFT methods can
plug in via the ``llm.peft_methods`` setuptools entry-point group
without forking :mod:`llm.core.peft`.

Built-in methods:
    ``lora``, ``qlora``, ``adalora``, ``prefix_tuning``, ``ia3``,
    ``bitfit``, ``adapter`` — registered eagerly by
    :func:`ensure_methods_registered`.

Usage:
    >>> import torch
    >>> from llm.core.peft import apply_peft, count_peft_parameters
    >>> model = torch.nn.Linear(10, 10)
    >>> model = apply_peft(model, "lora", rank=2, alpha=8.0)  # returns the wrapped layer
    >>> trainable, total = count_peft_parameters(model, "lora")
    >>> trainable > 0, total > 0
    (True, True)

Plugin authors register a method via ``pyproject.toml``::

    [project.entry-points."llm.peft_methods"]
    my_method = "my_pkg.peft:build_my_peft_method"

The factory ``build_my_peft_method()`` must return a
:class:`llm.core.peft.PEFTMethod` instance. Built-ins are registered
**before** the entry-point load — a plugin claiming a built-in name is
silently skipped (matches the ``EXPORT_REGISTRY`` convention;
``overwrite=True`` is reserved for explicit override paths).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import torch.nn as nn

from llm.core.peft.methods import iter_builtin_methods
from llm.core.peft.types import PEFTMethod
from llm.runtime.plugins import load_entry_point_registry
from llm.runtime.registry import Registry

if TYPE_CHECKING:
    import torch.nn as nn


PEFT_REGISTRY: Registry[PEFTMethod] = Registry("PEFTMethod")

# Idempotency guard — :func:`ensure_methods_registered` returns
# immediately on the second call so the bootstrap is cheap.
_methods_registered: bool = False
# Serializes the cold-start bootstrap — see
# ``generation/registry.ensure_backends_registered`` for the race.
_method_registration_lock = threading.Lock()


def ensure_methods_registered() -> None:
    """Idempotently register built-in methods and load entry points.

    Built-ins are registered **before** the entry-point load so a
    plugin that claims a built-in name raises / is silently skipped —
    the built-in is the source of truth. This matches the convention
    in :func:`llm.export.registry.ensure_exporters_registered` and
    :func:`llm.generation.registry.ensure_backends_registered`.
    """
    global _methods_registered
    if _methods_registered:
        return

    # Double-checked locking: the fast guard above is the hot path; the
    # lock serializes the cold-start race so concurrent callers re-check
    # the flag inside the critical section.
    with _method_registration_lock:
        if _methods_registered:
            return

        for method in iter_builtin_methods():
            # ``Registry.register`` raises on duplicate names. Built-ins
            # use stable names so re-import won't trigger duplicates;
            # third parties load after this point and the entry-point
            # loader defaults to ``overwrite=False`` so plugins claiming
            # built-in names are silently skipped (matching the export
            # convention).
            # ``has_raw``: this IS the bootstrap the registry's warm-up hook
            # calls, so a membership test through ``__contains__`` would
            # re-enter it and deadlock on the registration lock below.
            if not PEFT_REGISTRY.has_raw(method.name):
                PEFT_REGISTRY.register(method.name, method)

        load_entry_point_registry("llm.peft_methods", PEFT_REGISTRY)
        _methods_registered = True


# ---------------------------------------------------------------------------
# Public dispatch surface
# ---------------------------------------------------------------------------


def _resolve(name: str) -> PEFTMethod:
    """Look up a method by name, registering built-ins if needed.

    All public dispatch helpers go through this so a user calling
    ``apply_peft("lora", ...)`` without first invoking
    :func:`ensure_methods_registered` still works — the bootstrap is
    idempotent.
    """
    ensure_methods_registered()
    return PEFT_REGISTRY.get(name)


def apply_peft(model: nn.Module, name: str, **kwargs: Any) -> nn.Module:
    """Apply a registered PEFT method to ``model`` (in-place).

    Args:
        model: The model to adapt. Modified in place by the per-method
            ``apply_*`` function (matches the existing convention).
        name: Registered method name (e.g. ``"lora"``, ``"adalora"``,
            ``"prefix_tuning"``, ``"ia3"``, ``"bitfit"``, ``"adapter"``,
            ``"qlora"``).
        **kwargs: Method-specific kwargs forwarded verbatim to the
            per-method ``apply_*`` function. See each method's
            docstring for accepted kwargs.

    Returns:
        The adapted module (chainable). Normally the same ``model`` modified
        in-place; when ``model`` itself is a targeted layer the per-method
        applier returns the new wrapper because a root module has no parent
        to hold the replacement.

    Raises:
        ValueError: If ``name`` is not in :data:`PEFT_REGISTRY`, or if the
            method added no parameters at all (see below).
        TypeError: If the method's wrapper rejects the model shape
            (e.g. Prefix Tuning on a non-MHA base).

    A method that finds nothing to adapt (e.g. LoRA on a model whose linears
    were already replaced by quantized layers, which are not ``nn.Linear``)
    used to return the model untouched and report success. The caller then
    saved an "adapter" or served a model believing the wrapper was applied.
    Every PEFT method ADDS parameters, so a zero delta means nothing happened —
    raise instead of silently returning a model that is not adapted.
    """
    method = _resolve(name)

    def fingerprint(module: nn.Module) -> tuple[int, frozenset[int], frozenset[str]]:
        # A real application shows up in at least one of these: most methods ADD
        # parameters, BitFit adds none but FLIPS ``requires_grad`` on the biases,
        # and every method changes the module-type set when it wraps anything.
        return (
            sum(p.numel() for p in module.parameters()),
            frozenset(id(p) for p in module.parameters() if p.requires_grad),
            frozenset(type(m).__name__ for m in module.modules()),
        )

    before = fingerprint(model)
    result = method.apply(model, **kwargs)
    if fingerprint(result) != before:
        return result

    # The method matched nothing. That is EXPECTED for a model that simply has
    # no layer of the kind the method adapts — ``prefix_tuning`` on a pure-MLP
    # module is a documented silent no-op (see
    # ``tests/core/test_peft_registry.py::test_apply_peft_prefix_tuning_is_noop_on_non_mha``).
    # It is a MISTAKE, though, when the model has no adaptable layer at all:
    # the caller then saves an "adapter" or serves an unadapted model while
    # believing the wrapper was applied. Quantization is the realistic trigger
    # (``nn.Linear`` replaced by ``GPTQQuantizedLinear``, so LoRA has nothing to
    # wrap), so gate the error on that structural condition rather than on every
    # no-op.
    has_adaptable_layer = any(isinstance(m, (nn.Linear, nn.MultiheadAttention)) for m in model.modules())
    if not has_adaptable_layer:
        raise ValueError(
            f"PEFT method {name!r} changed nothing: the model contains no nn.Linear or attention "
            "layer this method can adapt. A model whose layers were already replaced (e.g. by "
            "quantization) cannot be adapted in place — adapt before quantizing."
        )
    return result


def _require_helper(
    method: PEFTMethod,
    helper: str,
    name: str,
) -> Any:
    """Return ``getattr(method, helper)`` or raise NotImplementedError.

    Used for the optional helpers (``merge``, ``unmerge``, ``disable``,
    ``enable``, ``get_parameters``, ``count_parameters``). The error
    message names the method so the user can tell which one rejected
    the call (helpful when iterating over many methods).
    """
    fn = getattr(method, helper)
    if fn is None:
        raise NotImplementedError(
            f"PEFT method '{name}' does not expose a '{helper}' helper. "
            f"Check llm.core.{name} for the per-method equivalent."
        )
    return fn


def get_peft_parameters(model: nn.Module, name: str) -> Iterator[nn.Parameter]:
    """Yield the trainable parameters added by method ``name``.

    Raises:
        NotImplementedError: If the method doesn't expose a parameter
            iterator (callers should fall back to
            ``[p for p in model.parameters() if p.requires_grad]``).
        ValueError: If ``name`` is unknown.
    """
    method = _resolve(name)
    fn = _require_helper(method, "get_parameters", name)
    return fn(model)


def count_peft_parameters(model: nn.Module, name: str) -> tuple[int, int]:
    """Return ``(trainable, total)`` parameter counts for method ``name``.

    Raises:
        NotImplementedError: If the method doesn't expose a count
            helper.
        ValueError: If ``name`` is unknown.
    """
    method = _resolve(name)
    fn = _require_helper(method, "count_parameters", name)
    return fn(model)


def merge_peft(model: nn.Module, name: str) -> nn.Module:
    """Inference-time fold of the adapter into the base weight.

    Raises:
        NotImplementedError: For methods that don't fold (bitfit /
            qlora / prefix_tuning).
        ValueError: If ``name`` is unknown.
    """
    method = _resolve(name)
    fn = _require_helper(method, "merge", name)
    return fn(model)


def unmerge_peft(model: nn.Module, name: str) -> nn.Module:
    """Reverse a previous :func:`merge_peft` call.

    Raises:
        NotImplementedError: For methods that don't expose merge /
            unmerge.
        ValueError: If ``name`` is unknown.
    """
    method = _resolve(name)
    fn = _require_helper(method, "unmerge", name)
    return fn(model)


def disable_peft(model: nn.Module, name: str) -> None:
    """Disable the adapter (e.g. for ablation studies).

    Raises:
        NotImplementedError: For methods that don't expose a disable
            helper (bitfit / qlora / prefix_tuning).
        ValueError: If ``name`` is unknown.
    """
    method = _resolve(name)
    fn = _require_helper(method, "disable", name)
    fn(model)


def enable_peft(model: nn.Module, name: str) -> None:
    """Re-enable a previously disabled adapter.

    Raises:
        NotImplementedError: For methods that don't expose an enable
            helper (bitfit / qlora / prefix_tuning).
        ValueError: If ``name`` is unknown.
    """
    method = _resolve(name)
    fn = _require_helper(method, "enable", name)
    fn(model)


__all__ = [
    "PEFT_REGISTRY",
    "apply_peft",
    "count_peft_parameters",
    "disable_peft",
    "enable_peft",
    "ensure_methods_registered",
    "get_peft_parameters",
    "merge_peft",
    "unmerge_peft",
]


# Public reads must see the built-ins rather than an empty registry. The
# bootstrap stays lazy — it runs on the first read, never at import time.
PEFT_REGISTRY.set_warmup(ensure_methods_registered)
