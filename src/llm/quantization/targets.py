"""Shared ``target_modules`` matching for the quantization / compression family.

Every transform in this package selects layers by name, and each one used to
implement that selection itself. Three different rules had accumulated:

* ``prune`` / ``lowrank`` matched a **substring**: ``"proj"`` selected both
  ``qkv_proj`` and ``out_proj``;
* ``fake_quant`` matched a **suffix**: ``"proj"`` selected the same two here but
  ``"layer0.proj"`` would not match ``layer0.qkv_proj``;
* ``fp8`` / ``gptq`` / ``awq`` / ``smooth`` required an **exact full name**:
  the same ``"proj"`` matched nothing and raised
  ``target_modules ['proj'] matched no nn.Linear``.

So one flag, documented identically on every command, meant three things —
measured: ``llm prune --target-modules proj`` compressed two layers while
``llm quantize fp8 --target-modules proj`` refused with "matched no nn.Linear".
Substring matching is the rule kept here, because it is the one that reads the
way the flag is described and the one partial-name users already relied on.

The exact-name form still works: a full dotted name such as
``transformer_blocks.3.self_attn.qkv_proj`` is also a substring of itself. The
only behaviour that changes is that an exact name no longer *silently* refuses a
near-miss, and a bare suffix now reaches the same layers everywhere.
"""

from __future__ import annotations

from collections.abc import Iterable

from torch import nn

__all__ = ["matches_target", "select_target_modules"]


def matches_target(name: str, target_modules: Iterable[str] | None) -> bool:
    """Whether ``name`` is selected by ``target_modules``.

    ``None`` or an empty collection selects everything — the documented meaning
    of "no filter". Otherwise a module is selected when any entry is a substring
    of its dotted name, so both ``"qkv_proj"`` and a full dotted path work.
    """
    if not target_modules:
        return True
    return any(entry in name for entry in target_modules)


def select_target_modules[T: nn.Module](
    named_modules: Iterable[tuple[str, T]],
    target_modules: Iterable[str] | None,
    *,
    what: str,
) -> list[tuple[str, T]]:
    """Filter ``named_modules`` to the selected ones, refusing an empty result.

    A filter that matches nothing is a configuration error, not an empty
    success: the caller asked to transform something and would otherwise report
    a completed run that changed no layer. ``what`` names the kind of layer for
    the message (``"nn.Linear"``, ``"MultiHeadAttention"``).

    Refusal also names the near-miss when there is one, so ``"qkv"`` against a
    model whose layers are all ``qkv_proj`` reports the layers that exist rather
    than only saying nothing matched.
    """
    available = list(named_modules)
    selected = [(name, module) for name, module in available if matches_target(name, target_modules)]
    if selected:
        return selected

    wanted = list(target_modules or [])
    sample = ", ".join(name for name, _ in available[:5]) or "none"
    raise ValueError(
        f"target_modules {wanted} matched no {what}. "
        f"Available layer names (first 5): {sample}. "
        "Matching is by substring, so 'qkv_proj' or a full dotted name both work."
    )
