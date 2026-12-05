"""``llm inspect-ckpt`` — read a checkpoint's metadata without loading weights.

Answers the questions an operator actually asks about a checkpoint they did not
create, and answers them by reading ``meta.json`` only — a multi-GB checkpoint
is inspected in milliseconds instead of being unpickled in full, which is the
reason the split format exists in the first place (ADR-006).

Reports, per checkpoint: which release wrote it, the on-disk format version, the
epoch and losses, and the architecture-defining model config. A checkpoint from
before version stamping says so instead of inventing a version.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import typer

from llm.checkpoint.format import (
    EXTRA_STATE_SUFFIX,
    LEGACY_SUFFIX,
    META_SUFFIX,
    SAFETENSORS_SUFFIX,
    _model_config_mismatches,
)

#: ``llm_version`` is absent from checkpoints written before the stamp existed.
UNSTAMPED = "(unstamped: written before llm_version was recorded)"


def _resolve_meta_path(target: Path) -> Path:
    """Map whatever the caller passed onto the trio's ``meta.json``.

    Accepts the metadata file itself, the stem (``.../epoch_3``), any of the
    trio's files (``epoch_3.safetensors`` / ``epoch_3.extra_state.pt``), or a
    directory — in which case ``latest`` is preferred and any other snapshot is
    used when there is no ``latest``.
    """
    if target.is_file():
        name = target.name
        if name.endswith(META_SUFFIX):
            return target
        for suffix in (SAFETENSORS_SUFFIX, EXTRA_STATE_SUFFIX):
            if name.endswith(suffix):
                return target.with_name(name[: -len(suffix)] + META_SUFFIX)
        if name.endswith(LEGACY_SUFFIX):
            return target  # handled separately: legacy checkpoints have no meta
        return target

    if target.is_dir():
        candidates = sorted(target.glob(f"*{META_SUFFIX}"))
        latest = target / f"latest{META_SUFFIX}"
        if latest in candidates:
            return latest
        if candidates:
            return candidates[0]
        legacy = sorted(target.glob(f"*{LEGACY_SUFFIX}"))
        if legacy:
            return legacy[0]

    # A stem with no metadata file: point at where it would be so the caller's
    # error names the path they meant.
    return target.with_name(target.name + META_SUFFIX)


def describe_checkpoint(meta_path: Path) -> dict[str, Any]:
    """Read one checkpoint's metadata. Raises ``ValueError`` with a clear reason."""
    if meta_path.name.endswith(LEGACY_SUFFIX):
        raise ValueError(
            f"{meta_path} is a legacy single-file checkpoint, which carries no separate metadata. "
            "Convert it first: llm migrate-ckpt <path>"
        )
    if not meta_path.is_file():
        raise ValueError(f"no checkpoint metadata at {meta_path}")

    raw = meta_path.read_text(encoding="utf-8")
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{meta_path} is not valid JSON ({exc}); the checkpoint may be corrupt") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path} does not hold a JSON object")

    return {
        "checkpoint": meta_path.with_name(meta_path.name[: -len(META_SUFFIX)]).name,
        "path": str(meta_path),
        "llm_version": meta.get("llm_version"),
        "format_version": meta.get("format_version"),
        "epoch": meta.get("epoch"),
        "loss": meta.get("loss"),
        "best_loss": meta.get("best_loss"),
        "model_config": meta.get("model_config"),
    }


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render(info: dict[str, Any], *, verbose: bool = False) -> str:
    """Render one checkpoint's description as text."""
    lines = [
        f"checkpoint      {info['checkpoint']}",
        f"  path          {info['path']}",
        f"  llm version   {info['llm_version'] or UNSTAMPED}",
        f"  format        {_format_value(info['format_version'])}",
        f"  epoch         {_format_value(info['epoch'])}",
        f"  loss          {_format_value(info['loss'])}",
        f"  best loss     {_format_value(info['best_loss'])}",
    ]
    config = info.get("model_config")
    if isinstance(config, dict) and config:
        if verbose:
            lines.append("  model config")
            lines.extend(f"    {key:22} {_format_value(config[key])}" for key in sorted(config))
        else:
            summary = ", ".join(f"{key}={_format_value(config[key])}" for key in sorted(config))
            lines.append(f"  model config  {summary}")
    elif config is not None:
        lines.append(f"  model config  {_format_value(config)}")
    return "\n".join(lines)


def _sort_key(info: dict[str, Any]) -> tuple[int, int, str]:
    """Order checkpoints ``latest``, ``best``, then ``epoch_<N>`` ascending.

    ``epoch_<N>`` snapshots sort by their real epoch number rather than
    lexicographically (``epoch_10`` must follow ``epoch_9``); the two named
    stems lead because that is the order an operator reads them in.
    """
    name = str(info.get("checkpoint", ""))
    named = {"latest": 0, "best": 1}
    if name in named:
        return (0, named[name], name)
    epoch = info.get("epoch")
    return (1, epoch if isinstance(epoch, int) else 1 << 30, name)


def list_checkpoints(directory: Path) -> list[dict[str, Any]]:
    """Describe every checkpoint trio in ``directory``.

    A training directory holds one trio per snapshot (``latest``, ``best`` and
    the retained ``epoch_<N>``), so reporting a directory as a single
    checkpoint hides the thing an operator opened it to see: which versions are
    on disk and how they differ. Entries that cannot be read are reported with
    ``error`` set instead of aborting the listing — one corrupt snapshot must
    not hide the others, which is exactly when the listing matters most.
    """
    described: list[dict[str, Any]] = []
    for meta_path in sorted(directory.glob(f"*{META_SUFFIX}")):
        try:
            described.append(describe_checkpoint(meta_path))
        except ValueError as exc:
            described.append(
                {"checkpoint": meta_path.name[: -len(META_SUFFIX)], "path": str(meta_path), "error": str(exc)}
            )
    described.sort(key=_sort_key)
    return described


def render_list(checkpoints: list[dict[str, Any]]) -> str:
    """Render a directory listing as one aligned row per checkpoint."""
    header = f"{'checkpoint':<16}{'epoch':>7}{'loss':>12}{'best loss':>12}  {'llm version':<10}"
    lines = [header, "-" * len(header)]
    for info in checkpoints:
        if "error" in info:
            lines.append(f"{info['checkpoint']:<16}{'--':>7}{'--':>12}{'--':>12}  unavailable ({info['error']})")
            continue
        lines.append(
            f"{info['checkpoint']:<16}"
            f"{_format_value(info['epoch']):>7}"
            f"{_format_value(info['loss']):>12}"
            f"{_format_value(info['best_loss']):>12}  "
            f"{info['llm_version'] or 'unstamped':<10}"
        )
    return "\n".join(lines)


def _best_loss_resets(checkpoints: list[dict[str, Any]]) -> list[tuple[str, float, str, float]]:
    """Find adjacent snapshots whose ``best_loss`` went UP.

    Within one run ``best_loss`` is monotone non-increasing, so an increase
    means the directory holds snapshots from more than one run — a resumed run
    that started from scratch, or two experiments sharing a ``checkpoint_dir``.
    That matters because the epochs interleave: resuming from the older run's
    ``latest`` silently discards the other run's progress, and the listing alone
    makes the two look like one continuous schedule.

    Returns ``(earlier_name, earlier_best, later_name, later_best)`` per
    transition, ordered by the listing order the caller already applied.
    """
    usable = [
        (str(info["checkpoint"]), float(info["best_loss"]))
        for info in checkpoints
        if "error" not in info and isinstance(info.get("best_loss"), (int, float))
    ]
    return [
        (earlier[0], earlier[1], later[0], later[1])
        for earlier, later in itertools.pairwise(usable)
        if later[1] > earlier[1]
    ]


def render_run_discontinuity(checkpoints: list[dict[str, Any]]) -> str | None:
    """A warning line when the directory mixes runs, else ``None``."""
    resets = _best_loss_resets(checkpoints)
    if not resets:
        return None
    details = "; ".join(
        f"{later_name} has best_loss {later_best:g} above {earlier_name}'s {earlier_best:g}"
        for earlier_name, earlier_best, later_name, later_best in resets
    )
    return (
        "note: best_loss increases across snapshots, so this directory holds more than one run\n"
        f"      ({details}).\n"
        "      best_loss only decreases within a run, so resuming from `latest` may discard the "
        "other run's progress;\n"
        "      use `--diff` to confirm the architecture matches before resuming."
    )


def _json_safe(info: dict[str, Any]) -> dict[str, Any]:
    return dict(info)


def main(
    target: Path = typer.Argument(..., help="A checkpoint stem, any file of its trio, or a directory."),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable output (one object per checkpoint)."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="List every model-config field on its own line."),
    diff_against: Path | None = typer.Option(
        None,
        "--diff",
        help="Also report architecture fields that differ from this checkpoint (a resume compatibility check).",
    ),
    all_checkpoints: bool = typer.Option(
        False,
        "--all",
        "-a",
        help="List every checkpoint in a directory instead of reporting one.",
    ),
) -> None:
    """Read checkpoint metadata without loading the weights."""
    if all_checkpoints:
        if not target.is_dir():
            typer.echo(f"error: --all needs a directory, got {target}", err=True)
            raise typer.Exit(code=1)
        if diff_against is not None:
            typer.echo("error: --all and --diff are mutually exclusive", err=True)
            raise typer.Exit(code=1)
        checkpoints = list_checkpoints(target)
        if not checkpoints:
            typer.echo(f"error: no checkpoint metadata under {target}", err=True)
            raise typer.Exit(code=1)
        if json_output:
            typer.echo(json.dumps(checkpoints, indent=2, sort_keys=True, default=str))
        else:
            typer.echo(render_list(checkpoints))
            warning = render_run_discontinuity(checkpoints)
            if warning is not None:
                typer.echo("")
                typer.echo(warning)
        return

    meta_path = _resolve_meta_path(target)

    try:
        info = describe_checkpoint(meta_path)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    mismatches: dict[str, tuple[Any, Any]] = {}
    if diff_against is not None:
        try:
            other = describe_checkpoint(_resolve_meta_path(diff_against))
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        expected_config = other.get("model_config") or {}
        actual_config = info.get("model_config") or {}
        if not isinstance(expected_config, dict) or not isinstance(actual_config, dict):
            typer.echo("error: --diff needs both checkpoints to carry a model_config object", err=True)
            raise typer.Exit(code=1)
        mismatches = _model_config_mismatches(expected_config, actual_config)

    if json_output:
        payload = _json_safe(info)
        if diff_against is not None:
            payload["diff_against"] = str(_resolve_meta_path(diff_against))
            payload["mismatches"] = {key: {"this": a, "other": b} for key, (a, b) in mismatches.items()}
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        typer.echo(render(info, verbose=verbose))
        if diff_against is not None:
            if mismatches:
                typer.echo("\narchitecture mismatches (a resume between these would be refused):")
                for key, (this_value, other_value) in sorted(mismatches.items()):
                    typer.echo(f"  {key:22} this={_format_value(this_value)}  other={_format_value(other_value)}")
            else:
                typer.echo("\nno architecture mismatches: a resume between these checkpoints is compatible")

    # Exit 2 on a mismatch so a script can gate on it, mirroring
    # ``llm migrate-ckpt --verify``. 0 covers a clean read, with or without diff.
    if mismatches:
        raise typer.Exit(code=2)
