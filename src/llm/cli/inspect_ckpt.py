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
) -> None:
    """Read checkpoint metadata without loading the weights."""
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
