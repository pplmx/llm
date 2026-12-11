"""A/B benchmark for the paged-attention kernel inside the serving engine.

``scripts/benchmark_paged_attention.py`` measures the kernel alone. This script
answers the next question: how much of that kernel win survives a full
continuous-batching decode step (scheduler, per-row K/V writes, two decoder
layers, sampling)? It builds a tiny real ``DecoderModel`` with paged attention,
adds ``B`` requests, warms the engine through prefill + a few decode steps, then
times decode steps once with the current kernel and once with the historical
per-row gather embedded in ``benchmark_paged_attention``.

The engine is stateful and both sides run on the same engine: the comparison is
latency of one decode step, not output equality (kernel-level parity is pinned
in ``tests/core/test_paged_attention_decode_fastpath.py``).

Example::

    uv run --frozen python scripts/benchmark_paged_engine.py --device cuda --batch-size 32
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

import llm.core.attn.mha as mha
from llm.models.decoder import DecoderModel
from llm.serving.batch_engine import ContinuousBatchingEngine
from llm.serving.schemas import GenerationRequest


class _BenchTokenizer:
    """Fixed vocabulary; every prompt encodes to ``prompt_len`` tokens."""

    def __init__(self, prompt_len: int) -> None:
        self.prompt_len = prompt_len

    @property
    def vocab_size(self) -> int:
        return 128

    @property
    def pad_token_id(self) -> int | None:
        return 0

    @property
    def bos_token_id(self) -> int | None:
        return None

    @property
    def eos_token_id(self) -> int | None:
        return 999

    def encode(self, text: str) -> list[int]:
        return [1 + (index % 7) for index in range(self.prompt_len)]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(64 + value) for value in tokens)


def _load_legacy_kernel() -> Any:
    """Import ``_legacy_paged_attention_forward`` from the sibling script."""
    path = Path(__file__).with_name("benchmark_paged_attention.py")
    spec = importlib.util.spec_from_file_location("_benchmark_paged_attention", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load legacy kernel from {path}")
    module = ModuleType("_benchmark_paged_attention")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    spec.loader.exec_module(module)
    return module._legacy_paged_attention_forward


def _build_engine(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> ContinuousBatchingEngine:
    model = DecoderModel(
        vocab_size=128,
        hidden_size=args.hidden_size,
        num_layers=args.layers,
        num_heads=args.heads,
        num_kv_heads=args.kv_heads,
        max_seq_len=args.max_seq_len,
        mlp_impl="mlp",
        attn_impl="mha",
        embedding_dropout_p=0.0,
        attn_dropout_p=0.0,
        mlp_dropout_p=0.0,
        device=device,
        dtype=dtype,
    )
    model.eval()
    blocks_per_row = (args.max_seq_len + args.block_size - 1) // args.block_size
    return ContinuousBatchingEngine(
        model=model,
        tokenizer=_BenchTokenizer(args.prompt_len),
        device=str(device),
        max_batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        dtype=dtype,
        enable_prefix_cache=False,
        use_paged_attention=True,
        max_blocks=blocks_per_row * args.batch_size + 8,
        block_size=args.block_size,
    )


def _add_requests(engine: ContinuousBatchingEngine, batch_size: int) -> None:
    for index in range(batch_size):
        engine.add_request(
            GenerationRequest(
                prompt=f"abcdefgh{index}",
                max_new_tokens=64,
                temperature=0.0,
                request_id=f"bench-{index}",
            )
        )


def _timed_steps(engine: ContinuousBatchingEngine, steps: int, device: torch.device) -> float:
    samples: list[float] = []
    for _ in range(steps):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        engine.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def _measure_prefill(
    args: argparse.Namespace, device: torch.device, dtype: torch.dtype, legacy: Any
) -> tuple[float, float]:
    """Measure the first (prefill) step with the current and historical kernels.

    The engine is stateful, so each side builds a fresh engine with the same
    shape/seed and the same requests; model construction happens outside the
    timed region. This isolates prompt processing, which is a different kernel
    profile from decode.
    """

    def run(forward: Any) -> float:
        engine = _build_engine(args, device, dtype)
        _add_requests(engine, args.batch_size)
        original = mha.paged_attention_forward
        mha.paged_attention_forward = forward
        try:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            engine.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return time.perf_counter() - start
        finally:
            mha.paged_attention_forward = original

    current = [run(mha.paged_attention_forward) for _ in range(args.measured_steps)]
    historical = [run(legacy) for _ in range(args.measured_steps)]
    return statistics.median(current), statistics.median(historical)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=8)
    parser.add_argument(
        "--prefill", action="store_true", help="measure the first (prompt) step instead of decode steps"
    )
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--measured-steps", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    if dtype is not torch.float32 and device.type == "cpu":
        raise SystemExit("half precision is only meaningful on CUDA; pass --dtype float32 on CPU")
    if args.heads % args.kv_heads:
        raise SystemExit("--heads must be a multiple of --kv-heads")

    legacy = _load_legacy_kernel()
    engine = _build_engine(args, device, dtype)
    _add_requests(engine, args.batch_size)
    for _ in range(args.warmup_steps):
        engine.step()
    if args.prefill:
        current, historical = _measure_prefill(args, device, dtype, legacy)
        print(f"prefill steps: {args.measured_steps} fresh engines per side")
        print(f"current kernel prefill step : {current * 1e3:.2f} ms (median)")
        print(f"historical kernel prefill step: {historical * 1e3:.2f} ms (median)")
        print(f"engine prefill-step speedup : {historical / current:.2f}x")
        return 0
    current = _timed_steps(engine, args.measured_steps, device)

    original = mha.paged_attention_forward
    mha.paged_attention_forward = legacy
    try:
        historical = _timed_steps(engine, args.measured_steps, device)
    finally:
        mha.paged_attention_forward = original

    print(f"device={device}, dtype={dtype}, torch={torch.__version__}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"engine: batch={args.batch_size}, hidden={args.hidden_size}, layers={args.layers}, "
        f"heads={args.heads}, kv_heads={args.kv_heads}, max_seq_len={args.max_seq_len}"
    )
    print(f"warmup steps={args.warmup_steps}, measured decode steps={args.measured_steps}")
    print(f"current kernel decode step : {current * 1e3:.2f} ms (median)")
    print(f"historical kernel decode step: {historical * 1e3:.2f} ms (median)")
    print(f"engine decode-step speedup  : {historical / current:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
