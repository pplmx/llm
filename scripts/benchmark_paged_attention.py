"""Reproducible A/B benchmark for the paged-attention decode hot path.

``paged_attention_forward`` used to gather K/V with a Python loop over batch
rows and over each row's physical blocks, calling ``seq_lens[b].item()`` per row
(one device synchronisation each) and concatenating per-block slices before
padding every row to the batch maximum. Continuous batching decode calls this
kernel once per layer per step, so the per-row Python work is on the serving
hot path.

The current implementation routes one-query-token batches through a vectorized
gather/mask path. This script keeps a verbatim copy of the historical kernel
(commit ``a2684c81`` plus this round's earlier state) as the A side, so both
implementations run in one process on the same caches, tables and sequence
lengths.

Examples
--------
    uv run --frozen python scripts/benchmark_paged_attention.py --device cuda
    uv run --frozen python scripts/benchmark_paged_attention.py --device cuda --batch-sizes 1 8 32
    uv run --frozen python scripts/benchmark_paged_attention.py --device cpu --seq-lens 64 128

The number is a kernel speedup: it does not include the engine's per-step
Python bookkeeping, sampling or projection layers. See
``docs/verification/performance.md`` for the recorded run and limits.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from llm.core.paged_attention.attention import paged_attention_forward


#: Historical gather kernel, copied verbatim from the pre-vectorization state.
#: Used only as the A side of the A/B benchmark and for the parity check.
def _legacy_paged_attention_forward(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    num_kv_heads: int,
    block_size: int = 16,
    query_lens: Tensor | None = None,
) -> Tensor:
    batch_size, num_heads, _query_len, head_dim = q.shape
    if k_cache.ndim == 5:
        k_cache = k_cache[0]
        v_cache = v_cache[0]
    num_blocks = k_cache.shape[0]

    max_seq_len = seq_lens.max().item()

    k_gathered = []
    v_gathered = []
    for b in range(batch_size):
        seq_len = seq_lens[b].item()
        num_blocks_needed = (seq_len + block_size - 1) // block_size
        seq_block_ids = block_tables[b, :num_blocks_needed].tolist()
        k_seq = []
        v_seq = []
        for i, block_id in enumerate(seq_block_ids):
            if block_id < 0 or block_id >= num_blocks:
                continue
            start = 0
            end = seq_len - (num_blocks_needed - 1) * block_size if i == num_blocks_needed - 1 else block_size
            k_seq.append(k_cache[block_id, :, start:end, :])
            v_seq.append(v_cache[block_id, :, start:end, :])

        if k_seq:
            k_full = torch.cat(k_seq, dim=1)
            v_full = torch.cat(v_seq, dim=1)
        else:
            k_full = k_cache.new_zeros(num_kv_heads, 0, head_dim)
            v_full = v_cache.new_zeros(num_kv_heads, 0, head_dim)

        if k_full.shape[1] < max_seq_len:
            pad_len = int(max_seq_len - k_full.shape[1])
            k_full = torch.cat([k_full, k_full.new_zeros(num_kv_heads, pad_len, head_dim)], dim=1)
            v_full = torch.cat([v_full, v_full.new_zeros(num_kv_heads, pad_len, head_dim)], dim=1)
        k_gathered.append(k_full)
        v_gathered.append(v_full)

    k_full = torch.stack(k_gathered, dim=0).to(q.device)
    v_full = torch.stack(v_gathered, dim=0).to(q.device)
    if num_kv_heads != num_heads:
        repeat_factor = num_heads // num_kv_heads
        k_full = k_full.repeat_interleave(repeat_factor, dim=1)
        v_full = v_full.repeat_interleave(repeat_factor, dim=1)

    scale = head_dim**-0.5
    attn_weights = torch.matmul(q, k_full.transpose(-2, -1)) * scale
    col_idx = torch.arange(max_seq_len, device=q.device).reshape(1, 1, 1, -1)
    attn_mask = col_idx >= seq_lens.reshape(-1, 1, 1, 1)
    if _query_len > 1:
        row_idx = torch.arange(_query_len, device=q.device).reshape(1, 1, -1, 1)
        if query_lens is not None:
            prefill_rows = query_lens.reshape(-1, 1, 1, 1) > 1
            attn_mask = attn_mask | ((col_idx > row_idx) & prefill_rows)
        else:
            attn_mask = attn_mask | (col_idx > row_idx)
    attn_weights = torch.softmax(attn_weights.masked_fill(attn_mask, float("-inf")), dim=-1)
    return torch.matmul(attn_weights, v_full)


@dataclass(frozen=True)
class Timing:
    median_s: float
    min_s: float
    max_s: float

    @property
    def median_ms(self) -> float:
        return self.median_s * 1e3


@dataclass(frozen=True)
class Row:
    scenario: str
    legacy: Timing
    current: Timing

    @property
    def speedup(self) -> float:
        return self.legacy.median_s / self.current.median_s


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_call(fn: Callable[[], object], device: torch.device, warmup: int, reps: int) -> Timing:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples: list[float] = []
    for _ in range(reps):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append(time.perf_counter() - start)
    return Timing(median_s=statistics.median(samples), min_s=min(samples), max_s=max(samples))


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    return device


def _dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def _make_inputs(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    seq_len: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build caches + padded block tables with mixed per-row lengths.

    Every third row keeps the full ``seq_len``; the others are shorter so the
    table padding and the decode mask are exercised, as they are in the engine
    where rows finish at different times.
    """
    blocks_per_row = (seq_len + args.block_size - 1) // args.block_size
    num_blocks = blocks_per_row * batch_size + 8
    torch.manual_seed(args.seed)
    k_cache = torch.randn(num_blocks, args.kv_heads, args.block_size, args.head_dim, device=device, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.full((batch_size, blocks_per_row), -1, dtype=torch.long, device=device)
    lengths = torch.empty(batch_size, dtype=torch.long, device=device)
    for row in range(batch_size):
        start = row * blocks_per_row
        block_tables[row] = torch.arange(start, start + blocks_per_row, device=device)
        short = (row * 13) % max(1, seq_len // 2)
        lengths[row] = seq_len if row % 3 == 0 else seq_len - short
    query_len = seq_len if args.prefill else 1
    q = torch.randn(batch_size, args.heads, query_len, args.head_dim, device=device, dtype=dtype)
    return q, k_cache, v_cache, block_tables, lengths


def _bench_scenario(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    seq_len: int,
) -> Row:
    q, k_cache, v_cache, block_tables, seq_lens = _make_inputs(args, device, dtype, batch_size, seq_len)

    query_lens = seq_lens if args.prefill else None

    def current() -> Tensor:
        return paged_attention_forward(
            q,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            args.kv_heads,
            block_size=args.block_size,
            query_lens=query_lens,
        )

    def legacy() -> Tensor:
        return _legacy_paged_attention_forward(
            q,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            args.kv_heads,
            block_size=args.block_size,
            query_lens=query_lens,
        )

    with torch.no_grad():
        parity = (current() - legacy()).abs().max().item()
    if parity != 0.0:
        raise SystemExit(f"parity failure at batch={batch_size}, seq={seq_len}: max|delta|={parity:.3e}")

    current_timing = _time_call(current, device, args.warmup, args.reps)
    legacy_timing = _time_call(legacy, device, args.warmup, args.reps)
    mode = "prefill" if args.prefill else "decode"
    return Row(scenario=f"{mode} batch={batch_size} seq={seq_len}", legacy=legacy_timing, current=current_timing)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--prefill", action="store_true", help="benchmark multi-query prefill instead of one-token decode"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    device = _resolve_device(args.device)
    dtype = _dtype(args.dtype)
    if dtype is not torch.float32 and device.type == "cpu":
        raise SystemExit("float16/bfloat16 paged-attention benchmarks are only meaningful on CUDA in this script")
    if args.heads % args.kv_heads:
        raise SystemExit("--heads must be a multiple of --kv-heads")

    print(f"device={device}, dtype={dtype}, torch={torch.__version__}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"warmup={args.warmup}, reps={args.reps}, heads={args.heads}, kv_heads={args.kv_heads}, "
        f"head_dim={args.head_dim}, block_size={args.block_size}"
    )

    rows = [
        _bench_scenario(args, device, dtype, batch_size, seq_len)
        for batch_size in args.batch_sizes
        for seq_len in args.seq_lens
    ]

    header = f"{'scenario':<32} {'legacy ms':>10} {'current ms':>11} {'speedup':>9}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row.scenario:<32} {row.legacy.median_ms:>10.2f} {row.current.median_ms:>11.2f} {row.speedup:>8.2f}x")
    print()
    for row in rows:
        print(
            f"  {row.scenario}: legacy min/median/max = {row.legacy.min_s * 1e3:.2f}/"
            f"{row.legacy.median_s * 1e3:.2f}/{row.legacy.max_s * 1e3:.2f} ms; current = "
            f"{row.current.min_s * 1e3:.2f}/{row.current.median_s * 1e3:.2f}/"
            f"{row.current.max_s * 1e3:.2f} ms"
        )
    print("\nparity: every scenario checked output max|delta| == 0 against the historical kernel")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
