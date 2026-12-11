"""Reproducible A/B benchmark for the MoE routing hot path.

``MoE.forward`` used to route tokens with a Python loop over every token and
slot, calling ``top_k_indices[i, k].item()`` inside the loop. On CUDA every
``.item()`` synchronizes the device, so the layer serialized the GPU. The
current implementation routes the whole batch with ``index_select`` /
``index_add_`` and reads the per-expert counts with a single ``tolist()``.

This script keeps a verbatim copy of the historical implementation
(:func:`_legacy_forward`) so both sides can be measured in the same process,
on the same weights and the same input, without checking out an older commit.
The copy is the implementation at commit ``a2684c81`` before the vectorization.

Examples
--------
    uv run --frozen python scripts/benchmark_moe.py --device cuda
    uv run --frozen python scripts/benchmark_moe.py --device cpu --tokens 256 1024
    uv run --frozen python scripts/benchmark_moe.py --device cuda --e2e

The reported speedup is the median of ``legacy_ms / current_ms`` over runs of
each implementation. It is a property of the layer on this host, not of the
whole framework: the end-to-end row answers how much of the layer win survives
through a two-layer decoder. See ``docs/verification/performance.md`` for the
recorded run and its environment.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as functional

from llm.core.moe.moe import MoE

# ``MoE`` is decorated by the registry, and ty therefore types the imported
# symbol as ``type`` (its ``forward`` is not resolvable through the decorator).
# Benchmarking needs to swap that class attribute, so keep an ``Any`` view of
# the class for reads/writes while the constructor/isinstance stay typed.
_MOE_CLASS: Any = cast(Any, MoE)


#: Historical routing implementation, copied verbatim from commit a2684c81.
#: Used only as the A side of the A/B benchmark and for the parity check.
def _legacy_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    original_shape = x.shape
    x = x.view(-1, self.hidden_size)

    gate_logits = self.gate(x)
    top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)
    expert_weights = functional.softmax(top_k_logits, dim=-1, dtype=x.dtype)

    output = torch.zeros_like(x)

    expert_inputs: list[list[torch.Tensor]] = [[] for _ in range(self.num_experts)]
    expert_weights_per_token: list[list[torch.Tensor]] = [[] for _ in range(self.num_experts)]
    expert_original_indices: list[list[int]] = [[] for _ in range(self.num_experts)]

    for i in range(x.size(0)):
        for k_idx in range(self.top_k):
            expert_idx = int(top_k_indices[i, k_idx].item())
            expert_inputs[expert_idx].append(x[i])
            expert_weights_per_token[expert_idx].append(expert_weights[i, k_idx])
            expert_original_indices[expert_idx].append(i)

    for i, expert in enumerate(self.experts):
        if expert_inputs[i]:
            expert_input_batch = torch.stack(expert_inputs[i])
            expert_output_batch = expert(expert_input_batch)
            expert_weights_batch = torch.stack(expert_weights_per_token[i]).unsqueeze(-1)
            weighted_expert_output = expert_output_batch * expert_weights_batch
            output.index_add_(0, torch.tensor(expert_original_indices[i], device=x.device), weighted_expert_output)

    return output.view(original_shape)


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
    mode: str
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


def _build_layer(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> Any:
    torch.manual_seed(args.seed)
    return MoE(
        hidden_size=args.hidden_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        intermediate_size=args.intermediate_size,
        dropout_p=0.0,
        bias=False,
        device=device,
        dtype=dtype,
    ).train()


def _step_output(forward: Callable[[Any, torch.Tensor], torch.Tensor], module: Any, x: torch.Tensor) -> torch.Tensor:
    module.zero_grad(set_to_none=True)
    return forward(module, x)


def _check_parity(
    module: Any,
    tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    forward: Callable[[Any, torch.Tensor], torch.Tensor],
    legacy_forward: Callable[[Any, torch.Tensor], torch.Tensor],
) -> tuple[float, float]:
    """Return (max|output diff|, max|grad diff|) on one fixed input."""
    torch.manual_seed(7)
    x = torch.randn(tokens, module.hidden_size, device=device, dtype=dtype)

    module.zero_grad(set_to_none=True)
    legacy_out = legacy_forward(module, x)
    legacy_out.square().mean().backward()
    legacy_grads = [p.grad.detach().clone() for p in module.parameters() if p.grad is not None]

    module.zero_grad(set_to_none=True)
    current_out = forward(module, x)
    current_out.square().mean().backward()
    current_grads = [p.grad.detach().clone() for p in module.parameters() if p.grad is not None]

    out_diff = (legacy_out - current_out).abs().max().item()
    grad_diff = max(
        ((left - right).abs().max().item() for left, right in zip(legacy_grads, current_grads, strict=True)),
        default=0.0,
    )
    return out_diff, grad_diff


def _bench_layer(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    tokens: int,
    mode: str,
    forward: Callable[[Any, torch.Tensor], torch.Tensor],
    legacy_forward: Callable[[Any, torch.Tensor], torch.Tensor],
) -> Row:
    module = _build_layer(args, device, dtype)
    torch.manual_seed(11)
    x = torch.randn(tokens, args.hidden_size, device=device, dtype=dtype, requires_grad=(mode == "train"))

    def make_step(fn: Callable[[Any, torch.Tensor], torch.Tensor]) -> Callable[[], object]:
        if mode == "inference":
            return lambda: _inference_step(fn, module, x)
        return lambda: _step_output(fn, module, x).square().mean().backward()

    current = _time_call(make_step(forward), device, args.warmup, args.reps)
    legacy = _time_call(make_step(legacy_forward), device, args.warmup, args.reps)

    return Row(scenario=f"layer tokens={tokens}", mode=mode, legacy=legacy, current=current)


def _inference_step(
    forward: Callable[[Any, torch.Tensor], torch.Tensor],
    module: Any,
    x: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        return forward(module, x)


def _build_decoder(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> torch.nn.Module:
    from llm.models.decoder import DecoderModel

    torch.manual_seed(args.seed)
    model = DecoderModel(
        vocab_size=256,
        hidden_size=args.e2e_hidden_size,
        num_layers=args.e2e_layers,
        num_heads=args.e2e_heads,
        max_seq_len=args.e2e_seq_len,
        num_experts=args.num_experts,
        top_k=args.top_k,
        mlp_impl="moe",
        embedding_dropout_p=0.0,
        attn_dropout_p=0.0,
        mlp_dropout_p=0.0,
        device=device,
        dtype=dtype,
    ).train()
    return model


def _bench_decoder(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    forward: Callable[[Any, torch.Tensor], torch.Tensor],
    legacy_forward: Callable[[Any, torch.Tensor], torch.Tensor],
) -> Row:
    model = _build_decoder(args, device, dtype)
    torch.manual_seed(13)
    input_ids = torch.randint(0, 256, (args.e2e_batch, args.e2e_seq_len), device=device)

    tokens_per_step = args.e2e_batch * args.e2e_seq_len
    if args.e2e_moe_layers is None:
        moe_layer_count = sum(1 for module in model.modules() if isinstance(module, MoE))
    else:
        moe_layer_count = args.e2e_moe_layers
    if moe_layer_count == 0:
        raise SystemExit("the decoder contains no MoE layer; pass --e2e-layers >= 1")

    def make_step() -> Callable[[], object]:
        def step() -> object:
            model.zero_grad(set_to_none=True)
            logits = model(input_ids)
            logits.float().square().mean().backward()
            return None

        return step

    def timed_with(forward_impl: Callable[[Any, torch.Tensor], torch.Tensor]) -> Timing:
        # The decoder reaches MoE through TransformerBlock, so the A/B switch
        # has to be the class attribute rather than a passed-in callable.
        previous = _MOE_CLASS.forward
        _MOE_CLASS.forward = forward_impl
        try:
            return _time_call(make_step(), device, args.warmup, args.reps)
        finally:
            _MOE_CLASS.forward = previous

    current = timed_with(forward)
    legacy = timed_with(legacy_forward)
    return Row(
        scenario=(
            f"decoder {moe_layer_count}x MoE tokens={tokens_per_step} "
            f"(hidden={args.e2e_hidden_size}, layers={args.e2e_layers})"
        ),
        mode="train",
        legacy=legacy,
        current=current,
    )


def _print_rows(rows: list[Row]) -> None:
    header = f"{'scenario':<62} {'mode':<9} {'legacy ms':>10} {'current ms':>11} {'speedup':>9}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.scenario:<62} {row.mode:<9} {row.legacy.median_ms:>10.2f} "
            f"{row.current.median_ms:>11.2f} {row.speedup:>8.2f}x"
        )
    print()
    for row in rows:
        print(
            f"  {row.scenario} [{row.mode}]: legacy min/median/max = "
            f"{row.legacy.min_s * 1e3:.2f}/{row.legacy.median_s * 1e3:.2f}/{row.legacy.max_s * 1e3:.2f} ms; "
            f"current = {row.current.min_s * 1e3:.2f}/{row.current.median_s * 1e3:.2f}/"
            f"{row.current.max_s * 1e3:.2f} ms"
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--e2e", action="store_true", help="also benchmark a two-layer MoE decoder training step")
    parser.add_argument("--e2e-hidden-size", type=int, default=256)
    parser.add_argument("--e2e-layers", type=int, default=2)
    parser.add_argument("--e2e-heads", type=int, default=8)
    parser.add_argument("--e2e-seq-len", type=int, default=512)
    parser.add_argument("--e2e-batch", type=int, default=8)
    parser.add_argument(
        "--e2e-moe-layers",
        type=int,
        default=None,
        help="MoE layer count to print (default: count instances in the built model)",
    )
    parser.add_argument("--skip-e2e-parity", action="store_true", help="skip the decoder parity check (slow on CPU)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    device = _resolve_device(args.device)
    dtype = _dtype(args.dtype)
    if dtype is not torch.float32 and device.type == "cpu":
        raise SystemExit("float16/bfloat16 layer benchmarks are only meaningful on CUDA in this script")

    current_forward: Callable[[Any, torch.Tensor], torch.Tensor] = _MOE_CLASS.forward
    rows: list[Row] = []
    print(f"device={device}, dtype={dtype}, torch={torch.__version__}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")
    print(
        f"warmup={args.warmup}, reps={args.reps}, hidden={args.hidden_size}, experts={args.num_experts}, top_k={args.top_k}"
    )

    for tokens in args.tokens:
        out_diff, grad_diff = _check_parity(
            _build_layer(args, device, dtype), tokens, device, dtype, current_forward, _legacy_forward
        )
        print(f"parity tokens={tokens}: max|out diff|={out_diff:.3e}, max|grad diff|={grad_diff:.3e}")
        rows.append(_bench_layer(args, device, dtype, tokens, "inference", current_forward, _legacy_forward))
        rows.append(_bench_layer(args, device, dtype, tokens, "train", current_forward, _legacy_forward))

    if args.e2e:
        if not args.skip_e2e_parity:
            model = _build_decoder(args, device, dtype)
            torch.manual_seed(17)
            input_ids = torch.randint(0, 256, (args.e2e_batch, args.e2e_seq_len), device=device)
            with torch.no_grad():
                current_logits = model(input_ids)
                model.zero_grad(set_to_none=True)
                legacy_logits = _with_legacy_forward(lambda: model(input_ids))
            print(f"decoder parity: max|logit diff|={(current_logits - legacy_logits).abs().max().item():.3e}")
            del model, input_ids, current_logits, legacy_logits
            gc.collect()
            _sync(device)
        rows.append(_bench_decoder(args, device, dtype, current_forward, _legacy_forward))

    _print_rows(rows)

    restored = _MOE_CLASS.forward is current_forward
    print(f"\nMoE.forward restored: {restored}")
    return 0 if restored else 1


def _with_legacy_forward(call: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Run ``call`` with ``MoE.forward`` temporarily replaced by the legacy loop."""
    current = _MOE_CLASS.forward
    _MOE_CLASS.forward = _legacy_forward
    try:
        return call()
    finally:
        _MOE_CLASS.forward = current


if __name__ == "__main__":
    raise SystemExit(main())
