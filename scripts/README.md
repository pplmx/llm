# Scripts

This directory contains development and utility scripts for the LLM framework.

## Usage

All scripts can be run with `uv run`:

```bash
uv run scripts/<script_name>.py [options]
```

## Available Scripts

| Script                           | Description                                          |
| -------------------------------- | ---------------------------------------------------- |
| `e2e_pipeline.py`                | End-to-end smoke test (Train → Evaluate → Inference) |
| `train_simple_decoder.py`        | Train a decoder model on text files                  |
| `benchmark_inference.py`         | Benchmark inference performance                      |
| `quantize_eval.py`               | Perplexity gate before/after GPTQ on a real model    |
| `benchmark_moe.py`               | A/B benchmark for the MoE routing hot path           |
| `dead_code_audit.py`             | Static reference audit for the dead-code report      |
| `check_bug_property_registry.py` | Gate the fixed-bug registry against tests/guards     |
| `diff_junit.py`                  | Compare two pytest JUnit reports case by case        |
| `verify_guards.py`               | Re-check that each regression guard still fires      |

## Script Details

### e2e_pipeline.py

Automated end-to-end pipeline for validating the framework:

```bash
# Quick test with defaults
uv run scripts/e2e_pipeline.py

# Custom configuration
uv run scripts/e2e_pipeline.py --epochs 5 --hidden-size 128 --num-layers 4
```

Options:

- `--hidden-size`: Model dimension (default: 64)
- `--num-layers`: Number of transformer layers (default: 2)
- `--epochs`: Training epochs (default: 3)
- `--num-samples`: Synthetic samples to generate (default: 200)
- `--device`: Device to use: 'cpu', 'cuda', or 'auto' (default: auto)

### train_simple_decoder.py

Train a decoder model on your own text data:

```bash
uv run scripts/train_simple_decoder.py \
  --file-path data/train.txt \
  --val-file-path data/val.txt \
  --epochs 10 \
  --batch-size 32
```

### verify_guards.py

A guard test is only as good as the day it was written: a later refactor can turn it into a
test that passes with and without the fix, and nothing notices because the suite is green
either way.

```bash
# Revert every recorded fix in turn and confirm the guard test goes red
uv run scripts/verify_guards.py

# Just a few
uv run scripts/verify_guards.py --only alibi fp8
uv run scripts/verify_guards.py --list
```

Each entry pairs a one-line mutation with the test file that must notice it. The script
rewrites source files in place and restores them, so it refuses to run when `src/` has
uncommitted changes. Exit status is 1 if any guard stays green after its fix is reverted.

### benchmark_inference.py

Benchmark inference throughput and latency:

```bash
uv run scripts/benchmark_inference.py
```

### benchmark_moe.py

Reproducible A/B benchmark for the MoE routing hot path:

```bash
uv run scripts/benchmark_moe.py --device cuda
uv run scripts/benchmark_moe.py --device cuda --tokens 4096 --e2e
```

The script embeds the pre-vectorization routing loop (commit `a2684c81`) as the
baseline and measures both implementations in the same process, on the same
weights and input. It reports median fwd+bwd and inference latency, the
output/gradient parity (must be 0 for a meaningful speedup), and an optional
two-layer decoder training step. See `docs/verification/performance.md` for the
recorded numbers, environment and limits.

### dead_code_audit.py

Static reference audit used for the "delete half the codebase" feasibility
report:

```bash
uv run scripts/dead_code_audit.py
uv run scripts/dead_code_audit.py --json
uv run scripts/dead_code_audit.py --modules --detail
```

It walks `src/llm`, tests, docs, examples, scripts, entry points and registry
strings, then prints a per-module reference classification. Exit status is 0;
the report (`docs/verification/dead-code.md`) explains why module-level dead
code is zero and what deleting 50% would remove.

### check_bug_property_registry.py

Validates the generated fixed-bug inventory (`tests/property/bug_registry.py`)
against the tree it describes: statuses, id prefixes, required fields, property
test functions (parsed with `ast`), duplicate claims, and agreement with
`scripts/verify_guards.py` in both directions.

```bash
uv run --frozen python scripts/check_bug_property_registry.py
uv run --frozen python scripts/check_bug_property_registry.py --list-property-tests
```

Exit status is 0 only when the registry is consistent; see
`docs/verification/fixed-bugs.md` for the counts and the generation rules.

### benchmark_paged_attention.py

A/B benchmark for the paged-attention decode gather:

```bash
uv run scripts/benchmark_paged_attention.py --device cuda
uv run scripts/benchmark_paged_attention.py --device cuda --batch-sizes 1 8 32 --seq-lens 512 1024
uv run scripts/benchmark_paged_attention.py --device cuda --prefill --batch-sizes 8 32 --seq-lens 512 1024
```

The historical per-row/per-block gather is embedded as the A side. The script
checks output parity (max|delta| must be 0), then reports median latency and
speedup for mixed-length rows and padded block tables. Scope and limits are in
`docs/verification/performance.md` §3.4.

### symbol_dead_code_audit.py

AST audit of top-level symbols (functions, classes, constants, type aliases)
against runtime roots, `__all__`, entry points, registries, tests, docs and
examples:

```bash
uv run scripts/symbol_dead_code_audit.py
uv run scripts/symbol_dead_code_audit.py --json --detail
```

It only reports candidates; deleting a symbol remains a reviewed change. The
module-level counterpart is `dead_code_audit.py`.

### benchmark_paged_engine.py

Measures how much of the paged-kernel win survives a full continuous-batching
decode step (scheduler, per-row K/V writes, two decoder layers, sampling):

```bash
uv run scripts/benchmark_paged_engine.py --device cuda --batch-size 32
```

The kernel A/B is the same one used by `benchmark_paged_attention.py`; the
engine is stateful, so this reports per-step latency, not output equality.
Recorded numbers and the honest kernel-vs-engine distinction are in
`docs/verification/performance.md` §3.4.
