# Scripts

This directory contains development and utility scripts for the LLM framework.

## Usage

All scripts can be run with `uv run`:

```bash
uv run scripts/<script_name>.py [options]
```

## Available Scripts

| Script                    | Description                                          |
| ------------------------- | ---------------------------------------------------- |
| `e2e_pipeline.py`         | End-to-end smoke test (Train → Evaluate → Inference) |
| `train_simple_decoder.py` | Train a decoder model on text files                  |
| `benchmark_inference.py`  | Benchmark inference performance                      |
| `quantize_eval.py`        | Perplexity gate before/after GPTQ on a real model    |
| `diff_junit.py`           | Compare two pytest JUnit reports case by case        |
| `verify_guards.py`        | Re-check that each regression guard still fires      |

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
