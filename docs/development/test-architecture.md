# Test Architecture

How tests are organized, how they behave on CPU-only hosts, and how CI splits
fast per-push feedback from the slow deep gate. See also
`.agents/skills/run-ci/SKILL.md` for the runnable commands and
[`Justfile`](https://github.com/pplmx/llm/blob/main/Justfile) for the recipes.

## Core problem (why this design exists)

The repo has a large test surface (5300+ tests; `uv run pytest --co` reports the
current count, and the CPU-clean gate runs 5100+ of them). CI used to run the **full
suite** (every marker) + coverage on GPU-less 3-OS runners on **every push**,
which:

- **timed out at 6 h** (the heavy/e2e/GPU tests never finished), so CI was red
  for months without anyone noticing the real failures underneath; and
- **failed on GPU-dependent tests** because GPU-less runners don't have GPUs —
  tests either failed outright or were skipped inconsistently.

Two performance pushes (fused penalty kernels, vectorized GAE, AWQ chunking)
shortened the full suite enough (6 h → ~15 min) that the **real** pre-existing
failures surfaced: 6 tests that were never reached before the timeout.

The architecture below makes three things true at once: per-push CI is *fast*
and *CPU-clean*, GPU-less hosts *skip* GPU tests instead of failing, and the
slow full-suite gate still runs (just not on every push).

## Marker taxonomy (`pytest.toml` `[tool.pytest.ini_options].markers`)

| Marker         | Meaning                                     | In per-push core? |
| -------------- | ------------------------------------------- | ----------------- |
| `quick`        | < 1 s unit test                             | ✅                |
| `slow`         | 1–30 s, mid-weight                          | ✅                |
| `heavy`        | > 30 s or resource-heavy (paged attn, dist) | ❌ (deep gate)    |
| `e2e`          | end-to-end workflow                         | ❌ (deep gate)    |
| `gpu`          | needs ≥ 1 usable GPU                        | ❌ auto-skip      |
| `multi_gpu`    | needs ≥ 2 usable GPUs                       | ❌ auto-skip      |
| `need_gpu(n)`  | needs exactly ≥ n usable GPUs               | ❌ auto-skip      |
| `full_cluster` | needs 8 GPUs                                | ❌ auto-skip      |

Markers are registered in `tests/conftest.py::pytest_configure` and the
per-marker counts live in AGENTS.md.

### Unmarked tests are CPU tests

The absence of a marker is a claim, not a default: **an unmarked test must pass
on a CPU-only host and must not spend more than ~2 s there**. Both halves of
that claim were being broken, and neither showed up in CI because the dev boxes
have GPUs:

- Six tests ran **>7 s each on CPU** (59 s, 23 s, 19 s, 19 s, 15 s, 12 s) with no
  `heavy` marker, so `just test-fast` paid for them on every run. Any test over
  30 s belongs in `heavy` per the table above; the two end-to-end training runs
  in that group (ASR transcription, decoder overfitting) are resource tests by
  construction. Marking them cut the CPU gate from **450 s to 299 s** without
  dropping a single assertion from the suite — they still run in `just test` /
  `just test-heavy`.
- A test that only *happens* to pass on CPU is not a CPU test. Anything that
  allocates CUDA tensors, asserts on multi-GPU structure, or trains to
  convergence on hardware the host may not have needs a `gpu`-family marker so
  the collection hook can skip it by hardware, not by luck.

### Hardware-dependent assertions vs. genuine defects

A test may also fail on a small host without being broken in any useful sense:
it asserts something that is only *true* on adequate hardware. Two shipped
checks did this — `TestDocumentedYamlBlocksValidate` and
`test_shipped_training_configs_all_load` both feed every documented / shipped
YAML through the real `Config` validators, and a block pinning
`distributed.gpus_per_node: 4` is **correctly** rejected on a 0-GPU machine
(`DistributedConfig` promises what it can verify). Failing there reads as a
docs bug while the actual condition is "this host cannot run the thing the
snippet documents".

`gpus_per_node` is a **worker count, not a hardware demand**: its consumers
spawn that many local processes and fall back to one CPU process when no GPU is
usable, and the shipped CPU demos pin `1` precisely so an idle multi-GPU host
does not fan a tutorial into one DDP rank per card. So `1` must load anywhere;
only a request for **more than one** worker needs that many real GPUs, and
refusing those on a smaller host is the validator working.

Those two tests therefore skip a block only when it asks for more than one
worker and the host cannot provide them, each carrying an anti-vacuity
assertion so the filter cannot silently excuse every block. This is the place to
exercise a GPU-count guard: **the validator must still reject a too-large
request on a host that has the GPUs**, which the `gpu`-marked runs cover.

The first version of this filter excused `gpus_per_node: 1` too, which was
wrong — it treated a worker count as a hardware requirement and, in doing so,
papered over a real validator bug that made every CPU demo unloadable on a
GPU-less machine. Skipping in a test is the right answer only when the *test's
expectation* is hardware-dependent; when the product would also refuse a
legitimate configuration, the product is what needs fixing.

## GPU handling (the "how to run without a GPU" contract)

The GPU strategy is a strict fallback ladder. Each test falls into exactly one
bucket:

1. **GPU-only / too-slow-on-CPU** — marked `gpu` / `multi_gpu` / `need_gpu(n)` /
   `full_cluster`. These *require* GPU semantics or would be impractically slow
   on CPU (distributed `tensor_parallel`/`pipeline`/`tp_dp` e2e, DDP). Without
   enough GPUs they **skip** — a CPU-only host never wastes time running them.
2. **Fast on CPU** — unmarked / `quick` / `slow`. They run on CPU everywhere
   (and pick a GPU device when present for speed).
3. **Slow CPU-resource tests** — `heavy` (convergence, full task trians). Not
   GPU-dependent; excluded from the per-push core gate and run in the deep gate.

`tests/conftest.py::pytest_collection_modifyitems` is the **single** owner of
GPU availability. Using `tests.support.devices.cuda_device_count()` (visible
**and** enough free VRAM), it auto-adds a skip to every GPU-requiring marker
when the host is short of usable GPUs:

- `need_gpu(n)` → skip if `< n` (default `n=1`)
- `gpu` → skip if `< 1`
- `multi_gpu` → skip if `< 2`
- `full_cluster` → skip if `< 8`

So a CPU-only CI runner or laptop **skips** (never fails, never hangs) GPU
tests — including currently `need_gpu(4..8)` distributed/e2e tests that would
otherwise crawl or crash on CPU. The per-push core gate (`just test-fast` /
`just test-cov-fast`) also **excludes** all four GPU markers so a CPU host
never even collects them. GPU tests run via `just test` / `just test-gpu` on a
GPU host or self-hosted GPU runner; when GPUs are present, `just test-parallel`
spreads CPU-clean work across them with pytest-xdist.

### CUDA cached memory note

PyTorch's caching allocator keeps a process's GPU memory allocated for its
whole lifetime and only returns it to the driver at process exit. During a GPU
suite, `nvidia-smi` therefore shows *our* pytest process holding memory — that
is expected, not a leak; the memory is freed when the process exits. Running
GPU tests as a separate short `test-gpu` process (rather than inside the giant
full suite) shortens how long GPUs appear "reserved" on a shared box.

### Known host-NCCL limitation (tp_dp / tp-checkpoint e2e)

The multi-GPU `need_gpu(n)` engine e2e tests (`test_tp_dp_2d_engine.py`,
`test_tp_checkpoint_roundtrip.py`) additionally assume the host's NCCL can run
*multiple concurrent ranks on distinct GPUs*. On some machines (virtualized
CUDA / misdetected topology) NCCL reports "Multiple Ranks are using the same
GPU/Partition" even when `set_device` assigns a distinct GPU per rank — a
host-environment limit, not a code bug (reproducible with a 5-line 6-process
`all_reduce`, and flaky under full-suite GPU load: the tests pass in isolation
but can fail at the end of a long GPU-heavy run). These tests are gated by
`need_gpu(n)` so a GPU-less CI runner skips them; they need a host with working
multi-rank NCCL.

## Test profiles (`Justfile`)

| Recipe          | Marker selection                                    | Use                                          |
| --------------- | --------------------------------------------------- | -------------------------------------------- |
| `test-quick`    | `quick`                                             | < 1 min iterative smoke                      |
| `test-fast`     | `not heavy/e2e/gpu/multi_gpu/need_gpu/full_cluster` | CPU-clean daily dev gate (~5 min)            |
| `test-cov-fast` | same as `test-fast` + coverage                      | **per-push CI gate** (`--cov-fail-under=84`) |
| `test`          | all markers                                         | full suite on a GPU host                     |
| `test-gpu`      | `gpu OR multi_gpu OR need_gpu OR full_cluster`      | GPU-only, on a GPU host / self-hosted runner |
| `test-heavy`    | `heavy`                                             | slow resource tests (separate job)           |
| `test-e2e`      | `e2e`                                               | end-to-end workflows                         |
| `test-cov`      | all markers + coverage                              | authoritative deep gate (scheduled)          |

All recipes run `uv run --frozen`.

### Gates that are not pytest marker selections

The table above covers the marker-based suites. Four more recipes check things a
test selection cannot, and none of them is implied by the others:

| Recipe               | What it proves                                                                                                       |
| -------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `check`              | lockfile is current, `ruff` + `ty` clean, every example compiles                                                     |
| `docs`               | the mkdocs site builds with `--strict`                                                                               |
| `wheel-check`        | the built wheel INSTALLS into a clean venv and runs: `llm --version`, every subcommand, every module, the registries |
| `preflight`          | runs check + docs + test-fast + test-gpu + test-heavy + test-e2e in order, on a GPU host                             |
| `just verify-guards` | each recorded regression guard still goes RED when its fix is reverted                                               |

`wheel-check` is the one that surprises people: a green suite says nothing about
the artefact. A release once shipped a CLI that could not start at all, because
`typer` was only a transitive dependency — no test had ever installed the wheel.
`docs` is likewise not covered by the suite: `mkdocs --strict` promotes WARNINGs,
so a markdown file that exists but is missing from `nav` is only an INFO line and
builds "successfully" while being unreachable on the site.

`just verify-guards` answers a different question from the gates above: not
"does the code work" but "does the test guarding this fix still notice when the
fix is gone". It pairs each recorded defect with the one-line mutation that
reintroduces it and the test file that must go red, reverts the source, runs the
test and restores the file. Run it after touching anything a guard anchors to -- a
later refactor can turn a guard into a test that passes with and without the code,
and the suite stays green either way. It refuses to run when `src/` has
uncommitted changes (the restore would discard them) and reports a drifted anchor
as `STALE` rather than passing quietly; `tests/test_verify_guards.py` fails the
normal suite when an anchor disappears.

It runs all recorded guards, which takes one test-file run per entry. To narrow it
while iterating on a single fix, pass the script's own flags through the recipe:
`just verify-guards --only <name> [<name> ...]`.

## CI split (`.github/workflows/ci.yml`)

- **Per-push** — `lint`, `doctest`, `build-and-test` (ubuntu/macos/windows):
  `build-and-test` runs **`just test-cov-fast`** — the CPU-clean core suite +
  coverage. Fast (minutes), green on GPU-less runners.
- **Scheduled / manual** — `test-full` (ubuntu): `just test-cov` (full suite +
  coverage). Heavy/e2e included; too slow for per-push, so it runs on the
  weekly schedule + `workflow_dispatch`.
- **GPU** — no CI runner has GPUs; GPU tests auto-skip there. A self-hosted GPU
  runner runs `just test` / `just test-gpu` (tracked in ROADMAP Tier 3).

### Why terminal width matters (CLI help tests)

Rich/typer render `--help` at the detected terminal width. On a non-tty or CI
runner that width can be narrow, truncating each option to a couple of
characters so the option *names* (`--model`, `--host`, …) disappear from the
output — breaking CLI-help assertions that pass locally. `tests/conftest.py`
has an autouse `_force_wide_terminal` fixture that sets `COLUMNS=120`/`LINES=40`
for every test, so CLI-help rendering is deterministic. This fixed 5 surfaced CI
failures and hardens the whole CLI-help family.

## Runtime optimization

- Full suite was 6 h (CI timeout) → now ~15 min (perf work).
- The per-push core gate (`test-cov-fast`) runs in ~5 min with coverage, so CI
  gives fast green/red on every push.
- GPU tests isolated into `test-gpu` so they only tax GPU hosts and can be
  scheduled independently.
