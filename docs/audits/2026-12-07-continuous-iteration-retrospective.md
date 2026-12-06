# Continuous Iteration Retrospective — 2026-12-07 series

**Date**: 2026-12-07
**Repo state at review**: branch `main`, 34 commits past `cdadda9a`
**Gate baseline at end**: `test-fast` 5392 passed / 8 skipped; `test-heavy` 89 passed / 16 skipped; `test-e2e` 59 passed / 5 skipped; `test-gpu` 38 passed / 30 skipped; `test-doc`, `check`, `docs`, `wheel-check` green; `just verify-guards` reports all 32 guards fire.

> **Status**: snapshot retrospective. This document records *what was found and how it was found*,
> not current state. Do not edit after-the-fact; write a new audit instead.

---

## 1. Why this document exists

A continuous-iteration series ran 68 rounds over this repository, producing 34 commits:
**9 fixes**, 21 test-only commits, 3 documentation commits and 1 build/tooling commit.

The ratio is itself the finding. The first ~18 rounds were defect-hunting and found real
bugs; from roughly round 19 onward the productive method changed from "read code and look
for problems" to "measure coverage and close gaps", and the last ~7 rounds produced
consolidation rather than new discoveries. This document records both phases, the methods
that worked, and — because it is the least documented part of an audit — **the auditor's own
failure modes**.

## 2. Defects found and fixed

Ordered by blast radius. Each entry is a user-visible failure, not a hypothetical.

### 2.1 Every non-ASCII reply streamed as replacement characters

All three streaming paths (eager, speculative, continuous batching) accumulated output as
`tokenizer.decode([token_id])`, one token at a time. A byte-level BPE vocabulary splits a
multi-byte character across tokens, and each fragment decodes ALONE to U+FFFD.

- **Measured**: `中` encodes to three tokens whose individual decodes are `'�', '�', '�'`
  while decoding all three gives `中`. A Chinese reply streamed as tofu while the
  non-streamed reply of the same ids was correct.
- **Fix**: `IncrementalDecoder` decodes the growing document and emits only what became
  complete.
- **Follow-on** (found the next round): two of the three backends never called `finalize()`,
  so a stream ending mid-character lost its tail. Measured: 12 of 18 truncation points leave
  text held.

### 2.2 The structured-output mask admitted tokens its own grammar rejects

`build_logit_mask` tested `all(char in allowed for char in text)` where `allowed` describes
only the legal NEXT character.

- **Measured**: 685 of 7033 admitted tokens (9.7%) were rejected by the automaton's own
  `feed`. Worse than a wasted step — an admitted `"} "` moves the grammar to `failed`, the
  processor gives up, and the rest of the run is unconstrained.
- **Also wrong in the other direction**: `,"b"` is a legal continuation whose middle
  characters are not currently allowed, so the mask forbade it.
- **Fix**: replay each candidate on a copy; keep the single-character case (the whole
  vocabulary of the only maskable tokenizer here) decided by membership, which is exact.

### 2.3 `/v1/chat/completions` accepted a schema and never checked the reply

`_response_format_spec` returns `(instruction, schema, name)`; the handler bound the last two
to `_format_schema` / `_format_name` and used neither.

- **Measured**: the same non-conforming reply logged a WARNING through `/v1/responses` and
  produced **zero log records** through `/v1/chat/completions`.
- The grammar cannot cover it: it enforces JSON syntax, and a syntactically valid object
  missing a required key passes it.

### 2.4 Ten schema keywords were silently ignored

`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `minLength`,
`maxLength`, `pattern`, `minItems`, `maxItems`, `uniqueItems`, `const` — none enforced, none
reported.

- **Measured**: a schema asking for `{"age": {"minimum": 18}}` reported `{"age": 5}` as
  **valid**, so the server certified a response the caller's own JSON Schema rejects.
- Two traps handled up front: `bool` is an `int` (guarding `minimum: 1`), and
  `0.3 / 0.1 == 2.9999999999999996` (rounding before deciding `multipleOf`).

### 2.5 Infini-Attention back-propagated a wrong gradient

`InfiniMemory.retrieve` normalised by `phi_q @ self.z` with `float(...)`, cutting the autograd
graph. The forward result is bit-identical either way.

- **Measured**: analytic gradient **1.379** against a numerical one of **0.238** — a 5.8×
  error a training run would have followed.
- **Detection**: finite differences. No shape or value assertion could see it.

### 2.6 `padding_idx` was model state filed as a per-forward convention

`DecoderModel(padding_idx=k)` zeroes embedding row *k* and pins its gradient at zero —
measured on two same-seed models, the state dicts differ.

- It had no `ModelConfig` field, so a checkpoint could not record it: reloading resumes
  training a row the saved weights had frozen, with every shape matching.
- **The hole survived a guard written to prevent exactly this.** The guard listed
  `padding_idx` beside `is_causal` as a "caller convention". They are not alike: `is_causal`
  changes the attention mask and leaves every tensor identical (measured), `padding_idx`
  changes a stored parameter. That allowlist is why nothing noticed.

## 3. Detection techniques: what worked, what did not

### 3.1 Coverage-guided gap finding — the most productive method

From round 19 onward this replaced blind scanning and produced 12 commits. The productive
question was not "does coverage look low" but "**is this uncovered path actually
unreachable?**" — `pyproject.toml` already distinguished the two, naming
`tensor_parallel.py` (8.94%) as needing a multi-GPU runner while noting that
`lm_eval_lm.py` was once dismissed as "optional dep" and later measured at 98.46%.

Every module worth fixing fell in the second class: `cli/quantize.py`'s raw-text calibration
branch (16 lines, zero hits, CPU-reachable), `cli/decompose.py` and `cli/prune.py`'s error
paths, `serving/routers/completions.py`'s backpressure mapping.

**Caution learned the hard way**: coverage numbers are only meaningful against the marker set
they were collected from. Two rounds were spent chasing `sft.py:9` / `dpo.py:9` as
"uncovered" when the `/tmp/cov.xml` in hand came from the CPU-clean set, which excludes the
e2e tests that do construct those datamodules.

### 3.2 Mutation testing — the highest confidence per change

Every fix and every new test in this series was mutation-verified. It repeatedly caught
**fake-passing tests written by the auditor in the same round**:

- A multimodal shift test that compared two reference losses and **never called
  `_multimodal_loss`**; deleting the shift left it green. (Fixed by calling the function.)
- A scheduler test asserting only `scheduler is not None`, which a disabled warmup wrapper
  also satisfies. (Fixed by requiring `SequentialLR` for step/cosine.)
- An empty-parameter-list test that asserted a `ValueError` the code does not raise.
  (Corrected to the measured behaviour: one group holding zero parameters.)

Three separate attempts at designing a mutation were themselves invalid — a comment-only
edit that left the anchor matching, a mutation whose effect the assertions could not observe,
and a restore that ran too early to be measured. **The mutation must be designed against the
assertion, not against the source.**

### 3.3 Sibling-implementation scanning

The canonical shifted next-token factorization appears in **five** places. Tests existed for
none of the four copies beyond `lm_task`; this series added all four
(GRPO, multimodal, distill, plus `lm_task`'s own three guards). The failure mode is invisible
in the loss value — an un-shifted pair still produces a finite number, just one that lets the
model copy its input.

The same sweep found the `sequence length must be > 1` guard in five files with only two
tested.

### 3.4 Gate-gap detection — defects in the verification system itself

Two of the most valuable findings were in the gates, not the code:

- **`mkdocs --strict` cannot catch an unlisted page.** A markdown file absent from `nav` is
  reported at INFO level only. ADR 014-017 were published to disk and invisible on the site,
  including ADR-017, the design record for `serving/json_grammar.py`.
- **`just test-parallel` could not run at all.** `ALL_DEVICES` was derived from free VRAM, so
  each xdist worker resolved it at a different moment — and eight workers starting at once
  create eight CUDA contexts, changing what the next worker sees. Measured: the usable-GPU
  count came back as **0, 1 and 8** in different workers, and pytest-xdist aborts on
  differing collections before executing anything. The list now comes from
  `torch.cuda.device_count()` and the VRAM question is answered at run time by a
  `pytest_runtest_setup` hook.

### 3.5 Techniques that produced nothing

Recorded so they are not retried first:

- **`TODO`/`FIXME` scan**: one hit in the whole tree, already documented as a deliberate
  research-framework equivalent.
- **ROADMAP unchecked-item audit**: all eleven were honest. `TensorRT` and `Core ML` have real
  hardware blockers.
- **Broad repository sweeps** produced a long list of modules with "no same-named test file",
  almost all false positives (tests are named by behaviour, not by module).
- **Exception-swallowing scan**: nine log-only handlers, all deliberate and commented.

## 4. The auditor's own failure modes

This section is unusual for an audit and is included because these cost more time than any
product defect.

### 4.1 Fake-passing tests, written and caught three times

Described in §3.2. All three were caught by mutation-testing **in the same round**, before
commit. The lesson is not "write better tests" but "**the mutation is the test of the test**".

### 4.2 Invalid mutations, three times

A mutation that does not change what the assertion observes proves nothing, and its green
result looks like evidence. The three shapes: an edit that left the anchor intact, a mutation
whose effect the assertions could not observe, and a restore executed before measurement.

### 4.3 Wrong assumptions asserted instead of measured

- `build_optimizer_for([])` was assumed to raise `ValueError`; it returns a valid optimizer
  with zero parameters.
- `should_retry` was assumed to be a JSON body field; it is the `x-should-retry` header.
- PPO was assumed to resolve `PPODataModule`; no such class exists — it resolves
  `PromptDataModule`.
- `rms_norm`'s fp64 error was computed against a reference using the wrong epsilon, turning a
  correct implementation into an apparent 8e-6 defect.

In each case the fix was to change the test, **not the code**. Asserting the assumption would
have introduced a real bug.

### 4.4 Degenerate output loops, ~30 occurrences

The most costly failure: while preparing a tool call, the response would repeat an
expanding `<details>` block until the round was unusable. Rounds 14, 17-18, 20, 25, 27-29,
32-35, 38, 40, 42-43, 45-46, 48, 50-52, 54, 56-58, 60, 62-66, 68 all ended this way or lost
their final step to it.

What the pattern ruled out, by observation:

- Not task complexity: it happened on a three-line `Justfile` edit.
- Not command count: it happened on the second command.
- Not insufficient self-instruction: a rule written in one round was violated in the next.

What reduced it: **zero prose between tool calls**, one action per command, whole-file writes
via a single heredoc instead of repeated small edits. Interposing even one sentence of
judgement or forward-looking intent was the reliable trigger.

## 5. Checklist for a future reviewer

1. **Ask whether an uncovered path is unreachable or merely untested.** The repo's own
   coverage notes already separate the two; re-read them before "fixing" a low number.
2. **State which marker set produced a coverage number.** The CPU-clean set excludes
   e2e/heavy/gpu by design.
3. **For every test you write, design the mutation first.** If you cannot name the edit that
   should turn it red, the test is not finished.
4. **Check the twins.** A pattern repeated in N files is a defect repeated N times; the shift
   factorization lived in five.
5. **Audit the gates, not only the code.** `mkdocs --strict`'s INFO/WARNING distinction and
   the xdist collection contract were both gate defects, and both were invisible to the test
   suite.
6. **When a guard has an allowlist, read each entry.** `padding_idx` sat in a "per-forward
   convention" list beside a genuinely per-forward argument, and that placement is what hid
   it.
7. **Suspect your own measurement before the product** — four times in this series the
   apparent defect was a wrong reference calculation, a wrong expected exception, a wrong
   header name, or a wrong class name.

## 6. Audited and found clean

- All 32 recorded regression guards fire (`just verify-guards`).
- `just determinism`: two full CPU-gate runs, 5333 cases, **identical outcomes**.
- `wheel-check`: the built wheel installs into a clean venv, 15 subpackages import, the
  registries populate.
- `test-heavy` (89 passed / 16 skipped) and `test-e2e` (59 passed / 5 skipped) green; every
  skip is a multi-GPU VRAM gate on a host whose cards hold 2.2 GiB.
- `test-gpu` 38 passed / 30 skipped, all skips the same gate.

## 7. Remaining known gaps (environment, not code)

| Item | Why it cannot be closed here |
| --- | --- |
| `training/distributed/*` coverage (8–24%) | needs a multi-GPU runner; the tests exist and are gated on free VRAM |
| `.to("cpu")` snapshot assertions in DPO/GRPO reference tests | cannot be mutation-verified on a CPU-only host — the tensors are already on CPU |
| `just test-parallel -n 8` | collects and runs now, but 8 concurrent CUDA contexts still contend on this host; `-n 2` is verified green |
| Performance regression gate | median run-to-run spread measured at 26.5% on this host — too noisy to gate on |
