# Non-finite Guard Retrospective — 2026-12-07 (second series)

**Date**: 2026-12-07
**Repo state at review**: branch `main`, 73 commits past `cdadda9a`
**Gate baseline at end**: `test-fast` 5467 passed / 7 skipped / 1 xfailed; `test-heavy` 78 passed / 16 skipped; `test-gpu` 8 passed / 30 skipped; `test-e2e` 54 passed / 5 skipped; `check`, `docs`, `wheel-check` green; `just verify-guards` reports all 38 guards fire. (Every figure is PASSED, not the junit `tests` total, which includes skips — mixing the two is how the earlier draft of this line reported `test-gpu` as 38 and `test-e2e` as 59.)

> **Status**: snapshot retrospective. This document records *what was found and how it was found*,
> not current state. Do not edit after-the-fact; write a new audit instead.

---

## 1. What this document adds

The [first retrospective](2026-12-07-continuous-iteration-retrospective.md) covers commits 1-34:
coverage-guided gap finding, the six defects it produced, and the auditor's own failure modes.

This one covers commits 35-73, a stretch that began as more of the same — closing test gaps
in `RewardTask`, `LanguageModelTask`, DPO and GRPO — and then found **one class of defect in
eight places**. That is the part worth recording: the class, how it was found, and why the
first six fixes did not make the seventh unnecessary.

Commit mix over the whole series: **16 fixes, 37 test-only commits, 18 docs, 2 build**.

## 2. The defect class: no comparison with NaN is true

Every float guard in the sampler was written as a comparison against a constant:

```python
if temperature <= 0:
    raise ...
if top_p is not None and top_p <= 0:
    raise ...
if frequency_penalty == 0.0:
    return logits
if not logit_bias:
    return logits
```

`nan <= 0`, `nan == 0.0` and `nan != 1.0` are False, True, True respectively — the first two
mean a NaN argument **passed the guard**, and the third means it took a branch meant for a
different value. The consequence was never "an error, somewhere else"; measured, it was one of
three things, and two are silent.

### 2.1 Six places in `generation/sampling.py`

| Argument | Measured consequence |
| --- | --- |
| `temperature=nan` | died in `torch.multinomial` with "probability tensor contains either `inf`, `nan` or element < 0" — a message naming neither temperature nor sampling |
| `temperature=inf` | logits divided to 0, distribution became uniform, an arbitrary token was returned **with no error at all** |
| `top_p=nan` | left all 100 of 100 tokens reachable, identical to `top_p=1.0` — nucleus sampling was requested and silently not applied |
| `repetition_penalty=nan` | 3 of 20 logits became NaN |
| `frequency_penalty=nan` | 3 of 20 logits became NaN |
| `presence_penalty=nan` | 3 of 20 logits became NaN |
| `logit_bias={k: inf}` | non-finite logit; nothing downstream can repair it |

### 2.2 The fused path is the one that mattered

The four standalone helpers are what tests and direct callers reach. **Every decode loop** —
eager, speculative and continuous batching — instead calls `apply_penalties`, a fused
single-pass version that clones the logits once instead of four times for speed.

It carried **none** of the checks. Guarding the helpers alone was decorative: it fixed what
the tests call and not what production calls. Measured after the helper guards landed, all four
arguments still reached the logits through this path.

This is the single most useful finding of the series. The refactor that created the fused path
was a pure performance change, correctly documented as semantically identical — and it was,
for every valid input. It is exactly the case where "identical on valid input" is not enough,
because the guard being duplicated was the only thing that defined valid.

### 2.3 Two more outside the sampler

The pattern is not specific to sampling, so the search widened to every `if value <= 0`-style
check on a float parameter:

- `DistillationLoss(temperature=nan)` returned a **NaN loss**. A training step built on it then
  accumulates NaN gradients, pointing nowhere near the temperature.
- `ZeroStage2Optimizer.clip_gradients_globally(max_norm=nan)` skipped the documented `<= 0`
  "no clip" return (because `nan <= 0` is False) *and* then failed `scale < 1.0` for the same
  reason — so gradients came back **unclipped while the caller believed clipping was on**.
  Measured: `max_norm=1e-8` clips, `max_norm=nan` does not.

### 2.4 Two that were already correct

Worth recording so a future reader does not "fix" them:

- `DistillationLoss.alpha`: `if not 0.0 <= alpha <= 1.0` — a **chained** comparison. `0.0 <= nan`
  is False, the chain short-circuits to False, `not False` is True, and it rejects. Tests now pin
  this, because rewriting it as two separate comparisons (`alpha >= 0.0 and alpha <= 1.0`) would
  reopen the hole.
- `SmoothQuantConfig.alpha`: same chained form, same correctness.

The distinction is mechanical: **`if value <= 0` catches NaN by accident at best; `if not
(lower <= value <= upper)` rejects it by construction.**

## 3. How it was found

### 3.1 The first one came from reading, not scanning

`temperature=nan` was noticed while reading `sample_next_token` for an unrelated reason — the
two branches `temperature == 0` (greedy) and `temperature < 0` (refuse) sit next to each other,
and the gap between them is visible once you know NaN compares False to both.

### 3.2 Each subsequent one came from asking "where else is this shape?"

After the third fix the pattern was clear enough to search for directly:

```
rg -n "if .*(<=?|>=?) *-?[0-9.]+:" src/llm/ --glob '*.py'
```

filtered against `isfinite|isnan|len(|size|shape|numel` to drop the non-float comparisons. That
surfaced the two training-side cases in one pass.

### 3.3 And one came from NOT stopping at the helpers

The fused path was found by asking a different question after the helper guards were already
green: *which function does the decode loop actually call?* The answer was not the one that had
just been fixed.

**A fix is not finished when the test goes green. It is finished when the production call path
is confirmed to go through the code that was changed.**

## 4. The rest of the series

The non-finite class accounts for 8 of the 16 fixes. The others, briefly:

- **`compile_mode` accepted any string.** The field was a bare `str` whose description named
  three of the five modes torch accepts; `ServingConfig(compile_mode="bogus-mode")` was accepted
  and failed later inside `torch.compile` with PyTorch's own list. It is now a `Literal` over all
  five, verified against this environment, with a test that derives the set from torch's own
  error text so a torch upgrade cannot leave the two silently disagreeing.
- **Three stale claims in docs and comments.** `docs/` listed three compile modes; a comment
  above `compile_model` still said CPU serving was skipped (CPU has compiled since the refusal
  was removed and measured); the CLI docstring said `reload` was "intentionally disabled" while
  the code made it an env-var opt-in.
- **`LLM_SERVING_RELOAD` decided whether uvicorn ran its file-watcher and had no test.** The
  predicate lived inline in `main()`, reachable only by starting a server. Extracted to
  `_reload_enabled()` (no behaviour change) and covered, including the near-miss spellings
  (`off`, `enabled`) that a caller might type meaning the opposite.
- **A gate missing from `AGENTS.md` was a gate nobody ran.** Five were missing, and the cost was
  measurable: four rounds recorded a new regression guard while `verify-guards` was absent from
  the list an agent reads, and every round hand-ran each gate because `preflight` was not listed
  either. `tests/test_justfile_recipes.py` now fails when a gate recipe is absent.

## 5. Verification infrastructure

`scripts/verify_guards.py` grew from 27 to **38** recorded guards, each a (fix, mutation, test)
triple that is re-checked by reverting the source. `just verify-guards` runs them all; the
recipe now passes `--only <name>` through for iterating on a single fix.

Three additions make the list self-maintaining:

1. A guard naming a renamed or deleted test file fails the normal suite, not only the full run.
2. Every `test-*` recipe must be classified as a gate or an explicitly-named exemption, so a new
   one cannot sit outside the check.
3. The recipe table in `docs/development/test-architecture.md` is compared against the `-m`
   expressions read out of the Justfile, because they are not guessable from the names:
   `-m gpu` collects 4 tests while `just test-gpu` runs 38.

## 6. Failures of this stretch

Recorded because they cost more time than any product defect.

- **Guarding the helpers and calling it done** (§2.2). The most expensive one: the fix was real,
  tested and mutation-verified, and did not protect production.
- **Assuming a method's class.** `clip_gradients_globally` belongs to `ZeroStage2Optimizer`, not
  `ZeroOptimizer`; two attempts failed before the class boundary was checked.
- **Asserting an assumption instead of measuring it**, again: `build_optimizer_for([])` was
  expected to raise and returns a valid optimizer with zero parameters; `temperature: null` was
  used in a YAML test for a field that cannot be null.
- **Matching a documented list by substring.** The check for "is this recipe listed in
  `AGENTS.md`" went through three versions — `\`just <name>\`` (3 false positives, because the
  table groups related commands and only the first carries the prefix), `` \`<name>\` `` (13, because
  the name is not wrapped separately), and finally whole-token extraction from every backticked
  span. **Parse the structure, then match semantically**; do not guess the string form.
- **A comment-only mutation** that left the anchor matching, and one restore that ran before the
  measurement.

## 7. Checklist additions

The [first retrospective's checklist](2026-12-07-continuous-iteration-retrospective.md#5-checklist-for-a-future-reviewer)
still applies. Three items belong beside it:

1. **A performance refactor that duplicates a guard is a place to look.** "Semantically identical"
   is a claim about valid input; the copy is also where the definition of valid lives, and it can
   be dropped silently.
2. **After fixing something, name the function production actually calls.** A green test proves
   the fixed code works, not that the fixed code runs.
3. **When a guard is a comparison against a constant, check the NaN case explicitly.** `value <= 0`
   and `value == 0.0` both admit NaN. Chained comparisons (`not (lower <= value <= upper)`) reject
   it without extra work — prefer them, and pin the behaviour with a test so a rewrite does not
   reopen the hole.

## 8. Audited and found clean

- All 38 recorded guards fire (`just verify-guards`).
- `preflight` runs its six gates in order: `check`, `docs`, `test-fast`, `test-gpu` (38 passed /
  30 skipped), `test-heavy` (78 passed / 16 skipped), `test-e2e` (54 passed / 5 skipped).
- Every skip in the GPU and heavy suites is a `need N free GPUs` gate on a host whose cards hold
  2.2 GiB — the gates doing their job, not failures.
- `wheel-check` installs the built wheel into a clean venv and runs the CLI and registries.

## 9. Remaining known gaps

| Item | Why it cannot be closed here |
| --- | --- |
| `training/distributed/*` coverage | needs a multi-GPU runner; the tests exist and are gated on free VRAM |
| `.to("cpu")` assertions in the DPO/GRPO reference tests | cannot be mutation-verified on a CPU-only host — the tensors are already on CPU |
| `just test-parallel -n 8` | collects and runs now, but 8 concurrent CUDA contexts still contend on this host; `-n 2` is verified green |
| Performance regression gate | median run-to-run spread measured at 26.5% on this host — too noisy to gate on |
