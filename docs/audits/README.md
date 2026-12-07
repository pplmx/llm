# Audit and retrospective archive

This directory holds dated audits of the `llm` repository: technical reviews, defect-hunt
retrospectives, and iteration series summaries.

**These are snapshots, not instructions.** Each one records the repository as it was on its
date — findings, measurements, and the methods used to reach them. None is updated after the
fact. If you want to record a new audit, write a new file; do not edit an existing one. This
is the same rule the two retrospectives state in their own status lines, and the reason is
practical: a snapshot that gets edited loses the ability to show what changed between reviews.

For the gates and test architecture a contributor should follow today, read
[`docs/development/test-architecture.md`](../development/test-architecture.md) instead. That
is live guidance; this directory is history.

## The audits, newest first

| Date | Document | Scope | Still useful for |
| --- | --- | --- | --- |
| 2026-12-07 | [Non-finite guards retrospective](2026-12-07-nonfinite-guards-retrospective.md) | 73 commits: one defect class in eight places, plus the tooling that keeps 38 guards honest | Why a performance refactor that duplicates a guard is worth auditing; the difference between "the test passes" and "production calls this code"; NaN against a constant comparison |
| 2026-12-07 | [Continuous iteration retrospective](2026-12-07-continuous-iteration-retrospective.md) | 34 commits over ~68 rounds: 6 user-visible defects fixed, 12 modules' tests closed out, 3 tooling mechanisms hardened | Coverage-guided gap finding; mutation testing as a test of the test; **the auditor's own failure modes** (fake-passing tests, invalid mutations, wrong assumptions, degenerate output loops) |
| 2026-11-19 | [Defect hunt retrospective](2026-11-19-defect-hunt-retrospective.md) | ~140 rounds of deliberate defect hunting; 163 commits | The detection techniques that paid off (external oracles, mutation testing, sibling scanning, source-level assertions) and a nine-item checklist for a reviewer |
| 2026-07-12 | [Technical due diligence](2026-07-12-technical-due-diligence.md) | Whole-repository review at v0.0.5: 115 source files, 509 tests | The original positioning and risk assessment. Its Tier 1 items became GitHub issues under the `audit-2026-07` label; Tier 2/3 items were folded into [ROADMAP.md](https://github.com/pplmx/llm/blob/main/ROADMAP.md) |

## Reading them together

The three are a progression rather than three opinions:

- **2026-07** judged the project from outside (architecture, operations, bus factor).
- **2026-11** hunted defects and recorded *how* each was found, concluding that
  self-consistent tests structurally cannot catch the classes that matter.
- **2026-12** picked up that conclusion and ran on it: the productive method became
  measuring coverage and asking whether an uncovered path is genuinely unreachable, with
  mutation testing used to prove each new guard actually fires.
- **2026-12 (second series)** found a single defect class in eight places — float guards
  written as comparisons against a constant, which no NaN can fail — and, more usefully,
  that fixing the four functions the tests call did not fix the fused function production
  calls.

Read the newest one first if you are about to audit this codebase; its §3 lists the
techniques that produced nothing, so you do not have to rediscover them.

## Contents

- `2026-07-12-tickets/` — the individual GitHub-issue write-ups produced by the due
  diligence. Kept for provenance; the issues themselves live on the tracker.
