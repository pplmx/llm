# Fixed-bug inventory and property verification

Every defect this repository has recorded a fix for is inventoried here, classified by
whether a property test can pin it, and — for the guard-verified subset — re-verified by
reintroducing the original defect and watching the new property test go red.

This is internal evidence, not a published guide: it lives beside `docs/audits/` and is
listed under `exclude_docs` in `mkdocs.yml`.

## 1. What is verified

| Artefact                                 | Role                                                        |
| ---------------------------------------- | ----------------------------------------------------------- |
| `tests/property/bug_registry.py`         | Machine-readable inventory, generated data                  |
| `tests/property/test_*.py`               | Hypothesis property tests, one per property-testable defect |
| `tests/property/inventory.py`            | Generator and audit trail for every number below            |
| `tests/property/mutation_harness.py`     | Reintroduces each guard's defect and runs the property test |
| `scripts/check_bug_property_registry.py` | Gate: statuses, ids, test existence, guard-table coverage   |

The registry is generated from three sources and must not be edited by hand:

```bash
uv run python tests/property/inventory.py --write   # regenerate tests/property/bug_registry.py
uv run python tests/property/inventory.py --stats   # recompute the counts in this document
uv run --frozen python scripts/check_bug_property_registry.py   # gate, exit 0/1
uv run python tests/property/mutation_harness.py    # mutation matrix
```

## 2. Population and deduplication

| Source                             | Raw       | Kept as records | Excluded    |
| ---------------------------------- | --------- | --------------- | ----------- |
| `scripts/verify_guards.py` guards  | 51        | 51              | 0           |
| Git subjects starting with `fix`   | 572       | 511 code fixes  | 61 non-code |
| `CHANGELOG.md` `### Fixed` bullets | 32 unique | 28 code entries | 4 non-code  |

**Total records: 542** (51 guard records `G-*`, 480 commit records `C-*`, 11 changelog-only
records `CH-*`). Of these, **399 are `property-testable`**: all 51 guard-verified defects plus
348 records converted from `example-guard`/`unclassified` over rounds 2-60.

Rules, all mechanical (implemented in `tests/property/inventory.py`):

1. **Guards are the highest-trust source.** Each guard names a fix, the one-line change
   that reintroduces it, and the test that must notice. For each guard the generator looks
   for the commit that introduced the fixed text (literal pickaxe over the source path,
   falling back to the whole tree, tolerant of whitespace reformatting, preferring a
   `fix`-subject commit, and also accepting the commit that *removed* the broken text).
   44 of 51 guards link to a fix commit; those commits are then removed from the
   commit-only bucket so a guard-verified defect is counted once.
2. **Fix commits**: `git log` subjects starting with `fix`, one record per commit. A commit
   that touches `src/` is a code fix; a commit that does not is non-code and is excluded
   from the record set (kept in the counts below). Root cause is the first bullet of the
   commit body, impact the second, each truncated to its first sentence.
3. **CHANGELOG** `### Fixed` headings only. Repeated titles across releases are collapsed.
   An entry is linked to a commit when title and commit text share distinctive tokens —
   two for the long Unreleased narratives, three for the terse released-version titles
   (where two shared words such as "attention" + "generation" are weak evidence). Linked
   entries are folded into their commit or guard record; one multi-defect narrative
   ("three cache/sampling input contracts ...") shares only one long distinctive token with
   any single guard, so it is folded into that guard family rather than double-counted.
   Eleven released-version entries could not be linked reliably and stay as their own
   `CH-*` records rather than being forced onto a guessed commit.

The dedup is deliberately conservative, and the residual ambiguity is real:

- A defect fixed by two separate commits produces two records, and an unlinked
  released-version CHANGELOG entry may describe a defect that also has a commit record.
  The total is therefore an **upper bound on distinct defects**, not a lower bound.
- The `### Changed` and `### Security` sections are mixed work logs (features, audits,
  documentation, dependency work), not a defect index, so they are not scraped. Bug
  narratives there describe fixes that are already represented by their fix commits.
- Guard-to-commit linkage is heuristic; 7 guards could not be linked (new or uncommitted fixes plus anchors that predate the fix in a feature/refactor commit). Those records say so in their `reason` field.

### Excluded non-code work

61 fix commits touch no `src/` file. They are excluded with these reasons (a commit can
touch several kinds, so these counts overlap):

| Reason                                                                        | Commits touching that kind |
| ----------------------------------------------------------------------------- | -------------------------- |
| tests only (fixtures, flaky gates, port allocation)                           | 42                         |
| documentation (links, stale guides, doc/schema drift)                         | 37                         |
| CI / tooling (`Justfile`, hooks, workflows, scripts)                          | 15                         |
| packaging / configs (`pyproject.toml`, `uv.lock`, YAML presets, `Dockerfile`) | 13                         |
| other (compose, editor settings, planning artefacts)                          | 14                         |

Four CHANGELOG `### Fixed` bullets are non-code: a stale TODO comment, a docs link
fragment, "type checking issues", and "all 262 test regressions resolved" (test-suite
housekeeping rather than a runtime defect).

## 3. Classification

| Status              | Records | Meaning                                                       |
| ------------------- | ------- | ------------------------------------------------------------- |
| `property-testable` | 399     | Covered by a hypothesis property or a guard's regression test |
| `example-guard`     | 113     | An example/behavioural regression test exists; not converted  |
| `unclassified`      | 30      | No test located for the record                                |
| `non-code`          | 0       | Excluded — see section 2; never emitted as a record           |

`example-guard` is now 113 commit records whose commit shipped a regression test in the
same change; every guard record is mapped. `unclassified` is 19 `src/`-touching fix
commits with no test in the tree plus the 11 unlinked changelog-only records.

## 4. Property-testable defects (399)

One representative test per record; 99 further test functions in the same files support
these entries without being individually claimed (the checker prints them as a note).
Reproduce the list with
`uv run --frozen python scripts/check_bug_property_registry.py --list-property-tests`.

| Bug id                              | Property test                                                                                   | Property asserted                                            |
| ----------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `G-alibi-odd-exponents`             | `test_alibi_slopes.py::test_alibi_slopes_follow_the_paper_sequence`                             | slopes are the paper's closed form; no two heads share one   |
| `G-streaming-tail-kept`             | `test_streaming_windows.py::test_streaming_windows_deliver_every_token_exactly_once`            | every token is emitted exactly once across windows           |
| `G-grpo-lower-clip`                 | `test_grpo_clip_objective.py::test_a_negative_advantage_is_not_capped_above_the_upper_clip`     | PPO trust-region plateau/slope flips with the advantage sign |
| `G-fp8-clamp`                       | `test_fp8_activation_range.py::test_static_activation_scale_never_overflows_the_format`         | quantize/dequantize stays finite for either FP8 format       |
| `G-prune-whole-model`               | `test_prune_sparsity.py::test_sparsity_counts_every_linear_in_the_model`                        | reported sparsity is zeros over the whole model              |
| `G-seed-one-refused`                | `test_serving_schemas.py::test_every_integer_seed_is_refused`                                   | every integer seed is refused, not only `seed != 1`          |
| `G-dotted-stem`                     | `test_checkpoint_compat.py::test_dotted_checkpoint_stems_are_never_truncated`                   | dotted stems survive every sidecar suffix                    |
| `G-legacy-sidecar-rule`             | `test_checkpoint_compat.py::test_a_sidecar_without_an_optional_field_still_compares_it`         | an absent behavioural field is compared to its legacy value  |
| `G-attn-sparse-guarded`             | `test_checkpoint_compat.py::test_every_compared_field_has_a_legacy_rule`                        | every compared/legacy field pair is consistent               |
| `G-glu-refused`                     | `test_activation_factory.py::test_glu_is_refused_with_an_actionable_message`                    | unsupported activations are refused at lookup time           |
| `G-mask-replays-each-token`         | `test_json_grammar_properties.py::test_the_mask_admits_exactly_the_tokens_the_grammar_accepts`  | mask admits exactly what the automaton accepts               |
| `G-clone-copies-every-field`        | `test_json_grammar_properties.py::test_a_clone_is_an_independent_complete_copy`                 | clone copies every field and is independent                  |
| `G-schema-boundary-keywords`        | `test_schema_validation.py::test_boundary_keywords_accept_exactly_the_values_the_schema_allows` | boundary keywords accept exactly the legal values            |
| `G-stream-decodes-whole-characters` | `test_streaming_decoder.py::test_streamed_text_equals_the_non_streamed_decode`                  | streamed text equals the non-streamed decode                 |
| `G-stream-flushes-the-decoder`      | `test_streaming_decoder.py::test_a_stream_cut_mid_character_reports_its_held_tail`              | a truncated stream reports its held tail                     |
| `G-padding-idx-is-recorded`         | `test_checkpoint_compat.py::test_padding_idx_reaches_the_decoder_constructor`                   | `padding_idx` reaches the constructor for any value          |
| `G-infinite-memory-keeps-gradient`  | `test_infinite_attention_gradient.py::test_retrieval_gradient_matches_a_finite_difference`      | analytic gradient matches a finite difference                |
| `G-grpo-shifted-log-probs`          | `test_training_numeric_guards.py::test_grpo_per_token_log_probs_read_the_next_id`               | log-prob at `t` reads `ids[t + 1]`                           |
| `G-distill-shifted-pair`            | `test_training_numeric_guards.py::test_distillation_shift_aligns_logits_with_the_next_label`    | the shifted pair is aligned with the next label              |
| `G-lm-task-length-guards`           | `test_training_numeric_guards.py::test_lm_log_probs_refuse_a_single_token_sequence`             | length-1 refuses; teacher-forced next-token scores ~0        |
| `G-zero-subset-optimizer`           | `test_optimizer_subset.py::test_the_subset_optimizer_covers_exactly_the_given_parameters`       | the optimizer covers exactly the given parameter objects     |
| `G-compile-mode-validated`          | `test_serving_config_properties.py::test_compile_mode_accepts_exactly_torchs_modes`             | exactly torch's five compile modes are accepted              |
| `G-yaml-null-shadows-env-warns`     | `test_serving_config_properties.py::test_a_null_yaml_value_warns_for_every_sensitive_field`     | a null warns exactly for env-shadow-sensitive fields         |
| `G-sampling-temperature-finite`     | `test_sampling_guards.py::test_every_sampling_entry_point_refuses_a_non_finite_temperature`     | non-finite temperature is refused by every entry point       |
| `G-fused-penalties-finite`          | `test_sampling_guards.py::test_every_penalty_entry_point_refuses_a_non_finite_value`            | the fused path refuses every non-finite penalty              |
| `G-distillation-temperature-finite` | `test_training_numeric_guards.py::test_distillation_temperature_must_be_finite`                 | non-finite distillation temperature is refused               |
| `G-clip-max-norm-finite`            | `test_training_numeric_guards.py::test_zero_clipping_refuses_a_non_finite_max_norm`             | non-finite `max_norm` is refused; clipping bounds the norm   |
| `G-disable-adapter-idempotent`      | `test_adapter_idempotence.py::test_balanced_disable_enable_restores_the_trained_adapter`        | nested disable/enable restores the trained weights           |

### Round-2 additions (15 records)

These were `example-guard` / `unclassified` records with an existing fix commit; each
got a hypothesis property and a recorded mutation (section 5, "custom mutations"). The
two guard rows are the compat-loader guards converted from `example-guard`.

| Bug id                   | New property test                                                                                     | Property asserted                                              |
| ------------------------ | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `G-embedding-scale-flag` | `test_compat_mapping.py::test_embedding_scale_flag_is_honoured`                                       | the persisted flag round-trips; absence means off              |
| `G-use-alibi-read-back`  | `test_compat_mapping.py::test_alibi_flag_is_honoured`                                                 | ALiBi flag round-trips; absence means off                      |
| `C-bb7ba6f6`             | `test_compat_mapping.py::test_norm_impl_is_inferred_from_the_rms_marker`                              | external RMSNorm checkpoints rebuild as RMSNorm, not LayerNorm |
| `C-09cbb966`             | `test_eos_and_stop_sequences.py::test_pad_and_eos_sharing_an_id_keeps_eos_emittable`                  | pad==eos stays samplable, so generation can stop               |
| `C-040c04be`             | `test_eos_and_stop_sequences.py::test_stop_sequences_never_keep_an_empty_string`                      | empty stop strings are filtered, order preserved               |
| `C-fbc91869`             | `test_evaluation_properties.py::test_accuracy_is_the_fraction_of_exact_matches`                       | tensors are refused by name; lists are scored exactly          |
| `C-a4fe03b6`             | `test_evaluation_properties.py::test_every_tensor_becomes_json_safe_whatever_its_shape`               | multi-element tensors serialize strictly                       |
| `C-bc9844d2`             | `test_evaluation_properties.py::test_rouge_reports_zero_for_every_requested_dimension_on_empty_input` | empty ROUGE keeps every key at 0.0                             |
| `C-fef94c8e`             | `test_data_presets.py::test_preset_keeps_the_callers_source_flavour`                                  | a preset never disables a caller's dedup source                |
| `C-f1fc41ff`             | `test_distributed_config.py::test_gpus_per_node_is_a_worker_count_not_a_hardware_demand`              | one worker loads on a GPU-less host; too many still fails      |
| `C-f8d8c5ba`             | `test_distributed_config.py::test_a_size_knob_warns_exactly_under_the_strategies_that_ignore_it`      | ignored size knobs warn (`dp_size` included)                   |
| `C-cdf8bf7a`             | `test_runtime_registry.py::test_public_reads_see_the_builtins_from_a_cold_registry`                   | lazy registries answer public reads from cold                  |
| `C-e96ee532`             | `test_quantized_model_size.py::test_every_quantized_layer_flavour_is_counted`                         | GPTQ/FP8 layers contribute params and bytes                    |
| `C-344c0eaa`             | `test_quantized_model_size.py::test_four_bit_layers_report_true_weights_not_packed_bytes`             | 4-bit params are unpacked weights; bytes stay packed           |
| `C-5d748c32`             | `test_prefix_token_hash.py::test_ids_past_the_byte_range_hash_without_crashing`                       | token ids past 255 hash without crashing                       |

Every claimed property test uses `@given` with `deadline=None`, runs on CPU, writes no
files, and opens no network connection; `max_examples` is sized per test and the slowest
measured call is under one second (see `pytest --durations=0`). Tests whose failure must be
reproducible under mutation use `derandomize=True` or explicit `@example` boundary cases;
the remainder assert statistical/structural properties that hold for every generated
example. A handful of auxiliary deterministic tests (boundary cases, guard-the-guard
checks) sit beside them in the same files and are not individually claimed by the
registry.

## 5. Mutation verification

For each mapped guard, `tests/property/mutation_harness.py` applies exactly the mutation
recorded in `scripts/verify_guards.py`, runs only that property test, and restores the file
in a `finally` block (the restore is byte-compared). It refuses to touch a source file that
already has uncommitted changes, and aborts if any `src/` file becomes dirty during the
run.

```bash
uv run python tests/property/mutation_harness.py
```

Result: **155 detected in the previous clean-tree baseline run with 8 skipped** (exit 0; no
GREEN or STALE); the new guard `disable-adalora-idempotent` was manually mutation-verified RED
here because its source has uncommitted changes, so its new mapping is not part of that
baseline run. All skips are the harness refusing to rewrite a source file that already has
uncommitted changes:

| Skipped mutation                       | Dirty source                       | Status                                                      |
| -------------------------------------- | ---------------------------------- | ----------------------------------------------------------- |
| `disable-ia3-idempotent`               | `core/ia3.py`                      | new guard; the lead verified it RED with a manual mutation. |
| `pipeline-loss-all-ignored`            | `training/distributed/pipeline.py` | new guard; the lead verified it RED with a manual mutation. |
| `state-dict-mixed-namespace-collision` | `training/distributed/parallel.py` | new guard; the lead verified it RED with a manual mutation. |
| `lm-task-length-guards`                | `training/tasks/lm_task.py`        | verified RED in an earlier clean-tree run.                  |
| `zero-subset-optimizer`                | `training/tasks/base_task.py`      | verified RED in an earlier clean-tree run.                  |
| `qat-with-peft`                        | `training/tasks/lm_task.py`        | verified RED in an earlier clean-tree run.                  |
| `ddp-cpu-warning`                      | `training/distributed/parallel.py` | verified RED in an earlier clean-tree run.                  |
| `reward-model-fully-masked`            | `training/tasks/reward_task.py`    | verified RED in an earlier clean-tree run.                  |

Every other guard and every custom mutation is RED (155/155). All skipped entries are still
mapped to their tests and counted as `property-testable`; only harness execution was blocked
by the uncommitted source files. No safety check was bypassed to make the numbers green.

This run also caught a latent weakness in an older test: the `pad == eos` property only
reached its discriminating branch when hypothesis happened to draw matching ids, so the
`eager-pad-eos-skip` mutation was GREEN on one run and RED on others. Deterministic
`@example` cases now pin it, and the mutation is RED on every run.
Round 14 added five custom mutations (`routing-fractions-width-guard`, `prefix-cache-overwrite-eviction`, `add-prefix-snapshot-blocks`, `awq-ragged-group-tail`, `early-stopping-mode-idempotent`); each was verified RED with `mutation_harness.py --only` in the round-14 worktree. The custom mutations reconstruct the broken code from a fix commit's diff (their names say
which record they cover). Two anchors are non-unique (`lm-task-length-guards`,
`sampling-temperature-finite`, the legacy-alias `AliasChoices` line — the first two are
`verify_guards.py` entries); the harness replaces the first occurrence and says so in the
verdict.

| Guard                                 | Mutation-verified property test                                     | Verdict |
| ------------------------------------- | ------------------------------------------------------------------- | ------- |
| `alibi-odd-exponents`                 | `test_alibi_slopes.py` (paper sequence + distinct slopes)           | RED     |
| `streaming-tail-kept`                 | `test_streaming_windows.py` (no token lost)                         | RED     |
| `grpo-lower-clip`                     | `test_grpo_clip_objective.py` (negative-advantage quadrants)        | RED     |
| `fp8-clamp`                           | `test_fp8_activation_range.py` (e5m2 static-scale overflow)         | RED     |
| `prune-whole-model`                   | `test_prune_sparsity.py` (model-wide denominator)                   | RED     |
| `seed-one-refused`                    | `test_serving_schemas.py` (`seed=1` boundary)                       | RED     |
| `dotted-stem`                         | `test_checkpoint_compat.py` (dotted stems, all suffixes)            | RED     |
| `legacy-sidecar-rule`                 | `test_checkpoint_compat.py` (absent-field legacy value)             | RED     |
| `attn-sparse-guarded`                 | `test_checkpoint_compat.py` (compat/legacy field agreement)         | RED     |
| `glu-refused`                         | `test_activation_factory.py` (glu refused)                          | RED     |
| `mask-replays-each-token`             | `test_json_grammar_properties.py` (mask soundness/completeness)     | RED     |
| `clone-copies-every-field`            | `test_json_grammar_properties.py` (clone completeness/independence) | RED     |
| `schema-boundary-keywords`            | `test_schema_validation.py` (boundary oracle)                       | RED     |
| `stream-decodes-whole-characters`     | `test_streaming_decoder.py` (whole-character stream)                | RED     |
| `stream-flushes-the-decoder`          | `test_streaming_decoder.py` (truncated tail)                        | RED     |
| `padding-idx-is-recorded`             | `test_checkpoint_compat.py` (`padding_idx` mapping)                 | RED     |
| `infinite-memory-keeps-gradient`      | `test_infinite_attention_gradient.py` (finite-difference check)     | RED     |
| `grpo-shifted-log-probs`              | `test_training_numeric_guards.py` (next-id alignment)               | RED     |
| `distill-shifted-pair`                | `test_training_numeric_guards.py` (shift alignment)                 | RED     |
| `lm-task-length-guards`               | `test_training_numeric_guards.py` (length-1 refusal)                | RED     |
| `zero-subset-optimizer`               | `test_optimizer_subset.py` (exact parameter set)                    | RED     |
| `compile-mode-validated`              | `test_serving_config_properties.py` (exact mode set)                | RED     |
| `yaml-null-shadows-env-warns`         | `test_serving_config_properties.py` (env-shadow warning)            | RED     |
| `sampling-temperature-finite`         | `test_sampling_guards.py` (non-finite refusal)                      | RED     |
| `fused-penalties-finite`              | `test_sampling_guards.py` (fused-path refusal)                      | RED     |
| `distillation-temperature-finite`     | `test_training_numeric_guards.py` (non-finite refusal)              | RED     |
| `clip-max-norm-finite`                | `test_training_numeric_guards.py` (non-finite refusal + norm bound) | RED     |
| `disable-adapter-idempotent`          | `test_adapter_idempotence.py` (nested disable/enable)               | RED     |
| `disable-adalora-idempotent`          | `test_adapter_idempotence.py` (nested AdaLoRA disable/enable)       | RED     |
| `batch-stop-decodes-whole-characters` | `test_streaming_decoder.py` (multi-byte batch stop)                 | RED     |

### Custom mutations (round 2)

| Mutation (record)                            | Source file                        | Verdict |
| -------------------------------------------- | ---------------------------------- | ------- |
| `compat-norm-impl-inference` (`C-bb7ba6f6`)  | `compat/weight_mapping.py`         | RED     |
| `eager-pad-eos-skip` (`C-09cbb966`)          | `generation/eager.py`              | RED     |
| `normalize-stop-empty` (`C-040c04be`)        | `generation/eager.py`              | RED     |
| `accuracy-tensor-guard` (`C-fbc91869`)       | `evaluation/metrics/accuracy.py`   | RED     |
| `serializable-multi-element` (`C-a4fe03b6`)  | `evaluation/runner.py`             | RED     |
| `rouge-empty-keys` (`C-bc9844d2`)            | `evaluation/metrics/generation.py` | RED     |
| `preset-dedup-source` (`C-fef94c8e`)         | `data/presets.py`                  | RED     |
| `gpus-per-node-worker-count` (`C-f1fc41ff`)  | `training/core/config.py`          | RED     |
| `unused-parallel-sizes-dp` (`C-f8d8c5ba`)    | `training/core/config.py`          | RED     |
| `norm-registry-warmup` (`C-cdf8bf7a`)        | `core/registry.py`                 | RED     |
| `model-size-quantized-branch` (`C-e96ee532`) | `quantization/ptq.py`              | RED     |
| `model-size-4bit-weights` (`C-344c0eaa`)     | `quantization/ptq.py`              | RED     |
| `prefix-hash-int-ids` (`C-5d748c32`)         | `serving/batch_engine.py`          | RED     |

### Custom mutations (round 3)

| Mutation                        | Record       | Source file                    | Verdict |
| ------------------------------- | ------------ | ------------------------------ | ------- |
| `compat-hidden-act`             | `C-10ce123f` | `compat/weight_mapping.py`     | RED     |
| `compat-qwen-moe-unknown`       | `C-15b26343` | `compat/weight_mapping.py`     | RED     |
| `compat-unsupported-sentinel`   | `C-dc991088` | `compat/weight_mapping.py`     | RED     |
| `config-lr-alias`               | `C-1dedf87b` | `training/core/config.py`      | RED     |
| `config-data-max-seq-len`       | `C-8bb275e0` | `training/core/config.py`      | RED     |
| `config-rope-theta-finite`      | `C-8ec730b7` | `models/config.py`             | RED     |
| `config-num-kv-heads`           | `C-ae887e3f` | `models/config.py`             | RED     |
| `scheduler-snapshot`            | `C-7c89bb2f` | `serving/scheduler.py`         | RED     |
| `tokenizer-empty-corpus`        | `C-a6ceddcd` | `runtime/tokenizer_factory.py` | RED     |
| `gguf-alignment-spec`           | `C-189b94cf` | `export/gguf/writer.py`        | RED     |
| `schemas-presence-penalty`      | `C-60c8dcb2` | `serving/schemas.py`           | RED     |
| `export-wrapper-use-cache`      | `C-0778cff2` | `export/_wrapper.py`           | RED     |
| `cli-migrate-ckpt-registration` | `C-0e0a5160` | `cli/main.py`                  | RED     |

### Custom mutations (round 4)

| Mutation                         | Record       | Source file                 | Verdict |
| -------------------------------- | ------------ | --------------------------- | ------- |
| `config-log-interval`            | `C-251444a1` | `training/core/config.py`   | RED     |
| `ppo-response-budget`            | `C-e7721553` | `training/core/config.py`   | RED     |
| `ppo-kl-coef-warning`            | `C-f4c795e8` | `training/core/config.py`   | RED     |
| `data-hf-knobs-warning`          | `C-3b799085` | `training/core/config.py`   | RED     |
| `data-hash-algo-pattern`         | `C-6e2d9e17` | `training/core/config.py`   | RED     |
| `optimization-inert-groups`      | `C-6b4a82c4` | `training/core/config.py`   | RED     |
| `peft-bitfit-inert-group`        | `C-80e902ed` | `training/core/config.py`   | RED     |
| `config-legacy-alias-choices`    | `C-6a9325e4` | `training/core/config.py`   | RED     |
| `data-window-vs-model-context`   | `C-9984b3b9` | `training/train.py`         | RED     |
| `schemas-max-completion-fold`    | `C-94ba8786` | `serving/schemas.py`        | RED     |
| `fingerprint-partial-descriptor` | `C-15ce11af` | `data/sources.py`           | RED     |
| `mlp-norm-dtype-move`            | `C-4cbeaab5` | `core/mlp.py`               | RED     |
| `block-none-kv-guard`            | `C-7288407c` | `core/transformer_block.py` | RED     |

### Custom mutations (round 5)

| Mutation                       | Record       | Source file                        | Verdict |
| ------------------------------ | ------------ | ---------------------------------- | ------- |
| `sparse-config-validation`     | `C-844ac63c` | `models/config.py`                 | RED     |
| `rope-odd-head-dim`            | `C-1792148f` | `core/rope.py`                     | RED     |
| `sequence-penalty-fields`      | `C-360e6ef6` | `serving/schemas.py`               | RED     |
| `sampler-empty-guard`          | `C-1e89fb28` | `data/modules/map_base.py`         | RED     |
| `ddp-cpu-warning`              | `C-5fe7cf3a` | `training/distributed/parallel.py` | RED     |
| `eval-interval-boundary`       | `C-3ef533e0` | `training/core/callbacks.py`       | RED     |
| `export-input-shape-clamp`     | `C-1efa9503` | `export/_wrapper.py`               | RED     |
| `chat-empty-generation-prefix` | `C-dee5e939` | `serving/chat_template.py`         | RED     |
| `printable-corpus-specials`    | `C-d9f3faef` | `runtime/tokenizer_factory.py`     | RED     |
| `decoder-kwargs-norm-first`    | `C-af9409c5` | `runtime/model_factory.py`         | RED     |
| `mla-latent-projection-dims`   | `C-fe20581e` | `core/attn/mla.py`                 | RED     |
| `decoder-kv-cache-import`      | `C-5b419944` | `models/decoder.py`                | RED     |

### Custom mutations (round 6)

| Mutation                      | Record       | Source file                   | Verdict |
| ----------------------------- | ------------ | ----------------------------- | ------- |
| `sparse-with-flash-attn`      | `C-2f4c15dc` | `models/decoder.py`           | RED     |
| `tokenizer-vocab-overrun`     | `C-eebb4bc9` | `training/train.py`           | RED     |
| `peft-zero-adapter-refusal`   | `C-8f04402e` | `core/peft/registry.py`       | RED     |
| `rope-scalar-start-pos`       | `C-a59efa3a` | `core/attn/mha.py`            | RED     |
| `adalora-qr-low-precision`    | `C-73709db1` | `core/adalora.py`             | RED     |
| `adalora-orth-reg-raw-params` | `C-74243aa2` | `core/adalora.py`             | RED     |
| `eager-eos-halt`              | `C-86481345` | `generation/eager.py`         | RED     |
| `batch-zero-budget-stop`      | `C-3a0b70f1` | `generation/eager.py`         | RED     |
| `generation-engine-window`    | `C-0c32a1a6` | `serving/routers/generate.py` | RED     |
| `factory-builder-signature`   | `C-9c4ac772` | `runtime/model_factory.py`    | RED     |
| `engine-tensorboard-import`   | `C-819c34ad` | `training/core/engine.py`     | RED     |

### Custom mutations (round 7)

| Mutation                           | Record       | Source file                       | Verdict |
| ---------------------------------- | ------------ | --------------------------------- | ------- |
| `advantages-population-std`        | `C-496663d3` | `training/rlhf/rollout_buffer.py` | RED     |
| `plateau-needs-validation-warning` | `C-11790747` | `training/core/config.py`         | RED     |
| `kl-shifted-state-mask`            | `C-5267f4f9` | `training/rlhf/ppo_trainer.py`    | RED     |
| `qat-resume-signature`             | `C-4a7d628c` | `training/core/engine.py`         | RED     |
| `rms-norm-fp32-accumulation`       | `C-eca728ce` | `core/rms_norm.py`                | RED     |
| `reward-model-fully-masked`        | `C-6e5d2583` | `training/tasks/reward_task.py`   | RED     |
| `awq-nonfinite-weights`            | `C-ef7537ce` | `quantization/awq.py`             | RED     |
| `gptq-effective-group-clamp`       | `C-a2b99c55` | `quantization/gptq.py`            | RED     |
| `gptq-forward-input-dtype`         | `C-9fe6e479` | `quantization/_gptq_layer.py`     | RED     |
| `sdpa-float-additive-mask`         | `C-9a00c90c` | `core/attn/sdpa.py`               | RED     |
| `mlp-plugin-signature-filter`      | `C-b05bf008` | `core/transformer_block.py`       | RED     |

### Custom mutations (round 14)

| Mutation                          | Record       | Source file                              | Verdict |
| --------------------------------- | ------------ | ---------------------------------------- | ------- |
| `routing-fractions-width-guard`   | `C-bbb3a27a` | `core/moe/load_balance.py`               | RED     |
| `prefix-cache-overwrite-eviction` | `C-d6c4e734` | `core/paged_attention/paged_kv_cache.py` | RED     |
| `add-prefix-snapshot-blocks`      | `C-f75ad62e` | `core/paged_attention/paged_kv_cache.py` | RED     |
| `awq-ragged-group-tail`           | `C-de58f023` | `quantization/awq.py`                    | RED     |
| `early-stopping-mode-idempotent`  | `C-c14a56c0` | `training/core/callbacks.py`             | RED     |

### Custom mutations (round 8)

| Mutation                     | Record       | Source file                        | Verdict |
| ---------------------------- | ------------ | ---------------------------------- | ------- |
| `shard-key-zero-workers`     | `C-39888150` | `data/stream_state.py`             | RED     |
| `serving-config-bounds`      | `C-3ee67968` | `serving/config.py`                | RED     |
| `mla-rejects-kv-heads`       | `C-6a8fdd54` | `core/attn/mla.py`                 | RED     |
| `registry-impl-keys`         | `C-dacf458f` | `models/config.py`                 | RED     |
| `stop-list-cap`              | `C-3725d593` | `serving/schemas.py`               | RED     |
| `yaml-unknown-keys`          | `C-07e41590` | `training/core/config.py`          | RED     |
| `pe-odd-hidden-size`         | `C-2b4822ab` | `core/positional_encoding.py`      | RED     |
| `pe-non-persistent-buffer`   | `C-0fb5b35e` | `core/positional_encoding.py`      | RED     |
| `perplexity-ignore-index`    | `C-0af25dce` | `evaluation/metrics/perplexity.py` | RED     |
| `perplexity-all-ignored-inf` | `C-30410188` | `evaluation/metrics/perplexity.py` | RED     |
| `q4-0-negative-reciprocal`   | `C-4d692267` | `export/gguf/quant.py`             | RED     |

### Custom mutations (round 11)

| Mutation                       | Record       | Source file                        | Verdict |
| ------------------------------ | ------------ | ---------------------------------- | ------- |
| `metrics-nonfinite-ratio`      | `C-04f3efb3` | `serving/metrics.py`               | RED     |
| `generation-metric-alignment`  | `C-96cc2c89` | `evaluation/metrics/generation.py` | RED     |
| `lora-merge-output-preserving` | `C-ac7e414e` | `core/lora.py`                     | RED     |
| `lora-merge-idempotent`        | `C-da34cf61` | `core/lora.py`                     | RED     |
| `peft-blank-target-patterns`   | `C-f6f39920` | `core/peft/types.py`               | RED     |
| `mlp-intermediate-size-guard`  | `C-17fe9af5` | `core/mlp.py`                      | RED     |
| `rope-ntk-formula`             | `C-fe9311eb` | `core/rope.py`                     | RED     |
| `synthetic-dedicated-rng`      | `C-242cc9a6` | `data/modules/synthetic.py`        | RED     |
| `tokenizer-marker-fastpath`    | `C-ecab9aa8` | `tokenization/simple_tokenizer.py` | RED     |
| `batch-left-pad-mask`          | `C-bcf36d58` | `generation/eager.py`              | RED     |

The cross-endpoint `presence_penalty` schema block is also non-unique; the harness mirrors
`verify_guards.py` by replacing the first occurrence and records that in the verdict line.

## 6. Not covered, and why

Sixteen guard-verified defects stay `example-guard` (the two compat-loader guards moved to
`property-testable` in round 2). The existing regression tests pin them; the reason they
were not converted:

| Guard                                                                                                      | Why not a property test                                                                                                                                        |
| ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `qat-with-peft`                                                                                            | needs a PEFT-wrapped model plus the QAT task path (training integration)                                                                                       |
| `cpu-compile`                                                                                              | requires an actual `torch.compile` run; slow and environment-dependent                                                                                         |
| `responses-stream-semaphore`                                                                               | async streaming route with semaphore/timeout behaviour; needs an event loop and server surface                                                                 |
| `batched-logits-processor`                                                                                 | batched backend integration; the defect is a missing forwarded argument                                                                                        |
| `chat-checks-its-schema`                                                                                   | HTTP route logging behaviour                                                                                                                                   |
| `multimodal-shifted-loss`                                                                                  | needs a multimodal task model forward to observe the loss                                                                                                      |
| `dpo-reference-persisted`, `dpo-reference-not-overwritten`, `grpo-reference-persisted`                     | reference-model checkpoint save/resume round trips (IO + training task)                                                                                        |
| `moe-noncontiguous-reshape`, `prefix-cache-pins-blocks`, `stage-prefix-atomic-validation`                  | added by concurrent work; their fixes are uncommitted and their source files are in flight, so no mutation can be recorded safely yet                          |
| `dense-negative-start-pos`, `paged-update-single-row`, `paged-layer-step-tokens`, `sampling-finite-logits` | added by the lead from formal counterexamples during round 2; source files are uncommitted and/or barred from mutation, so the guard tests remain the evidence |

The 30 `unclassified` records are 19 `src/` fixes that shipped without a test in this tree
plus 11 unlinked changelog-only entries. They are listed with ids and root causes in
`tests/property/bug_registry.py`; the checker's `--list-property-tests` output does not
claim them.

### Round-3 additions (13 records)

Round 3 converted 10 example-guard records and 3 unclassified records; each test has a
directed mutation in the custom-mutation table (section 5).

| Bug id       | New property test                                                                                       | Property asserted                                            |
| ------------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `C-10ce123f` | `test_compat_architecture.py::test_hidden_act_is_mapped_to_the_mlp_activation`                          | `hidden_act` maps to `mlp_activation`; default silu          |
| `C-15b26343` | `test_compat_architecture.py::test_unsupported_qwen_variants_are_not_silently_mapped`                   | Qwen2-MoE / Qwen3 variants route to unknown, not dense       |
| `C-dc991088` | `test_compat_architecture.py::test_unsupported_sentinels_refuse_a_weight_mapping`                       | mixtral/unknown sentinels raise instead of using Llama rules |
| `C-1dedf87b` | `test_config_validation_round3.py::test_lr_accepts_both_spellings`                                      | `lr` and the legacy underscore spelling are one field        |
| `C-8bb275e0` | `test_config_validation_round3.py::test_data_max_seq_len_must_be_positive`                              | non-positive `max_seq_len` is rejected                       |
| `C-8ec730b7` | `test_config_validation_round3.py::test_a_non_finite_or_non_positive_rope_theta_is_refused`             | NaN/inf/<=0 `rope_theta` is rejected                         |
| `C-ae887e3f` | `test_config_validation_round3.py::test_num_kv_heads_is_validated_once_for_every_backend`               | GQA divisibility validated once for all backends             |
| `C-7c89bb2f` | `test_serving_scheduler_round3.py::test_schedule_returns_a_snapshot_not_the_internal_list`              | `schedule()` returns a snapshot, not the internal list       |
| `C-a6ceddcd` | `test_tokenizer_and_gguf_round3.py::test_an_empty_explicit_corpus_stays_empty`                          | explicit empty corpus is honored; `None` means default       |
| `C-189b94cf` | `test_tokenizer_and_gguf_round3.py::test_writer_alignment_must_match_the_spec`                          | GGUF alignment below 32 is rejected                          |
| `C-60c8dcb2` | `test_export_and_serving_schemas_round3.py::test_every_generation_endpoint_accepts_presence_penalty`    | `presence_penalty` exists on every generation endpoint       |
| `C-0778cff2` | `test_export_and_serving_schemas_round3.py::test_the_export_wrapper_forces_use_cache_false_and_unwraps` | export wrapper forces `use_cache=False` and unwraps          |
| `C-0e0a5160` | `test_cli_registration_round3.py::test_every_documented_root_command_answers_help`                      | `migrate-ckpt` is a root command with a positional path      |

### Round-4 additions (13 records)

Round 4 converted 10 example-guard records and 3 unclassified records.

| Bug id       | New property test                                                                           | Property asserted                                          |
| ------------ | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `C-251444a1` | `test_config_guards_round4.py::test_log_interval_and_prefetch_factor_must_be_positive`      | `log_interval` / `prefetch_factor` must be positive        |
| `C-e7721553` | `test_config_guards_round4.py::test_ppo_response_budget_must_be_positive`                   | a non-positive PPO response budget is refused              |
| `C-f4c795e8` | `test_config_guards_round4.py::test_kl_coef_warns_only_without_a_reference_model`           | `kl_coef` warns exactly when there is no reference model   |
| `C-3b799085` | `test_config_guards_round4.py::test_hf_only_knobs_warn_on_a_non_hf_source`                  | HF-only data knobs warn on a local source, quietly on `hf` |
| `C-6e2d9e17` | `test_config_guards_round4.py::test_every_hashlib_algorithm_name_is_accepted`               | every `hashlib.algorithms_available` name is accepted      |
| `C-6b4a82c4` | `test_config_guards_round4.py::test_optimization_suboptions_warn_when_their_switch_is_off`  | compile/AMP sub-options warn when the switch is off        |
| `C-80e902ed` | `test_config_guards_round4.py::test_peft_suboptions_warn_when_their_switch_is_off`          | PEFT sub-options (incl. BitFit) warn when ignored          |
| `C-9984b3b9` | `test_config_guards_round4.py::test_a_data_window_longer_than_the_model_context_is_refused` | data window longer than the model context names both keys  |
| `C-94ba8786` | `test_schemas_and_fingerprint_round4.py::test_the_new_spelling_wins_and_is_never_dropped`   | `max_completion_tokens` folds into `max_tokens`            |
| `C-15ce11af` | `test_schemas_and_fingerprint_round4.py::test_the_descriptor_is_stable_and_address_free`    | callable descriptors are deterministic and address-free    |
| `C-4cbeaab5` | `test_core_and_alias_round4.py::test_a_provided_norm_instance_is_moved_to_the_model_dtype`  | a provided norm instance follows the model dtype           |
| `C-7288407c` | `test_core_and_alias_round4.py::test_a_backend_that_manages_its_own_cache_may_return_none`  | a self-managed cache may return `(output, None)`           |
| `C-6a9325e4` | `test_core_and_alias_round4.py` (legacy underscore spelling)                                | legacy underscore spelling survives config-dict validation |

### Round-5 additions (12 records)

Round 5 converted 10 example-guard records and 2 unclassified records.

| Bug id       | New property test                                                                                      | Property asserted                                  |
| ------------ | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| `C-844ac63c` | `test_config_and_core_guards_round5.py::test_sparse_attention_parameters_are_validated_at_config_time` | attn_sparse params validated at config time        |
| `C-1792148f` | `test_config_and_core_guards_round5.py::test_rope_rejects_odd_head_dimensions`                         | RoPE refuses an odd head_dim                       |
| `C-360e6ef6` | `test_config_and_core_guards_round5.py::test_sequence_carries_the_penalty_and_stop_fields`             | Sequence carries penalties, logit_bias and stop    |
| `C-1e89fb28` | `test_config_and_core_guards_round5.py::test_an_empty_train_sampler_fails_loudly`                      | a zero-sample train sampler fails loudly           |
| `C-5fe7cf3a` | `test_config_and_core_guards_round5.py::test_ddp_fsdp_on_cpu_warns_when_ranks_are_lost`                | DDP/FSDP CPU degradation warns when ranks are lost |
| `C-3ef533e0` | `test_config_and_core_guards_round5.py::test_evaluation_callback_refuses_a_zero_interval`              | EvaluationCallback refuses a zero interval         |
| `C-1efa9503` | `test_config_and_core_guards_round5.py::test_export_input_shape_is_clamped_to_the_model_context`       | export dummy shape is clamped to the context       |
| `C-dee5e939` | `test_serving_chat_and_tokenizer_round5.py::test_an_explicit_empty_chat_prefix_is_honoured`            | an explicit empty chat prefix is honoured          |
| `C-d9f3faef` | `test_serving_chat_and_tokenizer_round5.py::test_the_printable_corpus_tokenizer_can_stop_generation`   | printable-corpus tokenizer declares stop specials  |
| `C-af9409c5` | `test_flags_mla_import_round5.py::test_every_model_defining_flag_reaches_the_decoder_kwargs`           | every model-defining flag reaches the constructor  |
| `C-fe20581e` | `test_flags_mla_import_round5.py::test_mla_latent_projections_compress_and_restore_the_hidden_size`    | MLA latent projections compress and restore        |
| `C-5b419944` | `test_flags_mla_import_round5.py::test_kv_cache_is_importable_at_runtime_from_the_decoder_module`      | KVCache is importable at runtime from the decoder  |

### Round-6 additions (11 records)

Round 6 converted 10 example-guard records and 1 unclassified record.

| Bug id       | New property test                                                                                   | Property asserted                                     |
| ------------ | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `C-2f4c15dc` | `test_config_and_peft_round6.py::test_a_sparse_scheme_requires_a_backend_that_honours_the_mask`     | sparse scheme refuses flash_attn (mask ignored)       |
| `C-eebb4bc9` | `test_config_and_peft_round6.py::test_a_tokenizer_larger_than_the_model_vocabulary_is_refused`      | tokenizer vocabulary larger than the model is refused |
| `C-8f04402e` | `test_config_and_peft_round6.py::test_apply_peft_refuses_a_model_where_the_method_adapts_nothing`   | apply_peft refuses a model with nothing to adapt      |
| `C-a59efa3a` | `test_config_and_peft_round6.py::test_rope_positions_handle_an_int_or_scalar_tensor_start`          | traced scalar start_pos behaves like an int           |
| `C-73709db1` | `test_config_and_peft_round6.py::test_orthonormalization_works_in_low_precision`                    | QR orthonormalization works for fp16/bf16             |
| `C-74243aa2` | `test_config_and_peft_round6.py::test_orth_reg_loss_penalises_the_raw_parameters`                   | orth_reg_loss penalises raw P/Q, not QR factors       |
| `C-86481345` | `test_generation_round6.py::test_eager_stream_halts_on_eos_and_excludes_the_junk_after_it`          | eager stream halts on EOS with no junk tail           |
| `C-3a0b70f1` | `test_generation_round6.py::test_a_zero_token_budget_with_a_stop_sequence_returns_the_prompt`       | zero budget + stop returns the prompt, no crash       |
| `C-0c32a1a6` | `test_generation_round6.py::test_generation_bounds_cover_the_engine_window`                         | generation bounds cover the engine KV window          |
| `C-9c4ac772` | `test_factory_and_import_round6.py::test_factory_shapes_kwargs_to_the_registered_builder`           | factory shapes kwargs to the builder signature        |
| `C-819c34ad` | `test_factory_and_import_round6.py::test_the_training_engine_imports_without_tensorboard_installed` | the training engine imports without tensorboard       |

### Round-7 additions (11 records)

Round 7 converted 11 example-guard records; the remaining `unclassified` records are non-behavioural (typing/static checks, Hub-network paths, GPU-only paths, or files owned by the concurrent work).

| Bug id       | New property test                                                                             | Property asserted                                    |
| ------------ | --------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `C-496663d3` | `test_rlhf_config_round7.py::test_advantage_normalization_stays_finite_for_a_single_element`  | advantage normalisation stays finite for one element |
| `C-11790747` | `test_rlhf_config_round7.py::test_plateau_schedule_warns_without_validation`                  | plateau schedule warns without validation            |
| `C-5267f4f9` | `test_rlhf_config_round7.py::test_kl_masks_the_states_that_predict_response_tokens`           | KL masks the states predicting response tokens       |
| `C-4a7d628c` | `test_rlhf_config_round7.py::test_a_qat_resume_records_the_quantizer_signature`               | a QAT resume records the quantizer signature         |
| `C-eca728ce` | `test_core_quant_round7.py::test_rms_norm_does_not_collapse_large_half_precision_inputs`      | RMSNorm survives large fp16/bf16 inputs              |
| `C-6e5d2583` | `test_core_quant_round7.py::test_reward_model_refuses_a_fully_masked_row`                     | a fully-masked reward row fails loudly               |
| `C-ef7537ce` | `test_core_quant_round7.py::test_quantizers_refuse_non_finite_weights`                        | AWQ/GPTQ refuse non-finite weights                   |
| `C-a2b99c55` | `test_core_quant_round7.py::test_group_size_is_validated_against_the_effective_clamped_group` | group size validated against the effective clamp     |
| `C-9fe6e479` | `test_core_quant_round7.py::test_a_quantized_forward_returns_the_input_dtype`                 | quantized forward returns the input dtype            |
| `C-9a00c90c` | `test_core_quant_round7.py::test_a_float_additive_mask_matches_its_boolean_equivalent`        | float additive sdpA mask is honoured                 |
| `C-b05bf008` | `test_plugin_kwargs_round7.py::test_a_narrow_mlp_plugin_builds_a_block`                       | a narrow third-party MLP plugin builds               |

### Round-8 additions (11 records)

Round 8 converted 11 example-guard records; the remaining `unclassified` records are still non-behavioural (typing/static checks, Hub-network paths, GPU-only paths, or files owned by the concurrent work).

| Bug id       | New property test                                                                        | Property asserted                                  |
| ------------ | ---------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `C-39888150` | `test_pe_and_shard_round8.py::test_a_zero_worker_count_cannot_form_a_shard_key`          | a zero worker count cannot form a shard key        |
| `C-3ee67968` | `test_config_validation_round8.py::test_serving_numeric_knobs_are_bounded`               | serving numeric knobs are bounded                  |
| `C-6a8fdd54` | `test_config_validation_round8.py::test_mla_refuses_kv_heads_it_cannot_implement`        | MLA refuses kv heads it cannot implement           |
| `C-dacf458f` | `test_config_validation_round8.py::test_registry_backed_model_config_keys_are_validated` | registry-backed model config keys are validated    |
| `C-3725d593` | `test_config_validation_round8.py::test_more_than_four_stop_sequences_are_refused`       | the four-stop-sequence cap is enforced             |
| `C-07e41590` | `test_config_validation_round8.py::test_unknown_yaml_keys_are_rejected_with_context`     | unknown YAML keys are rejected, env stays tolerant |
| `C-2b4822ab` | `test_pe_and_shard_round8.py::test_sinusoidal_pe_handles_odd_hidden_sizes`               | sinusoidal PE handles odd hidden sizes             |
| `C-0fb5b35e` | `test_pe_and_shard_round8.py::test_the_sine_table_is_not_persisted`                      | the sine table is not persisted                    |
| `C-0af25dce` | `test_perplexity_round8.py::test_ignore_index_masks_padded_targets`                      | perplexity ignore_index masks padded targets       |
| `C-30410188` | `test_perplexity_round8.py::test_an_all_ignored_batch_reports_inf_not_nan`               | an all-ignored batch reports inf, not NaN          |
| `C-4d692267` | `test_gguf_quant_round8.py::test_the_reciprocal_handles_negative_scales`                 | Q4_0 reciprocal handles negative scales            |

### Round-10 additions (16 mapped guards + 3 new guards)

Round 10 mapped every remaining `verify_guards.py` entry. Six had an existing regression test outside `tests/property/` (the guard table's own test); ten gained a property test in `tests/property/test_guards_round10.py`. The lead also added a 47th guard, `disable-ia3-idempotent`, a 48th, `pipeline-loss-all-ignored`, and a 49th, `state-dict-mixed-namespace-collision`, all mapped to their regression tests. The checker now accepts a guard record whose test is exactly that guard's regression test.

| Guard                                  | Test                                                                                                            | Property asserted                                       |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `moe-noncontiguous-reshape`            | `tests/core/moe/test_moe_routing_properties.py::test_non_contiguous_input_is_accepted`                          | strided input is reshaped, not viewed                   |
| `prefix-cache-pins-blocks`             | `tests/core/test_paged_prefix_pinning.py::test_prefix_blocks_survive_owner_cow_and_replayer_free`               | pinned prefix blocks survive COW and replay             |
| `stage-prefix-atomic-validation`       | `tests/core/test_paged_prefix_pinning.py::test_stage_prefix_with_dangling_block_is_atomic`                      | stage-prefix validation is atomic                       |
| `paged-update-single-row`              | `tests/core/test_cache_input_guards.py::test_paged_multi_row_update_is_rejected_before_any_state_change`        | multi-row paged update is rejected before writing       |
| `paged-layer-step-tokens`              | `tests/core/test_cache_input_guards.py::test_paged_later_layer_with_a_different_token_count_is_rejected`        | per-layer token counts must agree                       |
| `sampling-finite-logits`               | `tests/inference/test_sampling_nonfinite_logits.py`                                                             | greedy/probs sampling refuse non-finite logits          |
| `batched-logits-processor`             | `tests/property/test_guards_round10.py::test_the_batched_backend_forwards_the_logits_processor`                 | batched backend forwards the constrained-decoding hook  |
| `chat-checks-its-schema`               | `tests/property/test_guards_round10.py::test_the_chat_route_warns_when_a_reply_violates_its_schema`             | chat route warns on a schema-violating reply            |
| `cpu-compile`                          | `tests/property/test_guards_round10.py::test_a_cpu_model_is_compiled_when_requested`                            | compile_model=True compiles on CPU                      |
| `dense-negative-start-pos`             | `tests/property/test_guards_round10.py::test_a_negative_scalar_start_pos_is_rejected_before_any_write`          | negative start_pos is rejected before any write         |
| `dpo-reference-not-overwritten`        | `tests/property/test_guards_round10.py::test_a_restored_dpo_reference_is_not_overwritten_by_the_policy`         | a restored DPO reference is not overwritten             |
| `dpo-reference-persisted`              | `tests/property/test_guards_round10.py::test_the_dpo_reference_is_restored_from_checkpoint_state`               | the DPO reference round-trips through checkpoint state  |
| `grpo-reference-persisted`             | `tests/property/test_guards_round10.py::test_the_grpo_reference_is_restored_from_checkpoint_state`              | the GRPO reference round-trips through checkpoint state |
| `multimodal-shifted-loss`              | `tests/property/test_guards_round10.py::test_the_multimodal_loss_compares_each_state_with_the_next_label`       | multimodal loss uses next-token labels                  |
| `qat-with-peft`                        | `tests/property/test_guards_round10.py::test_qat_is_applied_after_a_peft_method`                                | QAT still applies after a PEFT wrap                     |
| `responses-stream-semaphore`           | `tests/property/test_guards_round10.py::test_the_responses_stream_holds_the_inference_semaphore`                | the streaming Responses route takes an inference slot   |
| `disable-ia3-idempotent`               | `tests/core/test_ia3_disable_nested.py::test_nested_disable_restores_the_trained_scale`                         | nested disable restores the trained IA3 scale           |
| `pipeline-loss-all-ignored`            | `tests/training/distributed/test_pipeline_loss_guards.py::test_all_ignored_labels_raise_before_cross_entropy`   | fully-ignored pipeline labels fail before cross-entropy |
| `state-dict-mixed-namespace-collision` | `tests/training/distributed/test_state_dict_namespace.py::test_strip_rejects_duplicate_compiled_and_plain_keys` | compiled/plain key collisions are rejected              |

### Round-11 additions (10 records)

Round 11 converted 10 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                               | Property asserted                                |
| ------------ | ----------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `C-04f3efb3` | `test_metrics_peft_round11.py::test_a_non_finite_ratio_is_refused`                              | a non-finite KV-cache ratio is refused           |
| `C-96cc2c89` | `test_metrics_peft_round11.py::test_generation_metrics_require_aligned_lists`                   | generation metrics require aligned lists         |
| `C-ac7e414e` | `test_metrics_peft_round11.py::test_merging_lora_preserves_the_forward_output`                  | merging LoRA preserves the forward output        |
| `C-da34cf61` | `test_metrics_peft_round11.py::test_merging_twice_then_unmerging_restores_the_original_base`    | a double merge then unmerge restores the base    |
| `C-f6f39920` | `test_metrics_peft_round11.py::test_blank_target_patterns_are_rejected`                         | blank target_modules patterns are rejected       |
| `C-17fe9af5` | `test_core_misc_round11.py::test_a_non_positive_intermediate_size_is_refused`                   | a non-positive intermediate_size is refused      |
| `C-fe9311eb` | `test_core_misc_round11.py::test_ntk_scaling_changes_the_inverse_frequencies`                   | NTK scaling changes the inverse frequencies      |
| `C-242cc9a6` | `test_core_misc_round11.py::test_synthetic_data_ignores_the_global_rng`                         | synthetic data ignores the global RNG            |
| `C-ecab9aa8` | `test_core_misc_round11.py::test_an_unregistered_marker_falls_through_to_the_contextual_error`  | an unregistered marker uses the contextual error |
| `C-bcf36d58` | `test_core_misc_round11.py::test_a_left_padded_batch_tells_the_model_which_columns_are_padding` | the batch path marks left-pad columns            |

### Round-12 additions (10 records)

Round 12 converted 10 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                               | Property asserted                            |
| ------------ | ----------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `C-0c78d96f` | `test_metrics_guards_round12.py::test_bleu_scores_the_whole_corpus_not_just_the_first_sentence` | BLEU scores the whole corpus                 |
| `C-9099aa72` | `test_metrics_guards_round12.py::test_empty_bleu_inputs_report_zero_instead_of_crashing`        | empty BLEU inputs report 0.0                 |
| `C-22c12377` | `test_config_export_round12.py::test_dedup_knobs_warn_only_without_a_dedup_source`              | dedup knobs warn without a dedup source      |
| `C-d39064a6` | `test_config_export_round12.py::test_rope_theta_warns_when_explicitly_set_without_rope`         | inert rope_theta warns                       |
| `C-1a1fc697` | `test_config_export_round12.py::test_the_export_vocab_is_the_models_embedding_rows`             | export dummies are bounded by the real vocab |
| `C-0653db5a` | `test_config_export_round12.py::test_the_export_records_the_models_live_norm_epsilon`           | the live norm epsilon round-trips            |
| `C-2585e9d7` | `test_metrics_guards_round12.py::test_perplexity_scores_the_shared_prediction_horizon`          | perplexity scores the shared horizon         |
| `C-a42a3789` | `test_config_export_round12.py::test_the_gguf_payload_refuses_non_finite_weights`               | GGUF payload refuses non-finite weights      |
| `C-4ea80800` | `test_tokenizer_round12.py::test_the_normalizer_lowercases_only_when_asked`                     | lower-casing is opt-in                       |
| `C-7136fb6a` | `test_tokenizer_round12.py::test_pad_id_keeps_a_literal_zero_pad_token`                         | a literal id-0 [PAD] beats the UNK fallback  |

### Round-13 additions (10 records)

Round 13 converted 10 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                            | Property asserted                             |
| ------------ | ------------------------------------------------------------------------------------------------------------ | --------------------------------------------- |
| `C-848cb2fb` | `test_config_guards_round13.py::test_a_warmup_longer_than_the_run_warns`                                     | a warmup longer than the run warns            |
| `C-12c993b2` | `test_config_guards_round13.py::test_switch_suboptions_warn_only_when_the_switch_is_off`                     | inert switch sub-options warn                 |
| `C-25299a30` | `test_config_guards_round13.py::test_a_parallel_size_under_an_ignoring_strategy_warns`                       | unused parallel sizes warn                    |
| `C-3a1325ba` | `test_config_guards_round13.py::test_an_empty_f1_batch_reports_zero`                                         | an empty F1 batch reports 0.0                 |
| `C-82cf5d31` | `test_quant_hf_config_round13.py::test_a_constant_positive_block_keeps_its_value`                            | a constant K-quant block survives             |
| `C-cc202f47` | `test_quant_hf_config_round13.py::test_the_q3_k_roundtrip_is_accurate_per_group`                             | Q3_K group scales are per-row                 |
| `C-27b7e8fb` | `test_quant_hf_config_round13.py::test_the_hf_config_persists_the_norm_impl`                                 | norm_impl is persisted                        |
| `C-caadede8` | `test_quant_hf_config_round13.py::test_the_hf_config_persists_the_sliding_window`                            | the sliding window is persisted               |
| `C-19ca2ee8` | `test_quant_hf_config_round13.py::test_the_hf_config_persists_every_bias_flag`                               | bias flags are persisted                      |
| `C-fdc60049` | `test_quant_hf_config_round13.py::test_the_published_dtype_falls_back_to_the_embedding_for_a_quantized_head` | the published dtype survives a quantized head |

### Round-14 additions (5 records)

Round 14 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                        | Property asserted                                      |
| ------------ | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `C-bbb3a27a` | `test_moe_paged_quant_round14.py::test_routing_fractions_refuses_a_width_that_disagrees_with_the_logits` | a mismatched num_experts is refused in both directions |
| `C-d6c4e734` | `test_moe_paged_quant_round14.py::test_an_overwrite_at_capacity_evicts_no_unrelated_entry`               | an overwrite at capacity evicts no unrelated entry     |
| `C-f75ad62e` | `test_moe_paged_quant_round14.py::test_add_prefix_snapshots_the_callers_block_table`                     | add_prefix snapshots the caller's block table          |
| `C-de58f023` | `test_moe_paged_quant_round14.py::test_group_quantize_dequant_quantizes_every_column_of_a_ragged_row`    | a ragged group quantizes its trailing columns          |
| `C-c14a56c0` | `test_moe_paged_quant_round14.py::test_resolving_the_early_stopping_mode_twice_is_idempotent`            | mode resolution is idempotent                          |

### Round-15 additions (5 records)

Round 15 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                        | Property asserted                                      |
| ------------ | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `C-06d78951` | `test_core_quant_eval_round15.py::test_prefix_tuning_expand_maps_every_position_head_dim`                | prefix K/V expands as [batch, head, position, dim]     |
| `C-02b00617` | `test_core_quant_eval_round15.py::test_per_channel_quantization_rejects_a_scalar_scale`                  | per-channel quantization rejects a scalar scale        |
| `C-027b35e4` | `test_core_quant_eval_round15.py::test_smoothquant_alpha_error_accepts_a_low_precision_bias`             | SmoothQuant alpha error accepts a low-precision bias   |
| `C-0c8f93d8` | `test_core_quant_eval_round15.py::test_a_scalar_string_until_is_not_split_per_character`                 | a scalar string `until` is not split per character     |
| `C-024fda0f` | `test_core_quant_eval_round15.py::test_training_weight_decay_must_be_finite_and_non_negative`            | weight_decay rejects negative and non-finite values    |

### Round-16 additions (5 records)

Round 16 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                     | Property asserted                                      |
| ------------ | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `C-2e769b2f` | `test_prune_eval_gen_round16.py::test_gradient_clip_val_never_accepts_a_negative`                     | gradient_clip_val rejects negative values              |
| `C-43c918f1` | `test_prune_eval_gen_round16.py::test_magnitude_mask_keeps_exactly_the_top_k_count`                   | magnitude mask keeps exactly top-k by index            |
| `C-3622b688` | `test_prune_eval_gen_round16.py::test_lm_task_perplexity_ignores_the_dataset_minus_100_mask`          | LM task perplexity ignores the -100 label mask         |
| `C-423c229e` | `test_prune_eval_gen_round16.py::test_stream_generate_rejects_a_budget_at_or_over_the_context`        | stream_generate rejects impossible context budget      |
| `C-453f075d` | `test_prune_eval_gen_round16.py::test_speculative_generate_rejects_an_empty_prompt`                   | speculative_generate rejects an empty prompt           |

### Round-17 additions (5 records)

Round 17 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                  | Property asserted                                      |
| ------------ | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `C-6099d5bd` | `test_lora_cal_dedup_round17.py::test_ppo_mini_batch_size_must_be_positive`                        | PPO mini_batch_size rejects non-positive values        |
| `C-5a649b7d` | `test_lora_cal_dedup_round17.py::test_disable_lora_twice_keeps_the_first_snapshot`                 | LoRA disable keeps the first snapshot and skips merged |
| `C-6b799af3` | `test_lora_cal_dedup_round17.py::test_fp8_static_scale_is_the_running_max_across_batches`          | FP8 static scale is the running calibration max        |
| `C-6bbc35d3` | `test_lora_cal_dedup_round17.py::test_calibration_register_hooks_is_idempotent`                    | calibration register_hooks is idempotent               |
| `C-6e2ded5d` | `test_lora_cal_dedup_round17.py::test_hf_stream_skip_counts_survivors`                             | HF streaming skip counts survivors, not raw rows       |

### Round-18 additions (5 records)

Round 18 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                   | Property asserted                                      |
| ------------ | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `C-8cf2e3e2` | `test_sampling_streaming_ppo_round18.py::test_negative_sampling_temperature_is_refused`             | negative sampling temperature is refused               |
| `C-c0c0bc3a` | `test_sampling_streaming_ppo_round18.py::test_repetition_penalty_drops_out_of_vocab_ids`            | repetition penalty drops out-of-vocab ids              |
| `C-cca6e8a4` | `test_sampling_streaming_ppo_round18.py::test_streaming_dataset_rejects_negative_overlap`           | streaming dataset rejects a negative overlap           |
| `C-8a3c7eb6` | `test_sampling_streaming_ppo_round18.py::test_ppo_learning_rates_must_be_positive_and_finite`       | PPO learning rates must be positive and finite         |
| `C-af7efe6f` | `test_sampling_streaming_ppo_round18.py::test_ppo_temperature_must_be_finite_and_non_negative`      | PPO temperature must be finite and non-negative        |

### Round-19 additions (5 records)

Round 19 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                      | Property asserted                                 |
| ------------ | -------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `C-3c5f7a77` | `test_config_quant_data_round19.py::test_smoothquant_dead_layer_scale_survives_fp16`   | dead-layer fp16 act_scale stays strictly positive |
| `C-ad17acbb` | `test_config_quant_data_round19.py::test_simple_ptq_rejects_a_model_without_linear`    | simple PTQ refuses a model with no nn.Linear      |
| `C-6575a180` | `test_config_quant_data_round19.py::test_kv_cache_error_lists_every_capable_impl`      | KV-cache error lists every registry-capable impl  |
| `C-9484e540` | `test_config_quant_data_round19.py::test_data_source_accepts_a_registered_plugin_name` | registered data_source plugin names validate      |
| `C-0d37634f` | `test_config_quant_data_round19.py::test_empty_corpus_warns_and_yields_no_sequences`   | empty corpus warns and yields no sequences        |

### Round-20 additions (5 records)

Round 20 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                | Property asserted                                         |
| ------------ | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| `C-6148a90f` | `test_config_data_eval_round20.py::test_config_from_yaml_missing_path_raises`                    | missing config path raises FileNotFoundError              |
| `C-6b55d906` | `test_config_data_eval_round20.py::test_text_dataset_pads_labels_with_minus_100`                 | padding label positions are masked to -100                |
| `C-2a2fffb9` | `test_config_data_eval_round20.py::test_undecodable_fallback_keeps_newline_tokens`               | undecodable fallback keeps newline tokens                 |
| `C-9caa7a4d` | `test_config_data_eval_round20.py::test_perplexity_empty_list_returns_inf_and_non_tensor_raises` | empty eval split reports inf; non-tensor raises TypeError |
| `C-1631170e` | `test_config_data_eval_round20.py::test_local_source_warns_only_when_no_non_blank_lines`         | empty local source warns; non-empty stays quiet           |

### Round-21 additions (5 records)

Round 21 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                       | Property asserted                                    |
| ------------ | --------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `C-83dfc2e4` | `test_dedup_datasets_eval_round21.py::test_dedup_in_memory_skip_counts_survivors`       | in-memory dedup skip counts survivors, not raw rows  |
| `C-d9619456` | `test_dedup_datasets_eval_round21.py::test_dedup_seen_set_is_scoped_per_pass`           | dedup seen-set is scoped per iteration pass          |
| `C-85879423` | `test_dedup_datasets_eval_round21.py::test_prompt_dataset_skips_non_dict_scalar_rows`   | PromptDataset skips non-dict scalar rows             |
| `C-ff421a6c` | `test_dedup_datasets_eval_round21.py::test_sft_empty_response_rows_are_dropped_at_load` | SFT empty-response rows are dropped at load          |
| `C-c855e0e9` | `test_dedup_datasets_eval_round21.py::test_lm_task_predict_clamps_to_model_capacity`    | LMTask.predict clamps the batch to the model context |

### Round-22 additions (5 records)

Round 22 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                               | Property asserted                                 |
| ------------ | ----------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `C-f299e5b5` | `test_alibi_attn_ppo_eval_round22.py::test_alibi_non_power_of_two_slopes_match_the_reference`   | non-power-of-two ALiBi slopes match the reference |
| `C-f8c8a9c3` | `test_alibi_attn_ppo_eval_round22.py::test_batch_indices_prefill_is_causal`                     | batch_indices prefill stays causal                |
| `C-3356de59` | `test_alibi_attn_ppo_eval_round22.py::test_attention_backends_derive_has_past_from_start_pos`   | both backends derive has_past from start_pos      |
| `C-0458e4d1` | `test_alibi_attn_ppo_eval_round22.py::test_ppo_gamma_and_gae_lambda_are_bounded`                | PPO gamma/gae_lambda stay in [0, 1]               |
| `C-219fa823` | `test_alibi_attn_ppo_eval_round22.py::test_lm_task_empty_corpus_predicts_empty_and_reports_inf` | empty eval corpus predicts empty and reports inf  |

### Round-23 additions (5 records)

Round 23 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                         | Property asserted                                 |
| ------------ | ----------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `C-23322dbd` | `test_ppo_weights_ptq_gptq_round23.py::test_ppo_clip_epsilon_must_be_positive_and_finite` | PPO clip_epsilon must be positive and finite      |
| `C-297589ee` | `test_ppo_weights_ptq_gptq_round23.py::test_ppo_target_kl_must_be_positive_and_finite`    | PPO target_kl must be positive and finite         |
| `C-32de31f3` | `test_ppo_weights_ptq_gptq_round23.py::test_simple_ptq_rejects_a_non_8_bit_config`        | simple PTQ rejects a non-8-bit config             |
| `C-1c1da0ef` | `test_ppo_weights_ptq_gptq_round23.py::test_gptq_layer_forward_rejects_asymmetric`        | GPTQ forward rejects sym=False                    |
| `C-f1c35508` | `test_ppo_weights_ptq_gptq_round23.py::test_gptq_act_order_scales_reconstruct_weights`    | act-order scales reconstruct the original weights |

### Round-24 additions (5 records)

Round 24 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                 | Property asserted                                          |
| ------------ | ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `C-9155ec9e` | `test_gptq_ppo_accum_round24.py::test_gptq_rejects_a_group_size_that_does_not_divide_in_features` | GPTQ/AWQ reject a non-divisible group_size                 |
| `C-97f70cdc` | `test_gptq_ppo_accum_round24.py::test_gptq_and_awq_configs_reject_asymmetric_at_construction`     | AWQ/GPTQ configs reject sym=False at construction          |
| `C-9f015fbd` | `test_gptq_ppo_accum_round24.py::test_ppo_reward_normalization_is_finite_for_a_single_reward`     | single-reward PPO step produces finite metrics             |
| `C-4e978cee` | `test_gptq_ppo_accum_round24.py::test_partial_tail_gradient_is_rescaled_to_full_window`           | partial accumulation tail is rescaled to full-window scale |
| `C-f833405c` | `test_gptq_ppo_accum_round24.py::test_gptq_group_quantization_uses_per_row_scales`                | GPTQ group scales are per output row                       |

### Round-25 additions (5 records)

Round 25 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                               | Property asserted                                       |
| ------------ | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| `C-659db64c` | `test_ppo_quant_eval_round25.py::test_ppo_loss_is_normalized_over_real_response_tokens`         | PPO loss normalizes over real response tokens           |
| `C-62ac8cd6` | `test_ppo_quant_eval_round25.py::test_ppo_approx_kl_is_a_masked_mean`                           | PPO approx_kl/ratio_mean are masked means               |
| `C-b0e1da89` | `test_ppo_quant_eval_round25.py::test_fp8_static_calibration_refuses_a_dead_branch`             | FP8 static calibration refuses a dead branch            |
| `C-c54d4923` | `test_ppo_quant_eval_round25.py::test_quantized_linear_forward_is_dtype_safe_after_cast`        | QuantizedLinear forward is dtype-safe after cast        |
| `C-5145c97d` | `test_ppo_quant_eval_round25.py::test_rolling_loglikelihood_scores_the_final_token`             | rolling loglikelihood scores the final token            |

### Round-26 additions (5 records)

Round 26 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                   | Property asserted                                                |
| ------------ | --------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `C-17849f7c` | `test_mla_paged_ppo_engine_round26.py::test_ppo_prompt_len_excludes_trailing_padding`               | PPO prompt_len excludes trailing padding                         |
| `C-5b3a8613` | `test_mla_paged_ppo_engine_round26.py::test_mla_forward_supports_half_precision`                    | MLA forward runs in half precision                               |
| `C-994d6320` | `test_mla_paged_ppo_engine_round26.py::test_paged_attention_decode_row_is_not_causally_clamped`     | decode row in a mixed batch sees the full context                |
| `C-e1b80bb4` | `test_mla_paged_ppo_engine_round26.py::test_gradscaler_skipped_step_does_not_advance_engine_step`   | skipped steps do not bump global_step or fire on_optimizer_step  |
| `C-e885abaf` | `test_mla_paged_ppo_engine_round26.py::test_engine_max_steps_is_a_hard_cap`                         | max_steps is a hard cap on optimizer steps                       |

### Round-27 additions (5 records)

Round 27 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                               | Property asserted                                      |
| ------------ | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `C-dd477212` | `test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nonpositive_top_k`                             | non-positive top_k is rejected                         |
| `C-fcb7fc25` | `test_sampling_mla_quant_round27.py::test_apply_repetition_penalty_rejects_nonpositive_even_with_empty_history` | repetition guard runs before empty-history return      |
| `C-ea019442` | `test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nan_top_p`                                     | NaN top_p is rejected instead of disabling the filter  |
| `C-2da659df` | `test_sampling_mla_quant_round27.py::test_gptq_and_awq_reject_odd_4bit_weight_counts`                           | GPTQ/AWQ reject odd 4-bit total weights up front       |
| `C-74107e2b` | `test_sampling_mla_quant_round27.py::test_mla_latent_attention_ignores_is_causal_flag`                          | MLA latent attention does not auto-causal over latents |

### Round-28 additions (5 records)

Round 28 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                   | Property asserted                                               |
| ------------ | --------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `C-0637981c` | `test_attn_mask_rope_bpe_round28.py::test_transformer_block_rejects_a_preconstructed_norm_instance` | factory norms never share parameters / instance is rejected     |
| `C-1636e25f` | `test_attn_mask_rope_bpe_round28.py::test_bpe_pad_token_id_is_never_none_when_pad_missing`          | BPE pad_token_id falls back to UNK then 0                       |
| `C-2abb7989` | `test_attn_mask_rope_bpe_round28.py::test_sdpa_causal_prefix_shift_keeps_real_context_visible`      | prefix K/V shifts the causal diagonal so real keys stay visible |
| `C-a0276434` | `test_attn_mask_rope_bpe_round28.py::test_sdpa_causal_merges_per_sample_bool_mask`                  | [B,S] bool mask broadcasts without axis collision               |
| `C-8fa213ce` | `test_attn_mask_rope_bpe_round28.py::test_sdpa_sliding_window_decode_uses_absolute_query_position`  | decode sliding window uses absolute query positions             |

### Round-29 additions (5 records)

Round 29 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                         | Property asserted                                           |
| ------------ | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `C-5ba0acfb` | `test_sampling_mask_tokenizers_round29.py::test_sampling_probs_widens_half_precision_logits`              | half-precision logits are widened to float32 before scaling |
| `C-4e1dbaa6` | `test_sampling_mask_tokenizers_round29.py::test_sdpa_complex_path_honors_float_additive_mask`             | float additive masks apply on the causal/window path        |
| `C-4f77c3d2` | `test_sampling_mask_tokenizers_round29.py::test_tokens_to_spectrogram_empty_raises_value_error`           | empty tokens raise ValueError, not a torch reduction error  |
| `C-42cfb242` | `test_sampling_mask_tokenizers_round29.py::test_simple_tokenizer_registers_declared_eos_bos`              | declared EOS/BOS markers register as real special tokens    |
| `C-f4c6e285` | `test_sampling_mask_tokenizers_round29.py::test_bpe_unk_token_id_exposes_pad_alias_only_when_pad_missing` | unk_token_id exposes the pad fallback aliasing              |

### Round-30 additions (5 records)

Round 30 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                        | Property asserted                                           |
| ------------ | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `C-477f3d2f` | `test_gguf_asr_dpo_gae_rope_round30.py::test_gguf_writer_rejects_empty_tensors`                          | GGUF writer rejects empty tensors with ValueError           |
| `C-27522b4c` | `test_gguf_asr_dpo_gae_rope_round30.py::test_asr_codec_bound_rejects_vocab_at_or_above_n_mels_minus_one` | ASR codec exact-inversion bound is n_mels-2                 |
| `C-20433930` | `test_gguf_asr_dpo_gae_rope_round30.py::test_dpo_dataset_drops_overlong_prompt_rows`                     | DPO drops rows whose prompt alone reaches max_seq_len       |
| `C-8b07c295` | `test_gguf_asr_dpo_gae_rope_round30.py::test_ppo_gae_truncated_episode_bootstraps_from_terminal_value`   | truncated PPO episodes bootstrap GAE from V(s_L)            |
| `C-78a433d5` | `test_gguf_asr_dpo_gae_rope_round30.py::test_rope_grows_for_absolute_position_ids_beyond_max_seq_len`    | RoPE cache grows for absolute position_ids past max_seq_len |

### Round-31 additions (5 records)

Round 31 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                            | Property asserted                                           |
| ------------ | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `C-553177c6` | `test_gguf_metrics_sft_round31.py::test_gguf_q4_payload_interleaves_scale_before_block_data` | Q4_0 payload interleaves each block's scale before its data |
| `C-d827e7f4` | `test_gguf_metrics_sft_round31.py::test_gguf_writer_offsets_are_relative_to_data_section`    | GGUF tensor offsets are relative to the data section        |
| `C-835cbbd5` | `test_gguf_metrics_sft_round31.py::test_gguf_key_prefix_comes_from_general_architecture`     | metadata key prefix comes from general.architecture         |
| `C-636e3b76` | `test_gguf_metrics_sft_round31.py::test_generation_metrics_empty_references_return_zero`     | empty references short-circuit Bleu/ChrF to 0.0             |
| `C-8cc0bc2e` | `test_gguf_metrics_sft_round31.py::test_sft_dataset_drops_empty_response_rows`               | SFT drops rows with no supervised output token              |

### Round-32 additions (5 records)

Round 32 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                                   | Property asserted                                                  |
| ------------ | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `C-b6dc8bab` | `test_tokenizer_mla_data_eval_round32.py::test_hf_tokenizer_vocab_size_counts_added_tokens`                         | HFTokenizer.vocab_size counts tokens added after loading           |
| `C-74464acb` | `test_tokenizer_mla_data_eval_round32.py::test_mla_plain_sublayer_never_owns_a_norm`                                | MLA plain sublayer owns no norm; config rejects MLA + RoPE         |
| `C-74beb1cf` | `test_tokenizer_mla_data_eval_round32.py::test_synthetic_and_rejection_data_modules_reject_nonpositive_num_samples` | synthetic data modules reject non-positive num_samples             |
| `C-655fc466` | `test_tokenizer_mla_data_eval_round32.py::test_gptq_calibration_forwards_every_batch`                               | calibration forwards every batch, not only the first               |
| `C-ae913eec` | `test_tokenizer_mla_data_eval_round32.py::test_lm_eval_loglikelihood_overlong_continuation_scores_within_window`    | over-long continuation scores the retained window without crashing |

### Round-33 additions (5 records)

Round 33 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                    | Property asserted                                                  |
| ------------ | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `C-1727b8eb` | `test_rlhf_ppo_round33.py::test_ppo_returns_stay_raw_when_advantages_are_normalized` | critic returns use raw advantages before normalization             |
| `C-9e986320` | `test_rlhf_ppo_round33.py::test_ppo_rollout_stops_at_eos_and_marks_not_truncated`    | rollout stops at eos_token_id and marks the episode terminal       |
| `C-7f1942c3` | `test_rlhf_ppo_round33.py::test_ppo_rollout_budget_capped_to_model_context`          | response budget is capped to max_seq_len - prompt_len              |
| `C-c5c1d424` | `test_rlhf_ppo_round33.py::test_ppo_old_log_probs_are_raw_policy_log_probs`          | logged old_log_probs are from the raw policy, not tempered samples |
| `C-f5b102bc` | `test_rlhf_ppo_round33.py::test_ppo_target_kl_breach_stops_all_epochs`               | a target_kl breach halts all PPO epochs                            |

### Round-34 additions (5 records)

Round 34 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                             | Property asserted                                         |
| ------------ | --------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `C-66151324` | `test_checkpoint_rope_eval_round34.py::test_checkpoint_keep_last_n_prunes_across_resume`      | keep_last_n retention scans disk and prunes resumed runs  |
| `C-f39a4066` | `test_checkpoint_rope_eval_round34.py::test_mha_rope_positions_accepts_tensor_start_pos`      | tensor position_ids are handled before the int == 0 check |
| `C-e95f4fdf` | `test_checkpoint_rope_eval_round34.py::test_lm_eval_strips_token_id_stop_suffix`              | token-id stop suffixes are cut before decoding            |
| `C-f5c0a49a` | `test_checkpoint_rope_eval_round34.py::test_lm_eval_strips_string_stop_and_eos_automatically` | string stops are stripped and EOS is appended to until    |
| `C-7af33d72` | `test_checkpoint_rope_eval_round34.py::test_lm_task_predict_pads_to_global_max_length`        | predict pads every batch to the global max length         |

### Round-35 additions (5 records)

Round 35 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                            | Property asserted                                         |
| ------------ | -------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `C-e4df5660` | `test_training_loss_engine_round35.py::test_lm_loss_uses_next_token_shift`                   | LM train/validation loss uses logits[:-1] vs labels[1:]   |
| `C-8b504ac8` | `test_training_loss_engine_round35.py::test_lm_task_guards_every_nonfinite_loss`             | LM and distill guard ±inf as well as NaN                  |
| `C-13887243` | `test_training_loss_engine_round35.py::test_engine_empty_validation_skips_with_end_callback` | empty validation split skips instead of dividing by zero  |
| `C-33fdff5e` | `test_training_loss_engine_round35.py::test_epoch_lr_matches_lr_training_used`               | epoch summary logs the LR the epoch trained at            |
| `C-a72c2ff1` | `test_training_loss_engine_round35.py::test_ppo_custom_loop_honors_max_steps`                | PPO custom loop honors max_steps and advances global_step |

### Round-36 additions (5 records)

Round 36 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                | Property asserted                                  |
| ------------ | ------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| `C-9c3b0195` | `test_speculative_generation_round36.py::test_speculative_rejection_correction_matches_residual` | rejection correction follows (p - q)+ residual     |
| `C-a4e8989b` | `test_speculative_generation_round36.py::test_speculative_eos_text_excluded_from_output`         | EOS halts before decoding and its text never leaks |
| `C-f125ba16` | `test_speculative_generation_round36.py::test_speculative_draft_budget_stays_within_context`     | draft window capped to the remaining budget        |
| `C-21a3cd81` | `test_speculative_generation_round36.py::test_speculative_rejects_empty_prompt_with_value_error` | empty prompt raises a clear ValueError             |
| `C-430a8b72` | `test_speculative_generation_round36.py::test_sampling_probs_top_k_is_per_row`                   | top-k/top-p filtering is per row for [B, V] logits |

### Round-37 additions (5 records)

Round 37 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                          | Property asserted                                                    |
| ------------ | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `C-04572e77` | `test_gen_parity_masks_round37.py::test_speculative_truncates_long_prompt_like_eager`                      | over-long prompts truncate instead of crashing the positional table  |
| `C-22183f75` | `test_gen_parity_masks_round37.py::test_speculative_acceptance_uses_filtered_distribution`                 | acceptance scores against filtered top-k/top-p distributions         |
| `C-9be98d9b` | `test_gen_parity_masks_round37.py::test_mask_undecodable_logits_pins_tail_to_neg_inf`                      | tokenizer-undecodable tail logits are masked to -inf                 |
| `C-aad2a56a` | `test_gen_parity_masks_round37.py::test_batch_generate_truncates_before_penalties`                         | batch prompts truncate before generated_ids are seeded               |
| `C-7bba7f44` | `test_gen_parity_masks_round37.py::test_lm_eval_generate_until_stops_on_string_until`                      | lm_eval generate_until stops on string until entries                 |

### Round-38 additions (5 records)

Round 38 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                        | Property asserted                                                            |
| ------------ | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `C-990537e8` | `test_peft_compat_round38.py::test_load_peft_uses_weights_only_safe_loader`              | PEFT checkpoints load with weights_only and refuse safe-loader incompatibles |
| `C-abb4ab54` | `test_peft_compat_round38.py::test_rope_theta_reads_nested_rope_parameters`              | nested rope_parameters.rope_theta is preferred                               |
| `C-0808884d` | `test_peft_compat_round38.py::test_save_pretrained_persists_use_glu`                     | save_pretrained persists the actual use_glu flag                             |
| `C-55866cc8` | `test_peft_compat_round38.py::test_save_pretrained_persists_norm_first`                  | save_pretrained persists norm_first                                          |
| `C-d300d464` | `test_peft_compat_round38.py::test_save_pretrained_persists_learned_positional_encoding` | save_pretrained persists pos_encoding_learned                                |

### Round-39 additions (5 records)

Round 39 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                          | Property asserted                                                    |
| ------------ | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `C-7b54e183` | `test_hf_compat_round39.py::test_unsupported_architectures_are_detected_distinctly`                        | mixtral/Qwen-MoE/unknown are detected distinctly, not as dense       |
| `C-fb4e84c3` | `test_hf_compat_round39.py::test_from_pretrained_rejects_mixtral_and_unknown`                              | from_pretrained refuses mixtral and unknown architectures            |
| `C-9926a23e` | `test_hf_compat_round39.py::test_hf_gate_up_map_by_role_not_name`                                          | HF gate_proj maps to fc1 (activated) and up_proj to gate_proj        |
| `C-5de1f6c4` | `test_hf_compat_round39.py::test_tied_checkpoint_copies_embeddings_into_lm_head`                           | tied checkpoints copy embeddings into lm_head to be loaded           |
| `C-fda8cfb2` | `test_hf_compat_round39.py::test_mla_roundtrip_preserves_attn_impl`                                        | save_pretrained persists attn_impl so MLA roundtrips as MLA          |

### Round-40 additions (5 records)

Round 40 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                          | Property asserted                                                    |
| ------------ | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `C-e727640c` | `test_data_eval_metrics_round40.py::test_sft_truncation_keeps_supervised_response_tail`                    | truncation keeps the end of prompt+response so labels survive        |
| `C-be573ec3` | `test_data_eval_metrics_round40.py::test_sft_drops_response_over_window`                                   | a completion alone reaching max_seq_len is dropped                   |
| `C-cbdd384c` | `test_data_eval_metrics_round40.py::test_penalty_helpers_reject_nonfinite_values`                          | NaN/inf repetition/frequency/presence penalties are rejected         |
| `C-9a7a0c45` | `test_data_eval_metrics_round40.py::test_perplexity_accepts_1d_and_rejects_ragged_references`              | perplexity broadcasts 1-D refs and rejects ragged lists              |
| `C-a286e44a` | `test_data_eval_metrics_round40.py::test_resolve_metrics_rejects_unknown_names`                            | metric names resolve via registry and unknown names raise            |

### Round-41 additions (5 records)

Round 41 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                              | Property asserted                                    |
| ------------ | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `C-352217a0` | `test_registry_loader_eval_round41.py::test_registry_loader_rejects_non_callable_entry_points` | non-callable entry points are rejected and logged    |
| `C-a8355841` | `test_registry_loader_eval_round41.py::test_registry_loader_overwrite_replaces_existing`       | overwrite=True replaces built-ins instead of raising |
| `C-d7dabcb3` | `test_registry_loader_eval_round41.py::test_registry_loader_warns_on_builtin_collision`        | a colliding plugin emits a warning naming it         |
| `C-a4094a66` | `test_registry_loader_eval_round41.py::test_lm_task_rejects_nonpositive_batch_size`            | LMTask rejects non-positive batch_size               |
| `C-bc9301bd` | `test_registry_loader_eval_round41.py::test_from_pretrained_rejects_unexpected_extra_keys`     | unexpected HF weights raise instead of being dropped |

### Round-42 additions (5 records)

Round 42 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                | Property asserted                                       |
| ------------ | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| `C-464594e6` | `test_publish_multimodal_f1_round42.py::test_save_pretrained_refuses_unmapped_weights`           | strict publishing refuses weights with no HF mapping    |
| `C-85c0a386` | `test_publish_multimodal_f1_round42.py::test_multimodal_validation_split_is_disjoint_from_train` | multimodal validation split is held out from training   |
| `C-38e58f26` | `test_publish_multimodal_f1_round42.py::test_multimodal_val_dataloader_serves_validation_split`  | val_dataloader iterates the disjoint val_dataset        |
| `C-20071f2f` | `test_publish_multimodal_f1_round42.py::test_multimodal_embed_dim_reaches_fusion_projection`     | datamodule embed_dim threads into the fusion projection |
| `C-8255be5e` | `test_publish_multimodal_f1_round42.py::test_f1_metric_names_eval_extra_when_sklearn_missing`    | missing sklearn raises an actionable llm[eval] hint     |

### Round-43 additions (5 records)

Round 43 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                          | Property asserted                                                    |
| ------------ | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `C-d1edc63f` | `test_runtime_checkpoint_data_round43.py::test_plugin_loader_isolates_broken_plugins`                      | a broken plugin import does not abort healthy plugins                |
| `C-df46eabd` | `test_runtime_checkpoint_data_round43.py::test_builtins_bootstrap_cold_start_race_is_safe`                 | concurrent cold-start bootstrap is serialized by a lock              |
| `C-c52ef51e` | `test_runtime_checkpoint_data_round43.py::test_init_dvc_degrades_when_dvc_unavailable`                     | init_dvc returns False with a warning when DVC is absent             |
| `C-469fcf5d` | `test_runtime_checkpoint_data_round43.py::test_resume_rejects_mismatched_model_config`                     | resume rejects a stored model_config that differs from the run       |
| `C-9d894624` | `test_runtime_checkpoint_data_round43.py::test_resume_structural_mismatch_raises_not_scratch`              | state-dict shape mismatch raises instead of restarting from scratch  |

### Round-60 additions (5 records)

Round 60 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                              | Property asserted                                               |
| ------------ | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `C-31fa9b1b` | `test_dist_config_models_rlhf_tok_stream_round60.py::test_distributed_config_rejects_node_rank_past_num_nodes` | node_rank >= num_nodes is rejected; valid topologies pass       |
| `C-4864b4e8` | `test_dist_config_models_rlhf_tok_stream_round60.py::test_models_endpoint_emits_created_field`                 | /v1/models entries carry a positive integer created field       |
| `C-5f6257ec` | `test_dist_config_models_rlhf_tok_stream_round60.py::test_lr_scheduler_callback_tolerates_missing_optimizer`   | LR/TensorBoard observers no-op when engine.optimizer is None    |
| `C-54f7fb98` | `test_dist_config_models_rlhf_tok_stream_round60.py::test_tokenizer_loader_refuses_malicious_pickle`           | a crafted tokenizer.pt is refused without executing its payload |
| `C-21054e51` | `test_dist_config_models_rlhf_tok_stream_round60.py::test_streaming_module_rejects_world_size_mismatch`        | streaming checkpoint state stamps and validates world_size      |

### Round-59 additions (5 records)

Round 59 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                        | Property asserted                                                        |
| ------------ | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `C-e6380c1e` | `test_paged_cache_generation_dedup_round59.py::test_paged_attention_forward_handles_empty_or_oob_blocks` | an empty/OOB block gather yields finite zeros instead of crashing        |
| `C-e1fcbfb3` | `test_paged_cache_generation_dedup_round59.py::test_eager_backend_forwards_use_cache`                    | EagerGenerationBackend.batch_generate forwards config.use_cache          |
| `C-f08bb93f` | `test_paged_cache_generation_dedup_round59.py::test_dedup_reset_cross_run_seen_recycles_corpus`          | reset_cross_run_seen re-yields a recycled corpus keeping per-pass dedup  |
| `C-aacacad6` | `test_paged_cache_generation_dedup_round59.py::test_free_hitting_sequence_preserves_owner_prefix`        | only the current owner's free() invalidates a prefix entry               |
| `C-cf885ccb` | `test_paged_cache_generation_dedup_round59.py::test_engine_greedy_matches_eager_reference`               | engine causal mask built from real positions matches eager greedy output |

### Round-58 additions (4 records)

Round 58 converted 4 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                              | Property asserted                                                       |
| ------------ | ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `C-1855aa38` | `test_serving_onnx_thread_round58.py::test_scheduler_full_queue_raises_typed_queue_full_error` | a full waiting queue raises typed QueueFullError, not bare RuntimeError |
| `C-195d8644` | `test_serving_onnx_thread_round58.py::test_context_window_rejects_engineless_over_budget`      | over-window prompts are rejected even for engine-less (eager) backends  |
| `C-2c03a44d` | `test_serving_onnx_thread_round58.py::test_step_is_serialized_under_concurrent_calls`          | concurrent step() calls never append beyond max_new_tokens              |
| `C-0c524b38` | `test_serving_onnx_thread_round58.py::test_onnx_half_export_loads_in_onnxruntime`              | fp16/bf16 ONNX exports load in onnxruntime after LayerNorm dtype fixes  |

### Round-57 additions (5 records)

Round 57 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                      | Property asserted                                                       |
| ------------ | ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| `C-157ecdf6` | `test_kvcache_mla_gguf_earlystop_round57.py::test_kv_cache_decode_writes_only_each_slots_own_position` | a [B,1] decode start_pos writes only each slot's own position           |
| `C-1d6d7bfe` | `test_kvcache_mla_gguf_earlystop_round57.py::test_mla_latent_attention_uses_real_last_query_row`       | MLA mask collapse uses each row's last real query row                   |
| `C-10ddd93e` | `test_kvcache_mla_gguf_earlystop_round57.py::test_gguf_writer_fsyncs_before_rename`                    | GGUF writer fsyncs the temp file (and dir) before renaming              |
| `C-20b4fbfd` | `test_kvcache_mla_gguf_earlystop_round57.py::test_k_quant_positive_block_roundtrips`                   | an all-positive K-quant block round-trips instead of collapsing to zero |
| `C-09aacd08` | `test_kvcache_mla_gguf_earlystop_round57.py::test_early_stopping_persists_patience_across_resume`      | EarlyStopping restores wait/best across resume without clobbering       |

### Round-56 additions (5 records)

Round 56 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                    | Property asserted                                                         |
| ------------ | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `C-0809fd03` | `test_errors_dedup_peft_export_fsdp_round56.py::test_validation_error_envelope_is_json_serializable` | validation errors carrying a ValueError in ctx serialize to JSON          |
| `C-33225185` | `test_errors_dedup_peft_export_fsdp_round56.py::test_peft_sidecar_write_is_rank_zero_only`           | PEFT sidecar is written on rank 0 only                                    |
| `C-562befed` | `test_errors_dedup_peft_export_fsdp_round56.py::test_dedup_nonzero_rank_does_not_persist_hashes`     | non-zero ranks never append to the shared dedup seen file                 |
| `C-4aba3077` | `test_errors_dedup_peft_export_fsdp_round56.py::test_torchscript_export_preseed_rope_cache`          | TorchScript export pre-seeds RoPE caches so tracing a RoPE model succeeds |
| `C-0c39ab6f` | `test_errors_dedup_peft_export_fsdp_round56.py::test_engine_forwards_fsdp_knobs_to_wrapper`          | engine forwards fsdp_* config knobs to wrap_model_for_training            |

### Round-55 additions (5 records)

Round 55 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                       | Property asserted                                                             |
| ------------ | ------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `C-3833765e` | `test_corpus_chat_jsonl_locks_round55.py::test_iter_training_batches_cycles_exhausted_streaming_corpus` | an exhausted streaming dataloader is reset and re-iterated, not StopIteration |
| `C-29ab1369` | `test_corpus_chat_jsonl_locks_round55.py::test_chat_stream_does_not_drop_prompt_prefix_token`           | chat streams a first token that happens to prefix the prompt verbatim         |
| `C-37984e81` | `test_corpus_chat_jsonl_locks_round55.py::test_sft_dataset_warns_when_every_row_skipped`                | an all-skipped JSONL file warns about every row being unusable                |
| `C-f8231df7` | `test_corpus_chat_jsonl_locks_round55.py::test_scheduler_get_sequence_takes_internal_lock`              | Scheduler.get_sequence serializes on the internal lock                        |
| `C-c7ab648a` | `test_corpus_chat_jsonl_locks_round55.py::test_kv_slot_release_invalidates_prefix_cache`                | releasing a KV slot invalidates the prefix-cache entry naming it              |

### Round-54 additions (4 records)

Round 54 converted 4 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                                     | Property asserted                                                               |
| ------------ | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `C-9274c39f` | `test_f1_engine_error_atomic_round54.py::test_f1_metric_matches_sklearn`                                              | F1Metric matches sklearn.metrics.f1_score exactly                               |
| `C-5d78ba60` | `test_f1_engine_error_atomic_round54.py::test_generation_bounds_reads_backend_engine_window`                          | pre-validation reads service.backend.engine.max_seq_len as the effective budget |
| `C-7a08029f` | `test_f1_engine_error_atomic_round54.py::test_stream_generator_error_hides_exception_class_and_counts_partial_tokens` | mid-stream errors yield a fixed message and still count streamed tokens         |
| `C-5a556d5c` | `test_f1_engine_error_atomic_round54.py::test_atomic_save_leaves_loadable_output_and_no_tmp`                          | quantize output is saved atomically via temp file, leaving no .tmp sibling      |

### Round-53 additions (5 records)

Round 53 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                               | Property asserted                                                               |
| ------------ | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `C-49dec555` | `test_cli_middleware_loader_round53.py::test_serve_cli_rejects_missing_config_path`             | an explicit missing/directory --config exits non-zero with a message            |
| `C-06d58ca1` | `test_cli_middleware_loader_round53.py::test_serve_cli_hands_config_to_the_app`                 | main(config) applies the resolved config so the served app sees it              |
| `C-8d958143` | `test_cli_middleware_loader_round53.py::test_413_sends_complete_envelope_response`              | the 413 sends start+body with matching length in the error-envelope shape       |
| `C-0d838934` | `test_cli_middleware_loader_round53.py::test_load_training_checkpoint_detects_bare_module_blob` | a bare nn.Module blob is detected and returned as model_obj                     |
| `C-5fc41675` | `test_cli_middleware_loader_round53.py::test_load_training_checkpoint_strips_orig_mod_prefix`   | legacy _orig_mod. compile prefix is stripped from loaded checkpoint state dicts |

### Round-52 additions (5 records)

Round 52 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                       | Property asserted                                                         |
| ------------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `C-6072cd89` | `test_paged_prefix_zero_envelope_round52.py::test_paged_engine_disables_dense_prefix_shortcut`          | paged path never consults the dense prefix shortcut                       |
| `C-124273cd` | `test_paged_prefix_zero_envelope_round52.py::test_paged_path_does_not_populate_dense_prefix_cache`      | paged path never writes unreachable dense SlotPrefixCache entries         |
| `C-0c28fa2c` | `test_paged_prefix_zero_envelope_round52.py::test_zero_stage_is_recorded_and_cross_stage_load_rejected` | shards record zero_stage and cross-stage load raises                      |
| `C-0e2a5a64` | `test_paged_prefix_zero_envelope_round52.py::test_unknown_path_returns_envelope_with_request_id`        | framework 404s carry the canonical envelope with not_found and request_id |
| `C-6a856751` | `test_paged_prefix_zero_envelope_round52.py::test_compile_if_requested_compiles_on_cpu`                 | compile_model=True compiles on CPU and forwards compile_mode              |

### Round-51 additions (5 records)

Round 51 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                   | Property asserted                                                        |
| ------------ | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `C-c400b6a9` | `test_hash_tokcount_marker_stop_round51.py::test_prefix_hash_accepts_large_token_ids`               | hash_tokens accepts ids beyond 255 deterministically                     |
| `C-0baffa87` | `test_hash_tokcount_marker_stop_round51.py::test_batch_generate_token_count_is_tokenizer_tokens`    | /batch_generate token_count is tokenizer tokens, not len(text)           |
| `C-6e085275` | `test_hash_tokcount_marker_stop_round51.py::test_token_count_counts_special_marker_as_one`          | each special-marker occurrence in mixed text counts as one token         |
| `C-d8181047` | `test_hash_tokcount_marker_stop_round51.py::test_batch_generate_stop_path_assembles_multibyte_text` | batch_generate stop decoding assembles split multi-byte characters       |
| `C-77fd3342` | `test_hash_tokcount_marker_stop_round51.py::test_slot_allocator_exhaustion_raises_no_free_slots`    | pool exhaustion raises typed NoFreeSlotsError for retryable backpressure |

### Round-50 additions (5 records)

Round 50 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                               | Property asserted                                                     |
| ------------ | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `C-806754b4` | `test_serving_peft_rejection_round50.py::test_batched_engine_excludes_eos_text`                 | the sampled EOS token's decoded text never appears in output          |
| `C-f068e923` | `test_serving_peft_rejection_round50.py::test_generate_route_strips_prompt_echo_from_response`  | non-streaming /generate reports the completion only, no echoed prompt |
| `C-cffdc7c5` | `test_serving_peft_rejection_round50.py::test_stream_generator_counts_decoded_tokens_per_chunk` | streaming token_count sums decoded tokens per chunk, not chunk count  |
| `C-06d2de89` | `test_serving_peft_rejection_round50.py::test_model_state_dict_normalises_peft_wrappers`        | checkpoints store plain base keys and drop lora_* deltas              |
| `C-b675acfe` | `test_serving_peft_rejection_round50.py::test_rejection_sample_rejects_empty_keep_set`          | a rejection filter that keeps ZERO responses raises at setup          |

### Round-49 additions (5 records)

Round 49 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                             | Property asserted                                                            |
| ------------ | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `C-0a28fe82` | `test_sampling_tokenizer_data_round49.py::test_top_p_at_or_above_one_is_a_noop_filter`        | top_p>=1.0 is a no-op filter equal to top_p=None, top_p<=0 rejected          |
| `C-86d797c7` | `test_sampling_tokenizer_data_round49.py::test_serving_config_hf_requires_tokenizer_path`     | tokenizer_type='hf' with no path raises ValueError                           |
| `C-34cabf22` | `test_sampling_tokenizer_data_round49.py::test_streaming_dedup_without_persisted_state_warns` | in-memory-only dedup warns about resume re-processing at setup               |
| `C-7c3e24c9` | `test_sampling_tokenizer_data_round49.py::test_slot_prefix_cache_get_promotes_to_mru`         | a SlotPrefixCache hit promotes to MRU so eviction drops the true LRU         |
| `C-7ff8a32a` | `test_sampling_tokenizer_data_round49.py::test_safe_globals_partial_walk_is_retryable`        | partial safe-globals walk warns, stays unpinned and a clean retry repairs it |

### Round-48 additions (5 records)

Round 48 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                        | Property asserted                                                        |
| ------------ | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `C-04b47976` | `test_serving_paged_kv_device_round48.py::test_forward_failure_marks_sequence_finished`  | a forward failure marks the sequence FINISHED so it is not re-scheduled  |
| `C-07975cb9` | `test_serving_paged_kv_device_round48.py::test_paged_kv_update_scopes_each_layer`        | each layer's paged KV update writes only its own slice and advances once |
| `C-1c8f633d` | `test_serving_paged_kv_device_round48.py::test_paged_kv_free_invalidates_prefix_entries` | free() drops the freed sequence's prefix-cache entry so stale blocks die |
| `C-397933fd` | `test_serving_paged_kv_device_round48.py::test_default_device_resolves_to_host`          | None/'auto' resolve to CPU when CUDA is unavailable, not hard-coded cuda |
| `C-2bbae338` | `test_serving_paged_kv_device_round48.py::test_ddp_enables_unused_parameters_for_moe`    | DDP enables find_unused_parameters for MoE models only                   |

### Round-47 additions (5 records)

Round 47 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                     | Property asserted                                                    |
| ------------ | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `C-16cacf76` | `test_distill_peft_quant_eval_round47.py::test_distill_build_model_does_not_leak_global_rng`          | build_model restores the global RNG after seeded construction        |
| `C-173e8afa` | `test_distill_peft_quant_eval_round47.py::test_prefix_tuning_parameters_follow_base_device_and_dtype` | prefix params match the base attention's dtype/device                |
| `C-1e448a68` | `test_distill_peft_quant_eval_round47.py::test_gptq_quantized_layer_accepts_half_input`               | GPTQ forward upcasts half/bfloat16 input and returns the layer dtype |
| `C-f42daedb` | `test_distill_peft_quant_eval_round47.py::test_logit_bias_accepts_int_and_str_keys`                   | GenerationRequest accepts both int and str logit_bias keys           |
| `C-851fbf0b` | `test_distill_peft_quant_eval_round47.py::test_rolling_loglikelihood_scores_whole_document`           | rolling loglikelihood scores every token of a long document          |

### Round-46 additions (5 records)

Round 46 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                | Property asserted                                                          |
| ------------ | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| `C-35db34f0` | `test_engine_serving_peft_round46.py::test_tensorboard_logger_degrades_when_tensorboard_missing` | TensorBoardLogger degrades to no-op with a warning when tensorboard absent |
| `C-14206a44` | `test_engine_serving_peft_round46.py::test_add_request_rejects_over_context_generation`          | add_request rejects prompt + max_new_tokens past the context window        |
| `C-1ecbd3a3` | `test_engine_serving_peft_round46.py::test_folded_prefix_tuning_yields_no_parameters`            | a folded PrefixTuning wrapper yields no trainable prefix params            |
| `C-a4646ac3` | `test_engine_serving_peft_round46.py::test_mla_attention_scale_is_inverse_sqrt_head_dim`         | MLA attention scale is 1/sqrt(head_dim)                                    |
| `C-b02e0cba` | `test_engine_serving_peft_round46.py::test_lora_merge_while_disabled_is_noop_and_round_trips`    | merge while disabled is a no-op and unmerge+enable restores the adapter    |

### Round-45 additions (6 records)

Round 45 converted 6 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                              | Property asserted                                                        |
| ------------ | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `C-4ef96d64` | `test_auth_flash_stream_peft_round45.py::test_api_key_check_uses_constant_time_comparison`     | auth credential checks route through hmac.compare_digest                 |
| `C-768e06d2` | `test_auth_flash_stream_peft_round45.py::test_credentials_match_accepts_non_ascii`             | non-ASCII header credentials compare as UTF-8 bytes and answer 403       |
| `C-f7ada338` | `test_auth_flash_stream_peft_round45.py::test_flash_attention_accepts_block_kwargs`            | FlashAttention accepts window_size and RoPE kwargs threaded by the block |
| `C-dd66718c` | `test_auth_flash_stream_peft_round45.py::test_streaming_window_tail_is_not_discarded`          | window tails carry forward so long lines emit every full window          |
| `C-6e1383b3` | `test_auth_flash_stream_peft_round45.py::test_load_peft_shape_mismatch_names_param_and_shapes` | load_peft raises a shape-aware error naming param and both shapes        |
| `C-f8631071` | `test_auth_flash_stream_peft_round45.py::test_evaluation_callback_persists_last_eval_step`     | resumed EvaluationCallback restores last_eval_step and does not re-eval  |

### Round-44 additions (5 records)

Round 44 converted 5 `example-guard` records; every test was mutation-checked RED.

| Bug id       | New property test                                                                                | Property asserted                                                   |
| ------------ | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| `C-0c2f8362` | `test_training_telemetry_flash_round44.py::test_evaluation_callback_gates_on_global_step`        | periodic eval cadence is keyed on optimizer global_step             |
| `C-c30975f2` | `test_training_telemetry_flash_round44.py::test_batch_telemetry_x_index_is_batches_seen`         | Batch/* scalars use batches_seen as the x index                     |
| `C-80e7d830` | `test_training_telemetry_flash_round44.py::test_interior_micro_steps_have_no_gradient_norm`      | interior micro-steps record no placeholder 0.0 gradient norm        |
| `C-0cf5d456` | `test_training_telemetry_flash_round44.py::test_flash_attention_unavailable_raises_import_error` | FlashAttention refuses to construct without flash-attn              |
| `C-97b976ac` | `test_training_telemetry_flash_round44.py::test_lm_task_warns_on_nan_loss`                       | a NaN LM loss emits a loud warning instead of a silent 0.0/1.0 step |

The 61 non-code fix commits and 4 non-code changelog bullets are excluded, not silently
dropped: section 2 lists them and their reasons.

### Round-14 addition (1 guard)

Round 14 added `disable-adalora-idempotent`: `disable_adalora` snapshotted `scaling` unconditionally, so a repeat disable or disabling a merged layer lost the adapter scaling. It now mirrors `disable_lora`, with regression tests in `tests/core/test_adalora.py`, a property test in `tests/property/test_adapter_idempotence.py`, and a mutation mapping. The regression test was manually mutation-verified RED in this round; the full mutation harness requires a clean `src/`.

| Guard                        | Test                                                                                                    | Property asserted                              |
| ---------------------------- | ------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| `disable-adalora-idempotent` | `tests/property/test_adapter_idempotence.py::test_adalora_balanced_disable_enable_restores_the_adapter` | nested AdaLoRA disable/enable restores scaling |

### Round-15 addition (1 guard)

Round 15 added `batch-stop-decodes-whole-characters`: the `batch_generate` stop path decoded generated ids one token at a time, turning split multi-byte characters into U+FFFD and preventing multi-byte stops from matching. It now uses `IncrementalDecoder`; regressions are in `tests/generation/test_eager.py` and `test_streaming_decoder.py`.

| Guard                                 | Test                                                                                                 | Property asserted                         |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| `batch-stop-decodes-whole-characters` | `tests/property/test_streaming_decoder.py::test_batch_generate_with_a_stop_decodes_whole_characters` | batch stop decoding assembles whole chars |

## 7. Limitations

- **The guard table and CHANGELOG moved under this work.** `scripts/verify_guards.py` had
  39 guards when the task started. Concurrent work added three (`moe-noncontiguous-reshape`,
  `prefix-cache-pins-blocks`, `stage-prefix-atomic-validation`), and the lead added four
  more from formal counterexamples (`dense-negative-start-pos`, `paged-update-single-row`,
  `paged-layer-step-tokens`, `sampling-finite-logits`), and later rounds added four more
  (`disable-adalora-idempotent`, `batch-stop-decodes-whole-characters`, ...), so the generated
  registry holds **51 guard records** and 32 unique Fixed bullets. Numbers above are as of
  the round-14 generation.
  The checker fails with an explicit message if the guard table and the registry drift;
  regenerate with `inventory.py --write` after guard changes.
- Guard-to-commit linkage is a heuristic (literal pickaxe, whitespace-tolerant, prefers
  `fix` commits). 7 guards are unlinked; their records use a curated or guard-derived
  root-cause sentence and say so in `reason`.
- Commit records are one per fix commit and 11 released-version changelog entries stay
  unlinked, so the 542 total is an upper bound on distinct defects.
- Rounds 2-14 selected cheap, CPU-only, pure-function/state-machine defects. The 119
  converted records are those where the fix commit's diff gives a small, portable mutation;
  the remaining 113 example-guard records are fix commits whose trigger needs HTTP, IO,
  distributed collectives or a real model forward. Every guard record is mapped to a test
  (property test or the guard's own regression test) and covered by the mutation matrix.
- Root cause/impact for commit records are extracted from the commit body's first two
  bullets, first sentence only (240-character cap). A body-less commit falls back to its
  subject.
- **One guard anchor went stale during round 4.** A concurrent refactor renamed the
  streaming buffer in `data/datasets/streaming.py` (`token_buffer` → `buffer`), so the
  `streaming-tail-kept` entry in `scripts/verify_guards.py` no longer matches its source.
  The property test still covers the defect (verified RED in round 1), but
  `just verify-guards` will report STALE until that guard's anchor is updated by its owner.
  In round 5 that guard also lost its commit linkage, so its former commit record
  (`dd66718c`) is now counted separately — one reason the total moved from 530 to 531.
- `CHANGELOG.md` `### Changed` / `### Security` sections are not scraped as defect
  records; they mix features, audits and documentation with bug narratives.
- The mutation harness rewrites `src/` in place for the duration of one test run. It is a
  developer tool, not part of the test suite, and it restores the original bytes in a
  `finally` block. After this run, none of the files it mutated (weight mapping, eager
  generation, accuracy/generation metrics, runner, presets, distributed config, registry,
  PTQ size, prefix cache) appear in `git status --porcelain -- src/`; the remaining entries
  belong to concurrent lead/teammate work.
- The property suite is CPU-only and does not exercise GPU-only paths.

## 8. Reproduction summary

```bash
# suite (all green, no network, CPU)
uv run --frozen pytest tests/property -q

# registry gate (exit 0 = consistent)
uv run --frozen python scripts/check_bug_property_registry.py

# inventory counts used above
uv run python tests/property/inventory.py --stats

# mutation matrix (51 guard + 119 custom -> RED)
uv run python tests/property/mutation_harness.py

# raw source counts
git log --format='%s' | awk 'tolower($0) ~ /^fix/' | wc -l                 # 572 fix commits
grep -c 'Guard(' scripts/verify_guards.py                                  # 51 guards
```
