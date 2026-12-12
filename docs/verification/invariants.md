# Implicit Invariants: Catalog, Proofs, and Counterexamples

Scope: the invariants that the KV caches, paged block allocator/manager,
continuous-batching scheduler, sampling pipeline, runtime registry/factory and
checkpoint format rely on but do not state as executable contracts. Every entry
below carries a status and an evidence command. Status is deliberately narrow:

| Status                    | Meaning                                                                                                                                                                                                    |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `proved`                  | Finite-state exhaustive enumeration over the declared alphabet/state bound, or a written algebraic/inductive proof whose preconditions are listed. Backed by executable checkers in `tests/verification/`. |
| `tested`                  | Property/constructed-search sampling only. **Not** a proof; it cannot rule out an untested input.                                                                                                          |
| `counterexample -> fixed` | A minimal failing input was found, reported, fixed in `src/`, and pinned by a regression test. Current status is pass; this is not a proof of the fixed code.                                              |
| `unproven`                | Known to be assumed but neither proved nor exhaustively checked; either a precondition on callers or a known gap. Never presented as proved.                                                               |

No invariant in this report is described as "verified" without a command that
can be re-run. The two defects found are catalogued in
[Counterexamples](#counterexamples).

## Reproduction

```bash
# The complete verification suite (CPU only, no network, no GPU required).
uv run --frozen pytest tests/verification -q

# Per-file evidence.
uv run --frozen pytest tests/verification/test_exhaustive_block_allocator.py -q
uv run --frozen pytest tests/verification/test_exhaustive_checkpoint.py -q
uv run --frozen pytest tests/verification/test_exhaustive_registry.py -q
uv run --frozen pytest tests/verification/test_exhaustive_scheduler.py -q
uv run --frozen pytest tests/verification/test_kv_cache_invariants.py -q
uv run --frozen pytest tests/verification/test_sampling_invariants.py -q
uv run --frozen pytest tests/verification/test_checkpoint_roundtrip.py -q
uv run --frozen pytest tests/verification/test_counterexamples.py -q
uv run --frozen pytest tests/verification/test_unproven_limits.py -q
# New round-4 domains.
uv run --frozen pytest tests/verification/test_training_step_invariants.py -q
uv run --frozen pytest tests/verification/test_distributed_invariants.py -q
uv run --frozen pytest tests/verification/test_quantization_invariants.py -q
uv run --frozen pytest tests/verification/test_streaming_data_invariants.py -q
# Round-5 domains.
uv run --frozen pytest tests/verification/test_export_invariants.py -q
uv run --frozen pytest tests/verification/test_serving_invariants.py -q
uv run --frozen pytest tests/verification/test_peft_state_invariants.py -q
uv run --frozen pytest tests/verification/test_checkpoint_retention_invariants.py -q
uv run --frozen pytest tests/verification/test_tokenizer_bpe_invariants.py -q
# Round-6 independent rechecks / ADR-derived invariants.
uv run --frozen pytest tests/verification/test_independent_rechecks.py -q
uv run --frozen pytest tests/verification/test_adr_derived_invariants.py -q
uv run --frozen pytest tests/verification/test_adr_limitation_closure.py -q
uv run --frozen pytest tests/verification/test_reproducibility.py -q
uv run --frozen pytest tests/verification/test_coverage_round10.py -q
uv run --frozen pytest tests/verification/test_coverage_round11.py -q
uv run --frozen pytest tests/verification/test_coverage_round12.py -q
uv run --frozen pytest tests/verification/test_coverage_round13.py -q
# Reproducibility: three independent processes with different hash seeds.
for seed in 0 1 12345; do PYTHONHASHSEED=$seed uv run --frozen pytest tests/verification; done
# Lead's round-3 guard regressions (referenced from the report, not modified here).
uv run --frozen pytest tests/core/test_cache_input_guards.py tests/inference/test_sampling_nonfinite_logits.py -q
```

Measured state at the time of writing: **176 passed** in the whole directory
(`uv run --frozen pytest tests/verification`), CPU-only, longest single test
~1.5 s. The suite is intentionally cheap because the exhaustive checkers use
tiny block/queue/name alphabets; the state spaces are chosen to be the smallest
ones that still reach every documented transition class.

## Summary

| Metric                                    | Count                                                       |
| ----------------------------------------- | ----------------------------------------------------------- |
| Invariants catalogued                     | 120                                                         |
| `proved`                                  | 68 (29 of them by finite-state/bounded exhaustive checkers) |
| `tested`                                  | 38                                                          |
| `counterexample -> fixed`                 | 14 entries covering 10 fixed defect classes (DEF-1..DEF-10) |
| `counterexample (open)`                   | 0                                                           |
| `unproven` / caller preconditions         | 0                                                           |
| Executable tests in `tests/verification/` | 176 (176 passed)                                            |

The exhaustively-checked model is a **bounded** one: operation sequences up to a
declared length over a declared alphabet, from the initial state, at a fixed
small size. That is a proof for the model, not for arbitrary sizes; the
size-uniform step is argued separately in [Proof notes](#proof-notes-p1-p27)
where it applies, and is not claimed otherwise.

## Index

### Dense KV cache — `src/llm/core/kv_cache.py`

| ID   | Statement                                                                                                                                                                                                                                                                                                            | Preconditions                                                                                                                      | Failure consequence                                                                                                                                                            | Evidence                                                                                                                                                                                                                                                                                                                              | Status                  |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| KV-1 | After successful updates with token counts `s_i`, `seq_len == sum(s_i)`; the returned view equals `torch.cat` of all `k_new`/`v_new` along the token axis and is the buffer's valid prefix.                                                                                                                          | Same batch size every update.                                                                                                      | Attention reads stale or missing K/V; outputs diverge from a no-cache forward.                                                                                                 | `test_kv_cache_invariants.py::test_dense_cache_view_equals_torch_cat_after_every_update`; proof P1.                                                                                                                                                                                                                                   | proved                  |
| KV-2 | `0 <= seq_len <= max_seq_len` always; an overflowing `update` raises `ValueError` and changes neither `seq_len` nor the buffer.                                                                                                                                                                                      | Input shapes valid.                                                                                                                | Silent context truncation or partial writes.                                                                                                                                   | `test_dense_cache_view_equals_torch_cat_after_every_update`, `::test_dense_cache_overflow_is_atomic`.                                                                                                                                                                                                                                 | proved                  |
| KV-3 | `reset()` sets `seq_len = 0`; the next `update` starts at position 0 and the returned view contains only the new tokens. Buffer contents are *not* zeroed.                                                                                                                                                           | —                                                                                                                                  | Stale tokens leak into a new request's view.                                                                                                                                   | `::test_dense_cache_reset_returns_to_the_empty_state`.                                                                                                                                                                                                                                                                                | proved                  |
| KV-4 | `update_at_indices` (scalar `start_pos`) writes exactly `[start, start + S)` on every named slot, leaves other slots untouched, does not advance `seq_len`, and returns the full `[B, max_seq_len]` buffer view.                                                                                                     | `start_pos >= 0`, `start_pos + S <= max_seq_len`.                                                                                  | Cross-slot corruption; callers assuming the return is trimmed over-read stale rows.                                                                                            | `::test_dense_cache_update_at_indices_scalar_path_contract`; LIMIT-KV-1.                                                                                                                                                                                                                                                              | proved                  |
| KV-5 | Mixed path (`S > 1`, position tensor): only each row's leading consecutive run starting at `position_ids[row, 0]` is written; padding is never written; overflow is computed from each row's own real end.                                                                                                           | Padding value 0 on trailing columns; real positions consecutive from the first.                                                    | A decode row clobbers cached position 0; a long prefill row spuriously overflows a short decode row.                                                                           | `::test_dense_cache_update_at_indices_mixed_batch_writes_only_real_runs`, `::test_dense_cache_update_at_indices_overflows_per_row_not_by_batch_max`.                                                                                                                                                                                  | proved                  |
| KV-6 | `FunctionalKVCache.update` returns exactly the tokens seen (no capacity padding), is bit-identical to the in-place cache's valid region, is atomic on overflow, and `reset` drops history.                                                                                                                           | Same batch size every update.                                                                                                      | Export graph carries padding; overflow half-appends history.                                                                                                                   | `::test_functional_cache_matches_the_in_place_cache_and_is_capacity_free`.                                                                                                                                                                                                                                                            | proved                  |
| KV-7 | `FunctionalKVCache.update` returns exactly the concatenation of the tensor objects supplied so far. Therefore the batch dimension must stay constant (a change raises in `torch.cat` BEFORE appending history/`seq_len`) and callers must treat previously supplied tensors as immutable (the history aliases them). | Caller contract: constant batch size; no mutation of previously supplied K/V tensors (a defensive clone would cost O(n) per step). | Changing the batch raises loudly with no partial append; mutating an earlier tensor silently changes later history — a documented precondition, not an immutability guarantee. | `test_unproven_limits.py::test_kv7_functional_cache_rejects_batch_size_change_before_appending`, `::test_kv7_functional_cache_history_aliases_supplied_tensors`; proof P11.                                                                                                                                                           | proved                  |
| KV-8 | Eager (non-compiled) calls to `update_at_indices` reject a negative int or tensor `start_pos` BEFORE writing.                                                                                                                                                                                                        | —                                                                                                                                  | Pre-fix, positions wrapped/no-oped and a caller could corrupt the cache without a positional error (DEF-3).                                                                    | `test_unproven_limits.py::test_def3_negative_start_pos_is_rejected_before_any_write`, `tests/core/test_cache_input_guards.py::test_dense_negative_scalar_start_pos_is_rejected_before_write`, `::test_dense_negative_tensor_start_pos_is_rejected_before_write`; proof P9.                                                            | counterexample -> fixed |
| KV-9 | The tensor `start_pos` guard also fires while `torch.compile` traces the graph: the compile branch lowers `start_pos >= 0` to `torch._check_tensor_all`, so a negative position raises `RuntimeError` inside the graph instead of wrapping.                                                                          | —                                                                                                                                  | Pre-fix, the tensor check was skipped under compilation (a host sync would break graph capture) and a negative tensor position wrapped exactly as the eager pre-fix path did.  | `test_unproven_limits.py::test_def3_compiled_tensor_position_is_rejected`, `::test_def3_real_compiled_graph_rejects_negative_positions`; lead tests `tests/core/test_cache_input_guards.py::test_dense_negative_tensor_start_pos_rejected_in_compiled_mode`, `::test_dense_negative_tensor_start_pos_rejected_through_torch_compile`. | counterexample -> fixed |

### Paged KV cache — `src/llm/core/paged_attention/paged_kv_cache.py`

| ID      | Statement                                                                                                                                                                                                                                                                                                      | Preconditions                                                                                                     | Failure consequence                                                                                                            | Evidence                                                                                                                                                                                                                                                                            | Status                  |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| PKV-1   | For every live sequence: `num_tokens` advances only on the layer-0 write, by exactly `S`; `num_tokens <= len(block_table) * block_size`; `len(block_table) >= ceil(num_tokens / block_size)`; all layer allocators are in lockstep.                                                                            | Layer 0 updated before the other layers in one forward step.                                                      | Wrong position offsets; attention reads unallocated or duplicated blocks.                                                      | `test_kv_cache_invariants.py::test_paged_cache_token_accounting_advances_once_per_step`, `::test_paged_cache_read_after_write_matches_a_reference_store`.                                                                                                                           | proved                  |
| PKV-2   | `get(seq, start, end, layer)` returns exactly tokens `[start, end)` for that layer; it raises `ValueError` for negative start, `end > num_tokens`, `start >= end`, and for a missing sequence.                                                                                                                 | —                                                                                                                 | Attention reads the wrong token range or silently returns an empty slice.                                                      | `::test_paged_cache_get_bounds_and_free_semantics`, `::test_paged_cache_read_after_write_matches_a_reference_store`.                                                                                                                                                                | proved                  |
| PKV-3   | Block accounting: free / referenced / pinned blocks partition the pool; `ref_count[b]` equals the number of live table entries naming `b`; per-layer allocator states are identical; prefix pins equal the cache entries' block snapshots.                                                                     | No external mutation of `get_block_table`'s live list.                                                            | Block leak, use-after-free of K/V, or cross-layer write divergence.                                                            | `::test_paged_cache_read_after_write_matches_a_reference_store` (re-derived every step); DEF-1.                                                                                                                                                                                     | counterexample -> fixed |
| PKV-4   | A prefix-cache entry only names blocks that are still allocated; staging an entry while its owner is alive never raises, even after every replayer has finished.                                                                                                                                               | Entry registered by a live sequence (engine path).                                                                | Third identical prompt raised `ValueError`, livelocked the engine, leaked refcounts (DEF-1).                                   | `test_counterexamples.py::test_def1_replay_after_replayer_release_reuses_the_pinned_prefix`, `::test_def1_engine_repeated_prompt_after_replayer_release_does_not_livelock`.                                                                                                         | counterexample -> fixed |
| PKV-5   | `PagedKVCache.update` rejects a `k_new`/`v_new` batch dimension != 1 and mismatched k/v shapes BEFORE mutating the block table/token count.                                                                                                                                                                    | One row per `seq_id` (in-tree callers pass `k[b : b + 1]`, P10).                                                  | Pre-fix, the broadcast `RuntimeError` arrived after `extend_sequence`/`allocate_sequence` had already advanced state (DEF-4a). | `test_unproven_limits.py::test_def4_multi_row_update_is_rejected_before_any_state_change`, `tests/core/test_cache_input_guards.py::test_paged_multi_row_update_is_rejected_before_any_state_change`, `::test_paged_mismatched_k_and_v_shapes_are_rejected_before_any_state_change`. | counterexample -> fixed |
| PKV-6   | `PrefixCache` holds at most `max_prefixes` entries; re-adding an existing hash never evicts another entry; an LRU eviction returns the evicted hash and releases its pins; `free` drops the freed sequence's own entry (and only that entry) before releasing blocks, and is idempotent for unknown sequences. | —                                                                                                                 | Pinned blocks leak for the cache lifetime, or a stale entry is replayed.                                                       | `test_kv_cache_invariants.py::test_prefix_cache_lru_bound_and_pin_accounting`, `::test_paged_cache_get_bounds_and_free_semantics`.                                                                                                                                                  | proved                  |
| PKV-7   | A layer-N write in one step uses the same token count `S` as that step's layer-0 write; `free` clears the step bookkeeping.                                                                                                                                                                                    | Decoder-level contract; in-tree every layer receives the same `attn_mask` and derives the same real length (P10). | Pre-fix, a mismatching `S` silently left the first layer-N token unwritten and shifted the rest (DEF-4b).                      | `test_unproven_limits.py::test_def4_mismatched_layer_token_count_is_rejected_before_write`, `tests/core/test_cache_input_guards.py::test_paged_later_layer_with_a_different_token_count_is_rejected`.                                                                               | counterexample -> fixed |
| PAGED-1 | `paged_attention_forward` over a scrambled `block_tables` order equals dense attention over the same logical tokens: causal for a multi-token prefill, full cached context for a decode row.                                                                                                                   | Physical block ids valid; `seq_len <= len(table)*block_size`; `block_size` matches the cache layout.              | A wrong logical→physical mapping or a broken causal mask silently changes attention output.                                    | `test_adr_derived_invariants.py::test_paged_1_paged_attention_matches_dense_reference_on_scrambled_blocks`; ADR-004; LIMIT-ATTN-1.                                                                                                                                                  | tested                  |
| ATTN-2  | `paged_attention_forward` matches a dense per-row reference for GQA (`num_heads % num_kv_heads == 0`), a mixed prefill+decode batch (padded decode rows), and a partial last block.                                                                                                                            | Valid block tables; `query_lens` marks real query rows; padded rows are masked by the caller.                     | GQA head mapping or mixed-batch causal masking silently changes attention for decode rows.                                     | `test_adr_limitation_closure.py::test_attn_2_gqa_and_mixed_prefill_decode_match_dense_reference`; ADR-004; LIMIT-ATTN-1.                                                                                                                                                            | tested                  |

### Block allocator / manager — `src/llm/core/paged_attention/block_allocator.py`, `block_manager.py`

| ID   | Statement                                                                                                                                                                                                                                                                                  | Preconditions                                                                          | Failure consequence                                                                                                                                                | Evidence                                                                                                                                                                                                                                      | Status                  |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| BA-1 | Free, referenced and pinned blocks are disjoint and cover `[0, num_blocks)`; the free list has no duplicates; ref/pin counts are `>= 1`.                                                                                                                                                   | —                                                                                      | Double allocation, lost blocks, corrupted capacity arithmetic.                                                                                                     | `test_exhaustive_block_allocator.py::test_block_allocator_matches_the_reference_over_every_operation_sequence` (all 11^4 sequences).                                                                                                          | proved                  |
| BA-2 | `allocate`/`allocate_n` take the left-most free block and set refcount 1 atomically; `fork` adds one reference (and may start the first reference on a pinned block); `pin` keeps a block allocated without making it look shared; `unpin` frees only when no reference and no pin remain. | —                                                                                      | COW spiral on every decode step; freed-while-pinned use-after-free.                                                                                                | Same checker, plus `::test_block_allocator_pin_cycle_keeps_blocks_allocated_without_sharing`.                                                                                                                                                 | proved                  |
| BA-3 | Failed operations are atomic: OOM `allocate`/`allocate_n`/`copy_on_write`, `free`/`fork`/`pin` of an unallocated block, and `unpin` of an unpinned block raise and leave the allocator byte-identical.                                                                                     | —                                                                                      | Half-mutated accounting after a rejected request.                                                                                                                  | Same checker (state compared before/after every failing transition).                                                                                                                                                                          | proved                  |
| BA-4 | The free list is FIFO; COW of a shared block allocates the left-most free block, decrements the old refcount, and returns the block to the list only when unpinned and unreferenced.                                                                                                       | —                                                                                      | Capacity drift; a block freed twice or pinned forever.                                                                                                             | Same checker, plus `::test_block_allocator_pin_cycle_keeps_blocks_allocated_without_sharing`.                                                                                                                                                 | proved                  |
| BM-1 | Manager operations preserve per-layer lockstep, unique ids within one table, and `ceil(num_tokens / block_size) <= len(table)`; `allocate_sequence`/`extend_sequence` fail all-or-nothing and roll back every layer.                                                                       | —                                                                                      | Layers disagree; freeing a table raises "not allocated".                                                                                                           | `::test_block_manager_matches_the_reference_over_every_operation_sequence` (all 16^3), `::test_block_manager_lifecycle_scan_depth_four` (all 10^4 lifecycle sequences), `::test_block_manager_oom_duplicate_and_bad_prefix_paths_are_atomic`. | proved                  |
| BM-2 | `ref_count[b]` equals the number of table entries naming `b` for every successful operation; `cow_block` hands the caller a fresh detached block and decrements the old one exactly once.                                                                                                  | Caller remaps the table entry after a shared COW (as `_copy_on_write_if_shared` does). | Under-counting pins blocks that are still read; over-counting leaks them.                                                                                          | Same manager checkers (the checker performs the caller remap, mirroring the only production caller).                                                                                                                                          | proved                  |
| BM-3 | Pin/unpin are all-or-nothing across every layer and block; a pinned block survives the free of its last sequence reference and can still be forked by a replay.                                                                                                                            | —                                                                                      | Prefix facade loses its physical blocks while the entry still names them.                                                                                          | `::test_block_manager_pin_blocks_survive_sequence_free`, manager scans.                                                                                                                                                                       | proved                  |
| BM-4 | `allocate_sequence_shared_prefix` validates every block on every layer (and duplicate ids) **before** forking; a failure forks nothing.                                                                                                                                                    | —                                                                                      | Partial fork leaked refcounts / diverged layers (DEF-2).                                                                                                           | `test_counterexamples.py::test_def2_bad_prefix_is_rejected_before_any_block_is_forked`, `test_exhaustive_block_allocator.py::test_block_manager_oom_duplicate_and_bad_prefix_paths_are_atomic`.                                               | counterexample -> fixed |
| BM-5 | For every state reachable by PUBLIC manager operations, `extend_sequence`/`cow_block` cannot fail on a later layer after an earlier layer mutated (per-layer lockstep).                                                                                                                    | BM-1 lockstep, proved by induction (P7) and checked exhaustively.                      | If lockstep is violated by direct allocator mutation, the missing rollback leaks a table block and diverges layers; that state is unreachable from the public API. | Manager exhaustive scans; `test_unproven_limits.py::test_limit_bm1_public_operations_never_expose_the_rollback_gap`, `::test_limit_bm1_partial_extension_requires_breaking_layer_lockstep`.                                                   | proved                  |

### Scheduler / slots / engine — `src/llm/serving/scheduler.py`, `batch_engine.py`

| ID     | Statement                                                                                                                                                                                                                                              | Preconditions                                                                                    | Failure consequence                                                                               | Evidence                                                                                                                                                | Status                  |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| SLOT-1 | `free_slots` and the set of assigned slots partition `[0, total)`; distinct request ids never share a slot; `allocate` is idempotent for an existing id; `free` returns the slot and an unknown free is a no-op.                                       | —                                                                                                | Two requests share K/V; a freed slot is lost forever.                                             | `test_exhaustive_scheduler.py::test_slot_allocator_matches_the_reference_over_every_operation_sequence` (all 7^4 sequences, exact reference model).     | proved                  |
| SLOT-2 | Exhaustion raises `NoFreeSlotsError` without mutating the mapping or the free set.                                                                                                                                                                     | —                                                                                                | Admission continues while the pool is empty.                                                      | Same checker.                                                                                                                                           | proved                  |
| SCH-1  | `schedule` never exceeds `max_batch_size`, promotes waiting sequences FIFO, sets `RUNNING`, filters `FINISHED` sequences out of `running`, and returns a copy (mutating it cannot change scheduler state).                                             | —                                                                                                | Over-admission; a finished request is promoted again; a caller accidentally drops live sequences. | `::test_scheduler_matches_the_reference_over_every_operation_sequence` (all 8^4 sequences), `::test_schedule_never_promotes_a_finished_sequence_again`. | proved                  |
| SCH-2  | Adding at `max_waiting` raises `QueueFullError` before enqueueing; the queue depth never exceeds the bound.                                                                                                                                            | —                                                                                                | Unbounded waiting memory under load.                                                              | Scheduler exhaustive checker; `::test_add_sequence_if_not_conflicting_contract`.                                                                        | proved                  |
| SCH-3  | A sequence is in at most one of waiting/running; `remove` is idempotent and returns the removed sequence; `clear` empties both queues; `get_sequence` searches running before waiting.                                                                 | —                                                                                                | A sequence is double-removed or lost, leaking a slot.                                             | Scheduler exhaustive checker.                                                                                                                           | proved                  |
| SCH-4  | The duplicate-id guard rejects a different request reusing a live id, permits the same logical content re-add via `matches`, and lets a finished holder's id be reused; under concurrent adds the capacity bound holds and accepted adds are retained. | Engine passes its content matcher.                                                               | Two distinct requests share one KV slot; double-add contract breaks.                              | `::test_add_sequence_if_not_conflicting_contract`, `::test_concurrent_adds_respect_the_waiting_capacity`.                                               | tested                  |
| ENG-1  | Every finish path releases the request's KV slot: max-new-tokens, EOS/stop (finish outside a step), abandoned stream (generator `finally`), and forward failure.                                                                                       | —                                                                                                | `NoFreeSlotsError` after `max_batch_size` requests; engine wedged.                                | `::test_engine_returns_every_kv_slot_across_finish_paths` (normal / stop / abandoned).                                                                  | tested                  |
| ENG-2  | With paged attention + prefix cache, a repeated prompt after a replayer has finished does not raise in `_lock_step_pre`, does not stop the owner from decoding, and leaves no leaked block/refcount.                                                   | `use_paged_attention=True` **and** `enable_prefix_cache=True` (both opt-in; see the note below). | Engine livelock, block leak, possible cross-request K/V reuse (DEF-1).                            | `test_counterexamples.py::test_def1_engine_repeated_prompt_after_replayer_release_does_not_livelock`.                                                   | counterexample -> fixed |

Default serving configuration note: `ServingConfig.use_paged_attention` and
`ServingConfig.enable_prefix_cache` both default to `False`. DEF-1/DEF-2 are
opt-in-path defects, not regressions of the default dense serving path.

### Registry / model factory — `src/llm/runtime/registry.py`, `model_factory.py`

| ID    | Statement                                                                                                                                                                                                              | Preconditions                             | Failure consequence                                                                                     | Evidence                                                                                                                                                                                      | Status |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| REG-1 | Duplicate `register` raises `ValueError` and leaves the existing binding and namespace unchanged; `replace` is the explicit override.                                                                                  | —                                         | Two plugins silently shadow each other.                                                                 | `test_exhaustive_registry.py::test_registry_matches_the_reference_over_every_operation_sequence` (all 11^4 sequences), `::test_duplicate_register_is_rejected_without_mutating_the_registry`. | proved |
| REG-2 | `get` returns the exact registered object (identity), `names()` is sorted and independent of insertion order, `__contains__` matches membership, unknown names raise with the sorted available list.                   | —                                         | Factories build the wrong plugin; error messages mislead.                                               | Registry exhaustive checker, duplicate-register test.                                                                                                                                         | proved |
| REG-3 | `reset_for_testing` returns the registry to the cold state (empty, `_warmed = False`, no re-entrancy marker); the next read re-runs the bootstrap.                                                                     | —                                         | Tests or reloads see a permanently empty registry.                                                      | `::test_warmup_runs_once_on_success_and_is_retried_after_failure`.                                                                                                                            | proved |
| REG-4 | Lazy warm-up runs at most once after success; a warm-up that raises is not marked complete and is retried; a bootstrap may re-enter its own registry; concurrent cold readers wait and observe the completed registry. | Warm-up is restartable (see LIMIT-REG-1). | A partially populated registry is served as complete; a re-entrant read deadlocks.                      | `::test_warmup_runs_once_on_success_and_is_retried_after_failure`, `::test_warmup_is_reentrant_on_the_bootstrap_thread`, `::test_concurrent_cold_reads_observe_the_completed_registry`.       | tested |
| FAC-1 | `ModelFactory.build` resolves through `MODEL_REGISTRY`; every call constructs a new instance; unknown names raise; non-decoder builders receive the kwargs shaped by their signature, not decoder kwargs.              | Entry-point bootstrap ran.                | Shared instances leak state across requests; third-party builders get wrong kwargs.                     | `::test_model_factory_returns_independent_instances_and_rejects_unknown_names`.                                                                                                               | tested |
| FAC-2 | `ModelFactory.from_config(model_type=...)` resolves the builder through `MODEL_REGISTRY` (decoder included); replacing the `"decoder"` entry changes the constructed object.                                           | —                                         | A plugin override would be silently ignored (round-1 claim; the claim was WRONG, corrected in round 2). | `test_unproven_limits.py::test_limit_fac1_from_config_does_route_through_the_model_registry`; proof P8.                                                                                       | proved |

### Checkpoint format — `src/llm/checkpoint/format.py`

| ID   | Statement                                                                                                                                                                                                                                                                                             | Preconditions | Failure consequence                                                                     | Evidence                                                                                                                                                                                      | Status |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| CK-1 | Path resolution is spelling-invariant: bare stem, `.pt`, `.safetensors`, `.meta.json`, `.extra_state.pt` all resolve to the same four paths; re-resolving any of them is idempotent; dotted stems are preserved; only one recognised suffix is stripped and an unrecognised suffix stays in the stem. | —             | Migration writes a trio the loader cannot find; `--in-place` deletes the only copy.     | `test_exhaustive_checkpoint.py::test_suffix_resolution_is_spelling_invariant_and_idempotent` (5 stems × 5 spellings × 4 paths).                                                               | proved |
| CK-2 | Presence semantics: no split sidecar + no legacy -> `None`; legacy only -> legacy payload (with `DeprecationWarning`); 1-2 split sidecars -> `CheckpointIncompleteError`; complete trio -> payload; the split layout is authoritative over a coexisting legacy file.                                  | —             | Silent fallback to scratch after a crash mid-save; stale pre-migration weights resumed. | `::test_presence_matrix_matches_the_documented_load_semantics` (all 2^4 combinations × 5 spellings), `test_checkpoint_roundtrip.py::test_legacy_checkpoint_loads_with_a_deprecation_warning`. | proved |
| CK-3 | Save -> load round-trips model weights, epoch/loss/best_loss/model_config, optimizer/scheduler/scaler/extra state and `format_version`; absent optional meta fields map to `loss=None`, `best_loss=inf`, `model_config=None`, `llm_version=None`.                                                     | Same stem.    | Resumed run silently trains a different model or forgets optimizer state.               | `test_checkpoint_roundtrip.py::test_save_load_roundtrip_preserves_weights_metadata_and_training_state`, `::test_missing_optional_meta_fields_have_the_documented_defaults`.                   | proved |
| CK-4 | The three sidecars must share `save_id` and `epoch` (where stamped); a mismatch raises `ValueError` naming the inconsistent pair. Missing stamps are accepted for backward compatibility.                                                                                                             | —             | Fresh weights paired with stale optimizer/epoch resume.                                 | `test_exhaustive_checkpoint.py::test_cross_sidecar_stamp_mismatches_are_rejected`, `test_checkpoint_roundtrip.py::test_partial_sidecar_corruption_raises_instead_of_loading_scratch`.         | proved |
| CK-5 | `_CONFIG_COMPAT_FIELDS` and `_LEGACY_VALUE_FOR_ABSENT_FIELD` are the same set; a missing shape field is uninformative (skipped), a missing behavioural field is compared against the historical default, and a field missing from the current config is ignored.                                      | —             | Resume into a different architecture function with matching shapes.                     | `::test_model_config_compat_fields_and_absent_field_semantics` (every field, all four presence cases).                                                                                        | proved |
| CK-6 | Writes are atomic: no `.tmp` residue after success and every final file is complete/parseable; a crash between temp write and rename leaves the old target intact.                                                                                                                                    | —             | Torn weights/meta pair after power loss.                                                | `test_checkpoint_roundtrip.py::test_saves_are_atomic_and_leave_no_tmp_files`; the crash half is argued, not injected (LIMIT-CK-1).                                                            | tested |
| CK-7 | Retention discovers exactly the four `epoch_<N>` sidecar spellings and ignores `.tmp`, unknown extensions and other files.                                                                                                                                                                            | —             | Old snapshots pile up forever, or live snapshots are deleted.                           | `::test_epoch_snapshot_discovery_matches_the_retention_regex`.                                                                                                                                | proved |

### Sampling — `src/llm/generation/sampling.py`

| ID    | Statement                                                                                                                                                                                                                                                                                                                                                 | Preconditions                                            | Failure consequence                                                                                                                                          | Evidence                                                                                                                                                                                                                                                                                              | Status                  |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| SMP-1 | `sampling_probs` returns a non-negative distribution summing to 1 for finite logits with at least one finite entry; distribution math runs in float32, so fp16 logits do not overflow at small temperatures.                                                                                                                                              | `temperature > 0` and finite; at least one finite logit. | `multinomial` raises late with a message naming neither temperature nor dtype; wrong draw.                                                                   | `test_sampling_invariants.py::test_sampling_probs_is_normalised_over_the_whole_finite_grid`, `::test_half_precision_logits_do_not_overflow_at_a_small_temperature`; proof P3.                                                                                                                         | proved                  |
| SMP-2 | Top-k is a threshold filter: support is exactly `{i : logit_i >= k-th largest logit}`; ties at the threshold all survive (so support can exceed `k`); `k >= vocab` is a no-op; `k == 1` is the argmax set.                                                                                                                                                | `top_k >= 1` (or `None`).                                | More/fewer tokens reachable than the caller believes.                                                                                                        | `::test_top_k_support_matches_the_threshold_reference`, `::test_top_k_at_or_above_vocab_is_a_no_op_and_1_picks_the_argmax`.                                                                                                                                                                           | proved                  |
| SMP-3 | Top-p support is the smallest descending-probability prefix whose cumulative mass reaches `top_p` (first token always kept); `top_p >= 1`/`None` disables the filter; `top_p -> 0+` keeps the argmax.                                                                                                                                                     | `0 < top_p` not NaN.                                     | Nucleus sampling silently disabled or arbitrary truncation.                                                                                                  | `::test_top_p_support_matches_the_independent_reference`, `::test_top_p_boundaries_are_documented`.                                                                                                                                                                                                   | proved                  |
| SMP-4 | Parameter domain: `temperature` must be finite and `> 0` in `sampling_probs` (0 is the greedy branch in `sample_next_token`); `top_k >= 1`; `top_p` finite and `> 0` (NaN rejected, `+inf` is a no-op); repetition/frequency/presence coefficients finite and repetition `> 0`; logit-bias values finite. Guards fire before the empty-history shortcuts. | —                                                        | Silent uniform/anti-greedy/NaN distributions; invalid coefficient accepted when the history is empty.                                                        | `test_sampling_invariants.py` guard tests (temperature, top_k, top_p, penalties, logit_bias), `::test_sample_next_token_accepts_zero_temperature_as_greedy`.                                                                                                                                          | proved                  |
| SMP-5 | Repetition penalty: for `p > 1`, a seen positive logit is divided by `p` (strictly decreases) and a seen negative logit is multiplied by `p` (strictly decreases); `0 < p < 1` reverses the direction; unseen logits are unchanged; frequency is linear in count; presence is flat; the fused `apply_penalties` equals the chained helpers.               | —                                                        | Penalty applied in the wrong direction or lost in the fused hot path.                                                                                        | `::test_fused_penalties_equal_the_chained_helpers`, `::test_repetition_penalty_is_strictly_monotone_for_seen_positive_logits`, `::test_repetition_penalty_is_strictly_monotone_for_seen_negative_logits`, `::test_no_op_penalties_return_the_input_tensor_unchanged`; proof P6.                       | proved                  |
| SMP-6 | Out-of-vocabulary ids are dropped by every penalty helper; string logit-bias keys are coerced via `int()` and unparsable keys/ids are dropped without raising.                                                                                                                                                                                            | —                                                        | `torch.gather` index error or a biased impossible token.                                                                                                     | `::test_out_of_vocab_ids_are_ignored_by_every_penalty`.                                                                                                                                                                                                                                               | proved                  |
| SMP-7 | Non-finite logits are rejected before a token is emitted (NaN/+inf raise; an all-`-inf` row raises), while a `-inf` mask ENTRY is a legal, zero-mass sentinel.                                                                                                                                                                                            | —                                                        | Pre-fix: greedy silently returned token 0 for NaN/`+inf`/all-`-inf` rows, sampling died later in `torch.multinomial`, `sampling_probs` returned NaN (DEF-5). | `test_unproven_limits.py::test_def5_non_finite_logits_are_rejected_and_inf_masks_are_allowed`, `tests/inference/test_sampling_nonfinite_logits.py::test_greedy_sampling_refuses_non_finite_logits`, `::test_sampling_probs_refuses_non_finite_logits`, `::test_minus_inf_masks_are_still_sampleable`. | counterexample -> fixed |
| SMP-8 | `mask_undecodable_logits` masks exactly ids `>= tokenizer_vocab_size`, works on 1-D and batched logits, and is a no-op for `None`/`>= vocab`; after masking, the distribution's mass is confined to decodable ids.                                                                                                                                        | `tokenizer_vocab_size >= 1`.                             | Sampling an id the tokenizer cannot decode -> `KeyError` mid-stream.                                                                                         | `::test_mask_undecodable_logits_bounds_the_support`; LIMIT-SMP-2.                                                                                                                                                                                                                                     | proved                  |

### Training step — `src/llm/training/tasks/lm_task.py`

| ID      | Statement                                                                                                                                                                                                                                | Preconditions                                       | Failure consequence                                                                                                                                                                                                           | Evidence                                                                                                      | Status |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------ |
| TRAIN-1 | `LanguageModelingTask.train_step` returns `CE(logits[..., :-1, :], labels[..., 1:], ignore_index=-100)` as a finite scalar; `metrics["ppl"] == exp(loss)`; a single-token sequence raises `ValueError` instead of returning a zero loss. | `input_ids`/`labels` same shape `[B, S]`, `S >= 2`. | Without the shift the model can minimise loss by copying the current token; without `ignore_index=-100` padding enters the denominator and deflates the loss / inflates PPL; a silent 0 on `S == 1` hides a degenerate batch. | `test_training_step_invariants.py::test_lm_loss_equals_shifted_cross_entropy_with_ignored_labels`; proof P15. | proved |

### Distributed layouts and gradient clipping — `src/llm/training/distributed/`

| ID     | Statement                                                                                                                                                                                                                                                                                                                             | Preconditions                                                                                          | Failure consequence                                                                                                          | Evidence                                                                                                  | Status |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------ |
| DIST-1 | `tp_dp_layout(world_size, tp_size, rank)`: for `tp_size` dividing the world, `(dp_rank, tp_rank) = divmod(rank, tp_size)` is a bijection onto the `[DP][TP]` grid; `tp_size <= 0` means one TP group over the whole world; a non-divisor / oversized `tp_size` raises before any mapping.                                             | Positive `world_size`.                                                                                 | Two ranks share a TP/DP coordinate (duplicate work / wrong collective membership) or a rank silently lands outside the grid. | `test_distributed_invariants.py::test_tp_dp_layout_is_a_bijection_and_rejects_invalid_shapes`; proof P12. | proved |
| DIST-2 | `three_d_layout` maps every rank bijectively to `[DP][PP][TP]` via `rank = ((dp*PP + pp)*TP + tp)`; extents `None/0/negative` collapse to 1; a product that does not tile the world raises.                                                                                                                                           | Positive `world_size`.                                                                                 | Ranks disagree on the 3D grid; some coordinate is empty or duplicated.                                                       | `::test_three_d_layout_is_a_bijection_and_rejects_non_tiling_grids`; proof P12.                           | proved |
| DIST-3 | `three_d_groups` returns three group families (TP, PP, DP) that each partition `range(world_size)` exactly once with the documented sizes/counts; `three_d_rank_groups` returns exactly the family members containing the rank and matches the coordinates.                                                                           | Same tiling precondition as DIST-2.                                                                    | A rank joins two groups of one axis or none; collectives exchange the wrong shards.                                          | `::test_three_d_groups_partition_every_axis_and_match_rank_membership`; proof P12.                        | proved |
| DIST-4 | ZeRO ownership `owner(flat_index) = flat_index % world_size` partitions the flat parameter list; per-rank shard sizes differ by at most one.                                                                                                                                                                                          | `world_size >= 1`.                                                                                     | Optimizer state is duplicated or a parameter is owned by no rank (never updated / never saved).                              | `::test_zero_owner_round_robin_is_a_balanced_partition`; proof P12.                                       | proved |
| DIST-5 | `clip_grad_norm_tp(model, max_norm, group=None)` returns the pre-clip full-model L2 norm; above the threshold every gradient is multiplied by `max_norm / (norm + eps)` so the post-clip norm is `< max_norm`; below it gradients are untouched; a non-finite gradient makes the returned norm non-finite (the engine's skip signal). | `group=None` / single process (the TP all-reduce path is not exercised); no optimizer step in between. | Different ranks clip by different local norms (TP drift) or a diverged step is not detected.                                 | `::test_clip_grad_norm_tp_matches_the_single_process_reference`; proof P12.                               | proved |

### Parallelism — `src/llm/training/distributed/pipeline.py`

| ID   | Statement                                                                                                                                                                                                                                                                                                                                                                            | Preconditions                                                                                                         | Failure consequence                                                                                                 | Evidence                                                                                                                                                                                     | Status                  |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| PP-1 | `pp_dp_layout(world_size, pp_size, rank)`: for a positive `pp_size` dividing the world, `(dp_rank, pp_rank) = divmod(rank, pp_size)` is a bijection onto the row-major `[DP][PP]` grid; `pp_size <= 0` means one pipeline group over the whole world; oversized/non-dividing sizes raise before mapping.                                                                             | Positive `world_size`.                                                                                                | Ranks share a pipeline coordinate or fall outside the grid; P2P links and gradient averaging target the wrong rank. | `test_coverage_round10.py::test_pp_1_pp_dp_layout_is_a_bijection_and_rejects_invalid_shapes`; proof P23.                                                                                     | proved                  |
| PP-2 | `partition_decoder_model(model, num_stages)` partitions the transformer blocks exactly once in original order (same block objects); stage sizes differ by at most one; stage 0 shares the embedding and the last stage shares final_norm/lm_head; unsupported models raise `NotImplementedError`.                                                                                    | DecoderModel-family, non-ALiBi, non-flash-attention.                                                                  | A duplicated/omitted layer or a stage-local copy of embedding/head breaks pipeline parity with serial training.     | `::test_pp_2_partition_decoder_model_covers_layers_once_and_shares_edges`; proof P24.                                                                                                        | proved                  |
| PP-3 | `lm_shift_loss` rejects an invalid accumulation scale (must be finite and `> 0`) and a batch whose shifted labels are all ignored (`-100`) by explicit label/scale checks before cross-entropy; a healthy loss is scaled exactly once. It deliberately does not use `isfinite(loss)` (torch pipeline metadata inference calls the loss with empty targets whose logits are all NaN). | `labels` shape `[B,S]`, criterion uses `ignore_index=-100`, `scale` finite and `> 0`; logits finite for real batches. | A NaN loss enters backward/logging silently (DEF-9); the serial LM task path rejects non-finite loss.               | `test_coverage_round11.py::test_pp_3_pipeline_loss_rejects_all_ignored_targets_and_nonpositive_scale`; lead's `tests/training/distributed/test_pipeline_loss_guards.py` (6 tests, guard 48). | counterexample -> fixed |

### FSDP/compile state-dict normalization — `src/llm/training/distributed/parallel.py`

| ID      | Statement                                                                                                                                                                                                                                                                                                                             | Preconditions                                                                         | Failure consequence                                                                                                            | Evidence                                                                                                                                                                     | Status                  |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| STATE-1 | `_strip_compile_prefix`/`_align_state_dict_keys` normalize the ``_orig_mod.`` namespace value-preservingly: strip removes the prefix when any key has it (mixed dicts normalize as a whole), align adds it exactly when the expected-key namespace has it, and strip∘align returns the plain namespace; empty dicts are fixed points. | No two source keys collapse to the same destination key.                              | FSDP resume misses every key (or loads ``_orig_mod.*`` keys into a plain module) while the checkpoint looks present.           | `test_coverage_round11.py::test_state_1_compile_prefix_and_expected_key_alignment_are_namespace_bijections`; proof P26.                                                      | proved                  |
| STATE-2 | `_strip_peft_adapter_state` renames ``...base_layer.`` to the plain path, drops ``lora_*`` adapter tensors, preserves unrelated keys/values, returns a non-PEFT dict unchanged and is idempotent.                                                                                                                                     | Adapter deltas live in the PEFT sidecar (the documented contract).                    | A PEFT-wrapped checkpoint cannot be loaded by ``llm serve`` / plain rebuild, or adapter tensors are mistaken for base weights. | `::test_state_2_peft_adapter_state_strip_is_precise_and_idempotent`; proof P27.                                                                                              | proved                  |
| STATE-3 | When a state dict contains both `_orig_mod.a` and `a` (mixed compiled/uncompiled spellings of one key), namespace normalization raises `ValueError` naming the conflicting key instead of silently selecting one value; unique mixed namespaces (no logical collision) still normalize.                                               | Uniform or collision-free mixed namespace.                                            | A checkpoint value is silently dropped: loading succeeds while a weight is missing (DEF-10).                                   | `test_coverage_round12.py::test_state_3_mixed_compile_namespace_collision_fails_loud`; lead's `tests/training/distributed/test_state_dict_namespace.py` (4 tests, guard 49). | counterexample -> fixed |
| STATE-4 | Composition `strip_peft_adapter_state(strip_compile_prefix(state))` recovers the plain base keys/values for a compiled PEFT state dict; empty and adapter-only dicts normalize to `{}` without KeyError; both helpers are idempotent on normalized input.                                                                             | The documented PEFT contract (adapter deltas in the sidecar); no namespace collision. | A compiled PEFT checkpoint cannot be rebuilt into the plain base state, or normalization drops base keys.                      | `::test_state_4_compile_and_peft_normalization_compose`.                                                                                                                     | tested                  |

### Quantization — `src/llm/quantization/`

| ID      | Statement                                                                                                                                                                                                                                                                                                                                             | Preconditions                                                                                           | Failure consequence                                                                                                            | Evidence                                                                                                                | Status |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- | ------ |
| QUANT-1 | `FakeQuantize` output is `clamp(round(x/scale), -qmax, qmax) * scale`: same shape, on the scale lattice, `abs(out) <= qmax*scale`, `abs(out - x) <= scale/2` where clamping is inactive, and clamped outliers map to exactly `+/-qmax*scale`. Per-channel/static scales broadcast on their channel axis; a scale length mismatching that axis raises. | Finite input and finite positive scale.                                                                 | Off-lattice or unclamped values silently distort weights/activations; a wrong broadcast quantizes the wrong axis.              | `test_quantization_invariants.py::test_fake_quant_output_is_on_the_lattice_and_respects_the_rounding_bound`; proof P13. | proved |
| QUANT-2 | Dynamic scale is `absmax/qmax` per tensor and `(amax_over_other_dims/qmax).clamp_min(1e-8)` per channel; it is finite and positive; an all-zero input or channel quantizes to zero (no `0/0` NaN); only 4/8 bits are accepted.                                                                                                                        | Finite input.                                                                                           | NaN scales propagate into the whole model; zero rows explode/lose the zero point.                                              | `::test_fake_quant_dynamic_scale_formula_and_zero_floor_are_safe`; proof P13.                                           | proved |
| QUANT-3 | AWQ `_group_quantize_dequant` partitions every row's `[0, in_features)` into consecutive groups exactly once (including non-dividing sizes and `-1`/oversized per-channel); output has the input shape, is finite and on each group's scale lattice, with per-element rounding error `<= scale/2`.                                                    | Finite weights, `bits in {4, 8}`, `group_size == -1` or positive.                                       | Dropped trailing columns (measured pre-fix: 4/100 columns zeroed), or a scale-search error that does not match packed storage. | `::test_group_quantize_dequant_covers_every_column_and_rounds_within_half_a_scale`; proof P13.                          | proved |
| QUANT-4 | AWQ `_pack_weights` storage dequantizes to exactly `_group_quantize_dequant` for 4/8 bits, per-channel and group sizes dividing the row; the layer forward on the identity input is the packed dequantizer.                                                                                                                                           | Symmetric AWQ; 4-bit even total weight count; group size divides `in_features` (production constraint). | The scale search optimises different math than the exported layer (search/eval mismatch).                                      | `::test_quant_4_packed_awq_dequant_matches_group_quantize_reference`; ADR-009; LIMIT-QUANT-1.                           | tested |
| QUANT-5 | All-zero weights/groups dequantize to exact finite zeros for 4/8 bits, per-channel and non-dividing group sizes (positive scale floor, no 0/0); `GPTQConfig` rejects unsupported bits and zero group_size; `_pack_4bit` rejects odd lengths and values outside [0, 15].                                                                               | Finite input; `bits in {4,8}`; `group_size == -1` or positive.                                          | A zero/constant tensor produces NaN/Inf scales or a malformed packed layout.                                                   | `::test_quant_5_group_quantize_zero_safety_and_config_validation`.                                                      | tested |
| QUANT-6 | GPTQ `GPTQQuantizedLinear` with zero packed weights and zero scales dequantizes to finite zeros with shape ``(..., out_features)`` for 4/8 bits and per-channel/per-group layouts; asymmetric mode raises `NotImplementedError`.                                                                                                                      | Symmetric storage; scales may be zero (precondition; not a meaningful model).                           | NaN/Inf dequantization or wrong row geometry at the zero-edge.                                                                 | `::test_quant_6_gptq_zero_scale_is_finite_and_geometry_preserved`.                                                      | tested |

### Streaming data — `src/llm/data/stream_state.py`, `datasets/streaming.py`

| ID     | Statement                                                                                                                                                                                                                                                                                                | Preconditions                                       | Failure consequence                                                                                                        | Evidence                                                                                                                                                                                                                                                                                                                                                                          | Status                  |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| DATA-1 | `StreamDataState.shard_key(rank, worker, num_workers)` is injective over valid pairs and equals `str(rank*num_workers + worker)`; per-shard cursors are independent; invalid `num_workers < 1` / `worker_id` out of range raise; `to_dict`/`from_dict` round-trip exactly.                               | `num_workers >= 1`, `0 <= worker_id < num_workers`. | Ranks/workers share one resume cursor (skipped or replayed data); a resumed run silently diverges.                         | `test_streaming_data_invariants.py::test_stream_state_shard_key_is_injective_validated_and_roundtrips`; proof P14.                                                                                                                                                                                                                                                                | proved                  |
| DATA-2 | `StreamingTextDataset` assigns line index `i` to exactly one `(rank, worker)` via `i % (world_size*num_workers) == rank*num_workers + worker`; the assignment is disjoint and complete.                                                                                                                  | `world_size >= 1`, `num_workers >= 1`.              | Duplicate or missing records across DDP ranks (silent data skew).                                                          | `::test_streaming_dataset_shards_line_indices_disjointly_and_completely`; proof P14.                                                                                                                                                                                                                                                                                              | proved                  |
| DATA-3 | Emitted streaming windows are exactly the stride reference: start at 0 with stride `max_seq_len - overlap`, each of length `max_seq_len`; every token before the last window's end is covered by some window (no full window is dropped).                                                                | `0 <= overlap < max_seq_len`.                       | Token loss at window boundaries (measured pre-fix: 27.3% of a corpus dropped with default overlap) or wrong chunk lengths. | `::test_streaming_windows_match_the_stride_reference_for_every_small_config`; proof P14.                                                                                                                                                                                                                                                                                          | proved                  |
| DATA-4 | A mid-iteration `StreamDataState` snapshot resumes the remaining windows exactly: `first_k + resumed == all`; the persisted `token_buffer` is the exact uncovered tail (including a sub-window tail and a full window buffered at source exhaustion); a snapshot after a complete pass re-emits nothing. | Snapshot taken between yielded windows.             | Pre-fix, resumed training silently skipped or dropped the buffered tokens/window (DEF-6).                                  | `test_streaming_data_invariants.py::test_streaming_resume_after_a_partial_window_does_not_drop_the_buffered_window`, `::test_streaming_snapshot_persists_a_sub_window_tail`, `::test_streaming_resume_at_window_boundaries_continues_exactly`, `::test_streaming_snapshot_after_source_exhaustion_resumes_without_duplicates`; lead's `tests/data/test_streaming.py` (23 passed). | counterexample -> fixed |

### Data sources / dedup — `src/llm/data/sources.py`

| ID      | Statement                                                                                                                                                                                                                                                                                                                                           | Preconditions                                                                    | Failure consequence                                                                          | Evidence                                                                          | Status |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ------ |
| DEDUP-1 | `DedupTextSource` drops duplicates of the normalized text within one pass while preserving first-occurrence order; dedup scope is per pass (a second pass re-yields the same survivors), a persisted seen-hash file seeds a cross-run baseline, each newly yielded digest is appended at most once, and `reset_cross_run_seen` clears the baseline. | `write_seen_hashes=True` requires `seen_hashes_path`; known `hashlib` algorithm. | Duplicate training data (silent quality loss) or a corpus cycle falsely classified as empty. | `test_coverage_round10.py::test_dedup_1_per_pass_order_baseline_and_persistence`. | tested |
| DEDUP-2 | `iter_texts(skip=k)` yields exactly the survivors after the first `k` survivors, counting SURVIVORS not raw records, in both in-memory and persisted (read-only baseline) modes; skip composes with a pre-seeded baseline.                                                                                                                          | Same as DEDUP-1.                                                                 | A resumed shard re-emits already-consumed text or skips fresh text (silent data corruption). | `::test_dedup_2_skip_counts_survivors_in_both_modes`.                             | tested |

### Map-style batching — `src/llm/data/datasets/text.py`, `data/modules/map_base.py`

| ID      | Statement                                                                                                                                                                                                                                                                                                                                                                                                  | Preconditions                                                   | Failure consequence                                                                                      | Evidence                                                                                               | Status |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------ |
| DLOAD-1 | With `DistributedSampler(drop_last=True)`, a train dataset smaller than `world_size` (including 0) raises `ValueError` instead of yielding a zero-sample epoch; for `N >= world_size` the sampler yields `N // world_size` samples (partial tail dropped, not padded), and validation with `drop_last=False` over an empty dataset yields zero batches while a missing val dataset returns `(None, None)`. | Map-style DataModule with sized datasets; rank `< world_size`.  | Every rank trains an empty epoch and silently scores it 0.0 (best-checkpoint/early-stopping corruption). | `test_coverage_round12.py::test_dload_1_drop_last_guard_rejects_empty_epochs_but_keeps_partial_drops`. | tested |
| DATA-5  | An empty corpus yields an empty `TextDataset` and a DataLoader with zero batches (no zero-length sample); a shorter-than-`max_seq_len` row is padded to exactly `max_seq_len` (input ids = pad value, labels = -100); a longer row splits into `ceil(n / max_seq_len)` full-length rows with only the final padding masked.                                                                                | Non-empty tokenizer vocabulary; `overlap=0` for the split case. | Zero-length tensors crash downstream, or padded positions contribute to the loss.                        | `::test_data_5_empty_corpus_and_short_sequences_are_stable`.                                           | tested |

### Export — `src/llm/export/`

| ID           | Statement                                                                                                                                                                                                                                                                                                                                    | Preconditions                                                            | Failure consequence                                                                                                      | Evidence                                                                                                | Status |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------- | ------ |
| EXP-1        | `clamp_input_shape` bounds only the sequence axis by a positive model `max_seq_len` (`min(requested, capacity)`), preserves the batch axis, is idempotent, and leaves the shape untouched for a missing/invalid capacity.                                                                                                                    | —                                                                        | Tracing at the exporter's default length crashes small-context models; a bad clamp distorts the exported batch.          | `test_export_invariants.py::test_export_clamp_input_shape_never_exceeds_the_model_capacity`; proof P16. | proved |
| EXP-2        | `dummy_token_ids` generates ids in `[0, model_vocab_size)` (fallback `[0, 100)` when the vocab is unresolved), with the requested shape and `torch.long`.                                                                                                                                                                                    | Model exposes an embedding row count or the documented fallback applies. | Out-of-range ids make tracing crash inside the embedding.                                                                | `::test_export_dummy_token_ids_stay_inside_the_model_vocabulary`; proof P16.                            | proved |
| EXP-3        | `ExportCacheWrapper` calls the model with `use_cache=False` and returns exactly the logits tensor (unwraps `(logits, kv_cache)` or passes a bare tensor through).                                                                                                                                                                            | —                                                                        | The traced graph records cache branching / tuple outputs and cannot be exported.                                         | `::test_export_cache_wrapper_unwraps_and_forces_use_cache_false`; proof P16.                            | proved |
| EXP-4        | A TorchScript artifact produced by `export_to_torchscript` reloads and reproduces the eager logits for a fixed input; an invalid `method` raises before writing anything.                                                                                                                                                                    | Trace-friendly model, CPU, tiny fixture.                                 | Export changes numerics or produces a broken artifact; a bad method silently writes a file.                              | `::test_export_torchscript_reproduces_eager_outputs`; LIMIT-EXP-1.                                      | tested |
| EXP-5        | GGUF Q4_0/Q8_0 block quantization uses whole 32-element blocks: packed/value/scales shapes follow the block contract, dequantization is finite and on each block's scale lattice, and the error is bounded by one Q4_0 step / ~half a Q8_0 step plus float16 scale-cast slack; a non-block length raises.                                    | Block-aligned input lengths.                                             | Malformed GGUF tensors unreadable by llama.cpp, or a larger error than the format advertises.                            | `::test_export_gguf_q4q8_quantization_is_lattice_bounded_and_structural`.                               | tested |
| GGUF-1       | `GGUFWriter` → `GGUFReader` preserves typed metadata, tensor shapes/types and values (F32 exact; Q4_0/Q8_0 equal to the block math); magic/version/counts are written; bad magic, duplicate/empty tensors, non-block-aligned Q4_0 and too-small alignment raise typed errors.                                                                | Whole-block Q4_0/Q8_0 shapes; aligned writer.                            | A container the project writes cannot be read back, or a corrupt file is accepted silently.                              | `::test_gguf_1_writer_reader_container_roundtrip_and_error_paths`; ADR-011; LIMIT-EXP-2.                | tested |
| ONNX-1       | `_model_context_window` reads only documented attributes (`max_seq_len` on the model/nested `model`, or nested `config.max_seq_len`) and returns `None` for missing/non-int; `_cache_geometry` returns `(num_kv_heads, hidden_size // num_heads)` and raises for no transformer blocks, no attention module, or missing geometry attributes. | Decoder-family model or explicit fake objects.                           | Generation export sizes the KV cache from the wrong head count/dimension or silently exports an unsupported model shape. | `::test_onnx_1_context_window_and_cache_geometry_contracts`.                                            | tested |
| ONNX-2       | `_reject_rope_models_for_generation_export` walks every transformer block and raises a `ValueError` naming the offending layer when any attention uses RoPE; non-RoPE and empty-block models pass.                                                                                                                                           | Model/fake with `transformer_blocks`; attention `use_rope` attr.         | Two-graph generation export silently writes a decode graph that drifts after step 1.                                     | `::test_onnx_2_rope_generation_export_rejects_at_the_offending_layer`.                                  | tested |
| EXPORT-REG-1 | After `ensure_exporters_registered`, `EXPORT_REGISTRY` contains the reference `onnx` and cache-aware `onnx-generation` factories (plus entry-point targets), every entry is callable, a second bootstrap is idempotent, and `export_model` with an unknown name raises `ValueError` listing the sorted names before touching the model.      | Entry-point bootstrap available (or its fallbacks).                      | A plugin can shadow the reference implementation, or dispatch a typo to a broken target.                                 | `::test_export_reg_1_export_registry_is_idempotent_total_and_dispatchable`; ADR-005; proof P22.         | proved |

### Serving — `src/llm/serving/`

| ID     | Statement                                                                                                                                                                                                                                                                                          | Preconditions                                                                                                | Failure consequence                                                                                                                          | Evidence                                                                                                                                                                                                                                                         | Status                  |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| AUTH-1 | The fail-closed bind guard is total over the declared host/key classes: loopback + no key is allowed; non-loopback + no/empty key raises; a placeholder secret raises on every bind; a real key allows the bind. `is_loopback` accepts exact `127.0.0.1`/`localhost`/`::1` and `127.` IP literals. | Finite host/key class list.                                                                                  | The server exposes instruction-generating endpoints anonymously, or refuses a safe local bind.                                               | `test_serving_invariants.py::test_auth_fail_closed_bind_guard_is_total_over_its_input_classes`; proof P17.                                                                                                                                                       | proved                  |
| AUTH-2 | `is_loopback` classifies a bind host as loopback only when it is an actual loopback IP literal (IPv4 loopback, `::1`, bracketed IPv6, IPv4-mapped) or the exact name `localhost`; a DNS name beginning with `127.` is NOT loopback and must require a key.                                         | —                                                                                                            | Pre-fix, a hostname like `127.attacker.example` passed the anonymous-bind guard and the server could resolve it to a public address (DEF-7). | `test_serving_invariants.py::test_auth_2_loopback_classification_parses_ip_literals_only`; lead's `tests/serving/test_api_key.py::TestIsLoopback::test_127_prefixed_hostnames_are_not_loopback`, `::test_safe_bind_rejects_a_127_prefixed_hostname_without_key`. | counterexample -> fixed |
| ERR-1  | The `ErrorCode` → HTTP status table is total over the enum and stable: every code yields a 4xx/5xx default, `APIError` adopts it, an explicit `status_code` override wins, and retryable/terminal classes keep their statuses (503 queue/model, 429 rate, 504 timeout).                            | —                                                                                                            | Clients branch on the wrong retry/auth behaviour from an unstable public code.                                                               | `::test_error_codes_map_to_stable_http_statuses_and_api_errors_use_them`; proof P17.                                                                                                                                                                             | proved                  |
| IDS-1  | `new_request_id` is 32 lowercase hex chars; `new_prefixed_id(prefix)` is `prefix + 12 hex`; `new_response_id` is `resp_ + 16 hex`; ids minted in a batch are unique on a finite sample.                                                                                                            | UUID source available.                                                                                       | Malformed ids break logs/ordering; a collision would merge two requests' identity.                                                           | `::test_ids_1_minted_ids_are_well_formed_and_unique_on_a_finite_sample`.                                                                                                                                                                                         | tested                  |
| JSON-1 | `validate_against_schema` accepts documents satisfying the ADR-017 keyword subset and reports a JSON path for `type`/`required`/`enum`/`additionalProperties` violations; unknown keywords are ignored.                                                                                            | Supported keyword subset (`type`, `required`, `properties`, `enum`, `items`, `additionalProperties: false`). | A non-conforming reply is accepted as structured output, or a violation is reported without a path to fix.                                   | `::test_json_1_schema_validation_contract_matches_adr_017`; ADR-017; LIMIT-SERV-1.                                                                                                                                                                               | tested                  |
| JSON-2 | The `JSONGrammar` character automaton accepts complete valid documents with `done=True`, accepts every proper prefix without completing, rejects invalid documents, agrees with `json.loads` on the sample, refuses every character after `done`, and refuses leading whitespace (ADR-017).        | JSON documents representable by the supported grammar.                                                       | The constrained decoder admits unparseable text or blocks all continuations of a valid prefix.                                               | `::test_json_2_grammar_prefix_acceptance_and_completion_agree_with_json_loads`; ADR-017; LIMIT-SERV-1.                                                                                                                                                           | tested                  |

### Serving middleware / metrics — `src/llm/serving/middleware.py`, `metrics.py`

| ID    | Statement                                                                                                                                                                                                                                                                                                                           | Preconditions                                 | Failure consequence                                                                             | Evidence                                                              | Status |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | ------ |
| MW-1  | `RequestBodySizeLimit` rejects a declared `Content-Length` over the cap before calling the wrapped app, and a chunked body that crosses the cap while being read with the same 413 envelope (`payload_too_large`, matching `content-length`); at/below the cap the app runs normally and a non-HTTP scope passes through untouched. | ASGI app; finite cap.                         | Oversized bodies are buffered into memory (DoS) or the server returns an inconsistent envelope. | `::test_mw_1_body_size_limit_rejects_before_buffering_and_emits_413`. | tested |
| MET-1 | `ServingMetrics` publishes batch-fill and KV-hit ratios only when finite and in `[0, 1]` (zero slots, over-cap counts, NaN/Inf raise before the gauge changes); `observe_tokens` updates the counter and histogram by the same non-negative amount.                                                                                 | Prometheus registry; positive endpoint label. | A NaN/out-of-range gauge poisons dashboards, or an invalid observation corrupts counters.       | `::test_met_1_metrics_validate_before_publishing`.                    | tested |

### PEFT state machines — `src/llm/core/lora.py`, `core/adapter.py`

| ID     | Statement                                                                                                                                                                                                                                                             | Preconditions                                                            | Failure consequence                                                                                                                       | Evidence                                                                                                                                             | Status                  |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| PEFT-1 | LoRA `merge_weights` folds `scaling * A @ B` into the base weight, sets `scaling = 0` and preserves the forward output; a second merge is a no-op; `unmerge_weights` restores the base weight and scaling (within float32 round-off) and a second unmerge is a no-op. | Dropout disabled / eval; float32 fixture.                                | Double-counted adapter at serve time, or a permanently folded/wrong base weight after a second merge+unmerge.                             | `test_peft_state_invariants.py::test_peft_lora_merge_and_unmerge_preserve_weights_and_output`; proof P18.                                            | proved                  |
| PEFT-2 | LoRA `disable_lora`/`enable_lora` nest: the first disable snapshots the original scaling, repeated disables keep that snapshot, enable restores it; a merged layer is inert and disable/enable leaves its merge snapshot intact.                                      | —                                                                        | Nested disable overwrites the snapshot with 0 and destroys the trained adapter (measured pattern in the code comments).                   | `::test_peft_lora_disable_enable_nests_and_a_merged_layer_is_frozen`; proof P18.                                                                     | proved                  |
| PEFT-3 | Adapter `disable_adapter`/`enable_adapter` nest by snapshotting the up-projection on the first disable and restoring it exactly on enable; a second enable is a no-op; `merge_adapter`/`unmerge_adapter` are documented no-ops (weights unchanged).                   | —                                                                        | Nested disable loses the trained up-projection; enable resurrects zeros.                                                                  | `::test_peft_adapter_disable_enable_nests_and_restores_the_up_projection`; proof P18.                                                                | proved                  |
| PEFT-4 | LoRA-style nested `disable_ia3`/`enable_ia3` preserves the first saved IA3 scale and the forward output; an already-merged wrapper is skipped by disable (merge owns the folded state), and unmerge restores the scale.                                               | —                                                                        | Pre-fix, a second disable overwrote the snapshot with ones, so enable restored ones and the trained scale was lost with no error (DEF-8). | `test_coverage_round10.py::test_peft_4_ia3_disable_enable_nests_and_preserves_the_scale`; lead's `tests/core/test_ia3_disable_nested.py` (guard 47). | counterexample -> fixed |
| PEFT-5 | IA3 `merge_weights` multiplies each output row/bias by `ia3_l` and sets the active scale to ones while preserving forward output; idempotent; `unmerge_weights` restores the original scale/weight/bias and forward; a second unmerge is a no-op.                     | No bias/shape edge cases beyond a standard `nn.Linear`; float32 fixture. | Double-applied or permanently folded IA3 scale at serve/save time.                                                                        | `::test_peft_5_ia3_merge_unmerge_preserves_forward_and_weight`; proof P25.                                                                           | proved                  |

### Checkpoint migration and retention — `src/llm/checkpoint/`

| ID       | Statement                                                                                                                                                                                                                                                                                        | Preconditions                                             | Failure consequence                                                                      | Evidence                                                                                                                          | Status |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ------ |
| CK-MIG-1 | `convert_legacy_checkpoint_to_split` writes the v2 trio such that loading returns the same weights/config/epoch/loss/training state; it keeps the legacy `.pt` unless `in_place=True`, refuses to clobber existing sidecars without `overwrite=True`, and rejects missing/non-training payloads. | safetensors installed; legacy payload is a training dict. | Migration loses state, silently overwrites a newer checkpoint, or deletes the only copy. | `test_checkpoint_retention_invariants.py::test_ck_mig_1_legacy_conversion_preserves_the_payload_and_guards_overwrite`; proof P19. | proved |
| CK-RET-1 | Epoch retention keeps exactly the newest `keep_last_n` snapshots by save time (mtime; higher epoch breaks ties), removes every sidecar of each evicted snapshot, never removes `latest.*`/`best.*` or non-epoch files, and prunes the in-memory list to the same limit.                          | `keep_last_n > 0`.                                        | Disk fills with stale trios, or a live/latest checkpoint is deleted.                     | `::test_ck_ret_1_retention_keeps_the_newest_snapshots_and_removes_complete_trios`; proof P19.                                     | proved |

### Tokenizer / BPE — `src/llm/tokenization/bpe_tokenizer.py`

| ID    | Statement                                                                                                                                                                                                                                                                                               | Preconditions                                                             | Failure consequence                                                                                                         | Evidence                                                                                                      | Status |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------ |
| TOK-1 | Byte-level BPE trained with `lowercase=False` round-trips `decode(encode(x)) == x` on the sampled text (including non-ASCII, an emoji, control whitespace and the empty string).                                                                                                                        | Full byte alphabet from the trainer; `tokenizers` ByteLevel decoder.      | Text corruption / replacement characters after tokenization.                                                                | `test_tokenizer_bpe_invariants.py::test_tok_1_byte_level_bpe_round_trips_when_lowercasing_is_off`; proof P20. | tested |
| TOK-2 | With `lowercase=True` the round-trip is lossy by exactly the normalizer: `decode(encode(x)) == x.lower()`; save/load preserves `vocab_size` and both encode/decode outputs.                                                                                                                             | NFC-normalized sample text.                                               | Silent case loss unaccounted for, or a reloaded tokenizer with different ids.                                               | `::test_tok_2_lowercasing_is_lossy_by_exactly_lower_and_save_load_preserves_the_vocab`; proof P20.            | tested |
| TOK-3 | `SimpleCharacterTokenizer` over its corpus chars plus registered specials is bijective (`stoi`/`itos` inverse, `vocab_size` consistent), ordinary text round-trips, PAD/EOS/BOS markers encode as single ids, unknown chars raise `KeyError`, and bad corpus/text types raise `TypeError`.              | Corpus character vocabulary; non-empty corpus list.                       | Unknown characters silently dropped (data corruption) or a special marker flattened into chars, breaking stop/EOS handling. | `::test_tok_3_simple_character_tokenizer_roundtrip_and_specials`.                                             | tested |
| TOK-4 | `IncrementalDecoder` never emits half a character: a multi-byte character split across tokens is held (empty pushes) and emitted whole when complete; an empty stream finalizes to `""`; a stream truncated mid-character reports U+FFFD at finalize; `text`/`full_text` agree with the emitted prefix. | Byte-level tokenizer with pure `decode(ids)`; `finalize()` called at end. | Streaming text contains replacement characters or silently drops a truncated final character.                               | `::test_tok_4_incremental_decoder_holds_partial_characters_and_reports_truncation`.                           | tested |
| TOK-5 | BPE encodes the empty string to no ids and decodes no ids to `""`; a registered special token encodes as one id, decodes to `""` with `skip_special_tokens=True`, and to its marker with `False`.                                                                                                       | Trained/saveable BPE vocabulary; default specials registered.             | Empty/special-only streams crash or leak control markers into user-visible text.                                            | `::test_tok_5_bpe_empty_and_special_only_inputs_are_defined`.                                                 | tested |

### Compat / HF weight mapping — `src/llm/compat/weight_mapping.py`

| ID       | Statement                                                                                                                                                                                                                                                                                                                                                                        | Preconditions                                                 | Failure consequence                                                                                               | Evidence                                                                                            | Status |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ------ |
| COMPAT-1 | For every supported architecture and 1..4 layers, `expand_layer_mapping` expands every `{layer}` placeholder for all indices, leaves no placeholder, and is injective (no two HF names map to one internal name); Llama MLP roles are correct (`gate_proj` -> `fc1`, `up_proj` -> `gate_proj`, not a name swap); unknown/MoE architectures are rejected by `get_weight_mapping`. | Supported architecture (`llama`, `mistral`, `qwen`, `qwen2`). | A mapping collision silently overwrites a weight, or an unsupported MoE checkpoint is mapped through dense rules. | `test_coverage_round13.py::test_compat_1_hf_mapping_expansion_is_injective_and_covers_every_layer`. | tested |
| COMPAT-2 | `convert_gguf_weights` maps known GGUF names, expands `blk.{layer}` for every requested layer, returns every unknown tensor in `unmapped` (no silent drop), and returns `({}, [])` for empty input.                                                                                                                                                                              | Dense Llama-style GGUF tensor names.                          | Extra/unknown GGUF tensors are silently discarded at load.                                                        | `::test_compat_2_gguf_conversion_never_silently_drops_tensors`.                                     | tested |

### Evaluation metrics — `src/llm/evaluation/metrics/`

| ID     | Statement                                                                                                                                                                                                                                                                    | Preconditions                                                      | Failure consequence                                                          | Evidence                                                            | Status |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------------------- | ------------------------------------------------------------------- | ------ |
| EVAL-1 | `PerplexityMetric` reports `inf` (never NaN) for an empty list, a zero-size tensor, an all-`-100` label tensor (no scored position) and `seq == 1` (no next-token shift); a normal batch reports a finite positive perplexity.                                               | Logits shape `(B,S,V)` or empty list; labels in `(B,S)`/list form. | Evaluation reports NaN and poisons aggregation, or silently scores nothing.  | `::test_eval_1_perplexity_undefined_cases_are_inf_not_nan`.         | tested |
| EVAL-2 | Classification metrics return `0.0` for empty inputs (no ZeroDivisionError/NaN), a length mismatch raises a metric-level `ValueError` naming both sizes, and a torch.Tensor passed to the label-comparing metrics raises `TypeError` instead of the ambiguous-boolean error. | Label sequences (not tensors) for accuracy/F1.                     | Empty split crashes, or a misaligned/tensor input yields a misleading error. | `::test_eval_2_classification_metrics_empty_and_misaligned_inputs`. | tested |

### Multimodal preprocess / alignment — `src/llm/multimodal/`

| ID   | Statement                                                                                                                                                                                                                                                                                  | Preconditions                              | Failure consequence                                                                                       | Evidence                                                               | Status |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------ | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ------ |
| MM-1 | `patchify` returns `[B, (H/p)*(W/p), C*p*p]` matching an explicit tiling reference, preserves an empty batch as zero patches, and raises for non-divisible images or `p < 1`; `ImagePatchPreprocessor` rejects a forward image with more patches than positional slots.                    | `[B,C,H,W]` image, `H,W` divisible by `p`. | Patch order/content is wrong (vision tokens mis-ordered), or a shape mismatch silently truncates patches. | `::test_mm_1_patchify_tiles_exactly_and_validates_shapes`.             | tested |
| MM-2 | For non-empty batches, `contrastive_loss` equals the symmetric two-direction CE reference; `B=1` is exactly 0; the sigmoid variant is finite; non-square logits raise. An empty `[0,0]` batch returns NaN and is a documented precondition (`LIMIT-MM-1`), not a supported training input. | Square `[B,B]` logits; `B >= 1`.           | Loss differs from the CLIP objective, or an invalid shape is accepted.                                    | `::test_mm_2_contrastive_loss_matches_symmetric_ce_and_checks_square`. | tested |

### Reproducibility — `tests/verification/`

| ID      | Statement                                                                                                                                                                                                                          | Preconditions                                       | Failure consequence                                                                                        | Evidence                                                                                                              | Status |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ------ |
| REPRO-1 | Three fresh Python processes with `PYTHONHASHSEED=0/1/2` produce an identical observable digest for the block allocator (free/ref/pin maps), the registry (sorted names/identity values) and streaming shard cursors (keys/state). | Same code/OS/CPython version; three explicit seeds. | Hash-dependent ordering in evidence would make a proof/checker flaky or hide a real-state difference.      | `test_reproducibility.py::test_repro_1_hashseed_does_not_change_core_state_machine_results`.                          | tested |
| REPRO-2 | Reversing the declared operation alphabet does not change the verdict of the allocator, manager/lifecycle, slot, scheduler and registry exhaustive checkers (same set of sequences, different enumeration order).                  | Same checkers, reversed tuple order only.           | A verdict depends on enumeration order rather than the state space, so it is not a proof of the invariant. | `::test_repro_2_exhaustive_checkers_are_invariant_under_reversed_alphabet`; Round-6 rechecks for changed sizes/seeds. | tested |

## Proof notes (P1-P27)

These are the written steps behind the `proved` rows that are not covered by a
single executable checker. Each lists its assumptions explicitly; where an
assumption is not enforced by code it is repeated in Limitation.

### P1. Dense KV cache (KV-1, KV-2)

Let `U_n` be the state after `n` successful updates, `L_n` the cached length,
`P_n` the tuple of inputs `(k_new^(1), ..., k_new^(n))` along the token axis.

- Base: `L_0 = 0`, and no token has been cached.
- Step: the implementation rejects `L_n + S_{n+1} > max_seq_len` before writing
  (KV-2), then assigns `k_cache[..., L_n : L_n + S_{n+1}] = k_new` and sets
  `L_{n+1} = L_n + S_{n+1}`. Therefore the returned view
  `k_cache[..., : L_{n+1}]` is exactly `concat(P_n, k_new)` and `L_{n+1}` equals
  the sum of the appended lengths.
- Same-batch-size precondition: rows beyond the current `batch_size` are not
  written; the global `seq_len` still advances, so a caller shrinking the batch
  is silently caching rows it did not update (LIMIT-KV-2). This is why the
  theorem is stated per fixed batch size.

### P2. Block accounting and pins (BA-1..BA-4, BM-1..BM-3, PKV-3)

Define, for one layer, the multiset `T` of block ids named by live sequence
tables, `R[b] = ref_counts[b]`, `P[b] = pin_counts[b]`, and `F` the free deque.

- Invariant I: `F`, `{b : R[b] > 0}` and `{b : P[b] > 0}` partition the pool;
  `R[b]` equals the number of occurrences of `b` in `T`; `P[b]` equals the
  number of live prefix entries whose snapshot contains `b`.
- Every mutating operation preserves I:
    - `allocate` moves `b` from `F` to `R = 1`;
    - `fork` (and `allocate_sequence_shared_prefix`) adds one table reference and
      increments `R` (creating it if the block was pinned-only);
    - `free`/`free_all` decrement `R` per table reference, removing the key at 0
      and returning `b` to `F` only when `P[b] == 0`;
    - `pin`/`unpin` only touch `P`, and `unpin` moves `b` to `F` iff `R` is absent;
    - `cow_block` allocates a fresh block for the caller (detached, `R = 1`),
      decrements the old block; the caller then remaps its table entry, which
      moves the fresh block from detached to `T` and leaves the old occurrence
      removed. The checker performs exactly this remap, matching
      `_copy_on_write_if_shared`.
- All-or-nothing on failure: every allocator operation validates (or, for OOM,
  fails the allocation) before mutating; the manager's shared-prefix stage
  validates every block on every layer before the first `fork`. Therefore a
  raised operation restores the pre-state.
- The exhaustive checkers verify the step above at every reachable transition
  for tiny pools; the induction argument is size-uniform because no operation
  depends on the numeric value of `num_blocks` once `F` is non-empty.

Known caveat: `extend_sequence`/`cow_block` themselves do not roll back if a
later layer's allocator fails. That requires per-layer divergence, which no
public operation can create (lockstep is itself the invariant), so no reachable
counterexample exists; it is recorded as BM-5/unproven rather than proved.

### P3. Sampling support and normalization (SMP-1..SMP-3)

- Let `z_i = logit_i / T` with `T > 0` finite, and `p = softmax(z)`.
  `sum_i exp(z_i - max z) / sum_j exp(z_j - max z) = 1`, and each term is
  non-negative, so `p` sums to 1.
- Top-k: let `v` be the k-th largest entry of `z`. The implementation masks
  `z_i < v` to `-inf`. Thus the support is exactly `{i : z_i >= v}` (monotone in
  `z_i`); ties survive, so cardinality is `>= k` on ties. `exp(-inf) = 0`
  exactly, so masked entries have probability 0 and the remaining mass is
  renormalized by the final softmax.
- Top-p: after top-k, sort `p` descending. `sorted_indices_to_remove` starts as
  `cumsum(p) > top_p`, is shifted right by one, and position 0 is force-kept.
  Therefore position `j` is kept iff `cumsum_{i<j} p_i <= top_p`; this is the
  shortest prefix whose cumulative mass reaches `top_p`, with the first token
  always kept. The mask is scattered back to original positions, and the final
  softmax renormalizes over the kept set (non-empty by the force-kept first
  position).
- Grid test: all four logit vectors × 5 temperatures × 5 top-k × 7 top-p values
  are enumerated; the independent top-p reference re-derives the support from
  the spec (not from the implementation's branch structure).

### P4. Checkpoint path resolution and presence (CK-1, CK-2)

- Resolution strips exactly one recognised suffix, then builds `stem + suffix`
  for the four canonical paths. The suffix checks are ordered so that the only
  one that is itself a suffix of another (`.pt`, a suffix of
  `.extra_state.pt`) is tested last. Therefore every accepted
  spelling maps to the same tuple, and resolving a canonical path is a fixed
  point. Case analysis over 5 stems × 5 spellings is exhaustive for this rule.
- Presence: the loader computes `any_split`. If `any_split` is false, only the
  legacy path can exist, yielding `None` or the legacy payload. If `any_split`
  is true, the split loader runs: it returns `None` for zero sidecars, raises
  `CheckpointIncompleteError` for 1-2, and loads for 3. Hence the truth table
  over the 16 combinations (`2^3` sidecars × 2 legacy states) is total and the
  split branch is authoritative whenever it is entered.

### P5. Finite-state checkers (BA, BM, SLOT, SCH, REG)

`tests/verification/` enumerates operation sequences with `itertools.product`
from the initial state, applies each operation to both the implementation and an
independently written reference model, and checks:

1. outcome equality (success vs exception type),
2. returned-value equality,
3. exact state equality against the reference (canonicalized only where order
   is observably irrelevant — pin/ref dictionaries, never table order), and
4. the structural invariants after every transition, including failed ones.

Parameters (pool sizes, names, queue limits) are the smallest that make every
documented transition reachable. This is a bounded exhaustive proof: it does not
claim behaviour for larger alphabets/sizes, only that every transition class in
the model is covered and that the implementation has no size-dependent branch
beyond arithmetic on `num_blocks`/`max_waiting`.

### P6. Penalty algebra (SMP-5)

For a seen logit `x` and `p > 1`: if `x > 0`, the new score is `x / p < x`; if
`x < 0`, it is `x * p < x`; `x = 0` maps to `0`. For `0 < p < 1` the two
factors reverse, so the score moves toward 0 (encourages repetition). Unseen
logits are never indexed, hence unchanged. Frequency subtracts
`frequency_penalty * count(token)` and is linear in the count; presence subtracts
the coefficient once per distinct token. Logit bias adds last, so the fused path
(`repetition -> frequency -> presence -> bias`, one clone) is algebraically the
same composition as chaining the four helpers; the test compares it against a
hand-written reference and against the chained helpers.

### P11. `FunctionalKVCache` history and batch contract (KV-7)

`FunctionalKVCache.update` executes exactly three steps after its overflow
check: (1) `torch.cat([*self._k_parts, k_new], dim=2)` (and the same for V),
(2) `self._k_parts.append(k_new)`, (3) `self._seq_len = new_seq_len`. Therefore:

- The returned history is the concatenation of the tensor OBJECTS supplied to
  prior calls. `torch.cat` copies for the return value, but future calls read
  the stored references, so a caller mutating an earlier tensor changes later
  history. The implemented contract is "history aliases the supplied objects";
  immutability is a caller precondition (a defensive clone would make `update`
  O(n) even when the caller never mutates).
- A batch-size change makes the `torch.cat` shapes incompatible, which raises
  BEFORE steps (2)/(3): no partial append and `seq_len` is unchanged; a later
  valid update proceeds normally. Hence the batch dimension must stay constant,
  and violations are loud rather than silently corrupting history.

Evidence: `test_kv7_functional_cache_history_aliases_supplied_tensors` (mutation
precondition) and `test_kv7_functional_cache_rejects_batch_size_change_before_appending`
(batch change raises before state mutation). This proof is one-step code-path
reasoning plus those executable checks; it does not claim immutability.

### P12. Distributed layout arithmetic and gradient clipping (DIST-1..DIST-5)

- `tp_dp_layout`: for a fixed positive `tp_size` dividing the world,
  `divmod(rank, tp_size)` is a bijection `range(world) -> [0, dp_size) x
  [0, tp_size)`; its inverse is `rank = dp_rank*tp_size + tp_rank`. The guards
  reject `tp_size > world_size` and non-divisors, i.e. exactly the shapes for
  which no such grid exists.
- `three_d_layout`: `divmod(rank, pp*tp)` then `divmod(remainder, tp)` is the
  mixed-radix representation of a bijection onto `[0,dp) x [0,pp) x [0,tp)`;
  its inverse is `rank = ((dp_rank*pp + pp_rank)*tp + tp_rank)`. The product
  guard is exactly the tiling condition.
- `three_d_groups`: the three constructions are contiguous/strided index sets
  whose union is `range(world)` (TP: blocks of `tp` inside each `(dp, pp)`
  cell; PP: blocks of `pp*tp`; DP: stride `pp*tp`). Disjointness follows from
  the unique mixed-radix coordinates, so each family is a partition and
  `three_d_rank_groups` selects the coordinate-indexed member.
- `_owner_of`: `index % world_size` is a total function onto
  `[0, world_size)`; in one residue period each owner gets exactly one index,
  hence shard sizes are floor/ceil of `n/world_size`.
- `clip_grad_norm_tp` with `group=None`: returns `sqrt(sum_i ||g_i||^2)`;
  `clip_coef = max_norm/(norm + eps)` and the gradient update is
  `g <- g * min(1, clip_coef)`, so the post-clip norm is
  `norm * max_norm/(norm+eps) <= max_norm` and unchanged when `norm <=
  max_norm`. Any non-finite element makes the sum non-finite, which is the
  caller's documented skip signal.

### P13. Quantization rounding bounds (QUANT-1..QUANT-3)

For a finite positive scale `s` and integer `qmax`:
`out = clamp(round(x/s), -qmax, qmax) * s`. Thus `out/s` is an integer
(lattice), `|out| <= qmax*s` (clamp), and when `|x/s| <= qmax` no clamping
occurs and `|out - x| = s * |round(x/s) - x/s| <= s/2` (nearest-integer
rounding; ties differ by exactly `s/2`). Dynamic scales are
`absmax/qmax` (per tensor) and `amax_over_other_dims/qmax` (per channel), both
finite and clamped to `1e-8`, so all-zero inputs map to zero instead of NaN.
The AWQ helper's group loop starts at 0 with stride `g` and ends each group at
`min(start+g, in_features)`, so it visits every column exactly once even when
`g` does not divide the row; within a group the same rounding/cap inequality
applies with that group's scale. The tests re-derive the scale and the
expression independently for every small enumerated configuration.

### P14. Streaming sharding and stride windows (DATA-1..DATA-3)

- Shard keys: `rank*num_workers + worker` is injective for
  `0 <= worker < num_workers` because division with remainder by
  `num_workers` is bijective; the validation refuses the degenerate
  `num_workers < 1` that collapses ranks.
- Line sharding: for `S = world_size*num_workers`, the pair's shard id is
  `rank*num_workers + worker`; `i mod S` is a total function into
  `[0, S)`, so every line index selects exactly one pair — disjoint and
  complete by the definition of residues.
- Windowing: with `stride = max_seq_len - overlap`, the code emits
  `tokens[start:start+max]` then rebinds the buffer to
  `tokens[start+stride:]`; by induction over emitted windows the starts are
  `0, stride, 2*stride, ...`, so the emitted list is the reference list and
  the union of window ranges is `[0, last_start+max)`. The remainder
  `tokens[n*stride:]` has length `(T - n*stride)` which is `< max_seq_len`
  once no further window fits. The test enumerates all small line-length,
  `max_seq_len` and `overlap` combinations and compares to that reference.

### P15. LM training-step masking (TRAIN-1)

`train_step` computes `logits` on `input_ids`, then
`CE(shift_logits, shift_labels, ignore_index=-100)` with
`shift_logits = logits[..., :-1, :]` and `shift_labels = labels[..., 1:]`.
Cross-entropy with `ignore_index` averages only the non-ignored target
positions, so padding slots contribute neither numerator nor denominator;
the shift makes logit position `s` predict target `s+1`, which is the
next-token objective (without it the current token's embedding leaks through
the residual stream). An empty shift (`S == 1`) is rejected. The test compares
against the same reference expression computed independently from the model's
logits and checks `ppl = exp(loss)`.

### P16. Export wrapper bounds (EXP-1..EXP-3; EXP-4 tested)

`clamp_input_shape` returns `(batch, min(seq, capacity))` for a positive
integer capacity, so it preserves the batch axis, never exceeds the model's
context window, and is idempotent because `min(min(s, c), c) = min(s, c)`; a
missing/non-positive capacity returns the input unchanged. `dummy_token_ids`
uses `torch.randint(0, upper, ...)` where `upper = model_vocab_size(model)`
(or the documented 100 fallback), hence every id is a valid embedding index.
`ExportCacheWrapper.forward` calls `model(input_ids, use_cache=False)` once and
returns the first tuple element when the result is a tuple; it is the only
cache-contract enforcement shared by both trace exporters. TorchScript
fidelity is marked tested: the reloaded artifact is compared with eager logits
on one fixed input only (and `torch.jit` is deprecated on Python 3.14).

### P17. Serving auth and error mapping (AUTH-1, AUTH-2 fixed, ERR-1)

`assert_safe_bind` is a two-branch decision table: a placeholder key raises
first (published secret is never a secret); otherwise a non-loopback host with
no key raises; every other combination is accepted. The test enumerates the
declared host/key classes. `is_loopback` is now an IP-literal parser (plus exact `localhost`,
bracketed and IPv4-mapped IPv6); non-literals are never loopback, so the
AUTH-2 counterexample is closed (DEF-7). The error table is a total function from the finite
`ErrorCode` enum to HTTP status; `APIError` reads the table and lets an explicit
override replace it, so the two properties compose.

### P18. PEFT state machine algebra (PEFT-1..PEFT-3)

For LoRA, the adapter contribution is `s * A @ B` and merge computes
`W' = W + s * A @ B` then sets `s = 0`; the forward with `W'` and `s = 0`
therefore equals the pre-merge forward. A second merge is short-circuited on
the `_merged_scaling` marker (so it cannot fold the delta twice or snapshot
`s = 0`). Unmerge computes `W' - s * A @ B`, restoring `W` up to float32
round-off, and clears the marker. For disable/enable, the snapshot is taken only
when absent, so nesting is idempotent; a merged layer is deliberately skipped
because its adapter path is already inert. The adapter bridge has no folded
math: disable zeroes the up-projection after snapshotting it, enable restores
the exact snapshot, and merge/unmerge are no-ops by construction.

### P19. Checkpoint migration and retention (CK-MIG-1, CK-RET-1)

Migration reads the legacy dict and writes exactly the three sidecars through
the same save helpers used by every v2 write, so loading the resulting stem
returns the same `model_state`, `model_config`, `epoch`, `loss`, and training
state (round-trip). The overwrite guard checks any existing sidecar before the
first write; `in_place` only unlinks the legacy file after all three writes
succeed. Retention: `_discover_epoch_snapshots` maps each `epoch_<N>` family to
one path; sorting by `(-mtime, -epoch)` gives the newest-first total order, so
the suffix after `keep_last_n` is exactly the set to delete; `_remove_epoch_snapshot`
unlinks all four documented suffixes for that number. `latest`/`best` names do
not match the epoch regex, so they are untouched.

### P20. BPE round-trip (TOK-1/TOK-2, tested)

The trainer seeds the full 256-byte alphabet, and ByteLevel pre-tokenization +
decoder are inverse on UTF-8 bytes, so every byte string has a representation and
decodes back to itself; the lower-case normalizer is the only lossy step, and it
is exactly `str.lower` (after NFC) for the sampled text. Both claims are marked
tested because they rely on the external `tokenizers` implementation and are
checked on a finite but representative sample, not proved for arbitrary Unicode.
Save/load delegates to the same runtime's serializer, so equality is a
library-level round-trip.

### P21. Retention epoch-file language (CK-7)

The retention regex is
``^epoch_(\d+)\.(safetensors|meta\.json|extra_state\.pt|pt)$``. Anchored at
both ends, it accepts exactly a name beginning ``epoch_``, a run of digits, a
dot, and one of four literal suffixes. A ``.tmp`` file fails because no
alternative ends in ``.tmp``; an unknown extension fails; a name that merely
contains ``epoch_`` fails the leading anchor. ``_discover_epoch_snapshots``
maps the captured integer to a path (first match per epoch), and
``_remove_epoch_snapshot`` reconstructs all four suffix paths for the evicted
number, so discovery and deletion use the same language. The executable test
enumerates representative accepted/rejected names.

### P22. Export-registry bootstrap and dispatch (EXPORT-REG-1)

``ensure_exporters_registered`` has a fast ``_exporters_registered`` guard and a
double-checked lock: the first caller registers the two built-ins and loads the
entry-point group; subsequent callers return immediately, so names and factory
identities are stable. Registration happens before the entry-point load, and
``load_entry_point_registry`` skips an already-registered name, so a plugin
cannot shadow the reference ``onnx`` implementation. ``export_model`` calls
``ensure_exporters_registered`` then ``EXPORT_REGISTRY.get(name)``; every entry
is the factory itself (callable by contract), and an unknown name raises the
registry ``ValueError`` with the sorted available list before the model/output
path are used. The test enumerates the registry contents and the unknown-name
path.

## Round 6: independent recheck, tested review and ADR cross-check

### Independent re-execution of proved invariants

Twelve recheck tests re-derive a previously proved invariant with a different
seed, geometry, alphabet order or enumeration from the one that established it;
they do not import the original checker's reference model. All passed, so the
conclusions are not tied to a single fixture or iteration order.

| Proved invariant(s)    | Independent variant                                                                | Result | Evidence                                                                                   |
| ---------------------- | ---------------------------------------------------------------------------------- | ------ | ------------------------------------------------------------------------------------------ |
| KV-1                   | batch 1-3, head_dim 2-4, max_seq_len 17-21, seeds 0-4, overflow-state check        | pass   | `test_independent_rechecks.py::test_recheck_kv1_dense_cache_induction_with_other_geometry` |
| KV-5                   | 3 rows with real lengths 4/1/2 and starts 0/4/2; every other column must stay zero | pass   | `::test_recheck_kv5_mixed_positions_with_other_real_lengths`                               |
| BA-1, BA-2             | 4-block pool, 50 trials, shuffled op alphabet, failure atomicity                   | pass   | `::test_recheck_ba_partition_with_a_different_pool_and_op_order`                           |
| BM-1                   | 3 layers, block_size 3, 4 blocks, 10 trials of mixed ops                           | pass   | `::test_recheck_bm_lockstep_with_three_layers_and_block_size_three`                        |
| SLOT-1                 | capacity 5, 100 trials, allocate/free/get mix                                      | pass   | `::test_recheck_slot_allocator_partition_with_other_capacity`                              |
| SCH-1                  | max_batch 3, max_waiting 3, 60 trials incl. clear/finish/remove                    | pass   | `::test_recheck_scheduler_capacity_and_fifo_with_other_limits`                             |
| REG-1, REG-2           | names c/d/e, 100 trials, register/replace/get/names/contains                       | pass   | `::test_recheck_registry_semantics_with_other_names`                                       |
| CK-1                   | stems `run.v9`, `a.b.c.d.e`, `epoch_1`, `model-2.0`; reversed suffix order         | pass   | `::test_recheck_ck1_resolution_with_other_stems_and_reverse_order`                         |
| DIST-1, DIST-2, DIST-3 | world sizes 16/18/20, all factor triples and ranks                                 | pass   | `::test_recheck_distributed_layouts_for_worlds_16_18_20`                                   |
| QUANT-1                | float64 input, per-channel vector scale, bits 8                                    | pass   | `::test_recheck_quant_lattice_with_float64_and_channel_scales`                             |
| PKV-1                  | 3 layers, block_size 3, prefix cache, seed 77, 20 trials                           | pass   | `::test_recheck_paged_read_after_write_with_other_geometry`                                |
| SMP-1                  | 9-token logits, temperatures 0.07/0.3/1.7/5.0, alternate top filters               | pass   | `::test_recheck_sampling_normalization_with_other_grid`                                    |

### Tested entries: upgrade assessment

The ten entries that were `tested` at the round baseline were reviewed. One was
upgraded (CK-7); the rest keep their status with the boundary stated.

| Invariant | Decision                                                                                                                                                                                                                                                                      | Reason / boundary                                                                                                           |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| CK-7      | **upgraded to proved**                                                                                                                                                                                                                                                        | The regex language is exact (anchored alternatives, digits capture); proof P21.                                             |
| SCH-4     | tested                                                                                                                                                                                                                                                                        | Mixes the sequential duplicate-id guard with a concurrent-add test; thread interleavings are not enumerated.                |
| ENG-1     | tested                                                                                                                                                                                                                                                                        | Finish-path property test; the forward-failure path is code-inspected but not exercised in the test.                        |
| REG-4     | tested                                                                                                                                                                                                                                                                        | Bundles single-thread bootstrap semantics with concurrent cold-reader behaviour.                                            |
| FAC-1     | tested                                                                                                                                                                                                                                                                        | Instance isolation depends on each builder; only the built-in builders are exercised.                                       |
| EXP-4     | tested                                                                                                                                                                                                                                                                        | Trace fidelity is a finite-sample numerical check; general tracing is not provable (and `torch.jit` is deprecated on 3.14). |
| EXP-5     | tested                                                                                                                                                                                                                                                                        | The bound is coupled to the float16 scale cast; the test samples block sizes 32/64.                                         |
| TOK-1     | tested                                                                                                                                                                                                                                                                        | Byte-level round-trip relies on the external `tokenizers` decoder; finite sample.                                           |
| TOK-2     | tested                                                                                                                                                                                                                                                                        | Same external-library dependence; lowercase loss is documented.                                                             |
| CK-6      | tested                                                                                                                                                                                                                                                                        | The crash-before-rename half cannot be injected without killing the process.                                                |

### ADR cross-check

Eight ADRs were read against the report. Mapped rows match; the gaps are
recorded as limitations (no code defect found).

| ADR                   | Contract                                                                                                       | Mapped invariants                   | Result / gap                                                                                                                                                                                                                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 003 KV cache          | pre-allocate, in-place update, return a view of the valid prefix                                               | KV-1..KV-3, KV-6                    | match; negative-position guard is KV-8/KV-9 (P9)                                                                                                                                                                                                                                                       |
| 004 Paged attention   | flags wire paged cache, `seq_id == slot_id`, block table maps logical→physical                                 | PKV-1..PKV-7, BA/BM, ENG-2, PAGED-1 | match; DEF-1/DEF-2 fixed; kernel equivalence is tested, not proved (LIMIT-ATTN-1)                                                                                                                                                                                                                      |
| 005 Export registry   | mirror registry + entry-point group; `onnx` built-in cannot be shadowed; factory `(model, path, **kw) -> Path` | REG-1..REG-3, EXP-3, EXPORT-REG-1   | match (P22)                                                                                                                                                                                                                                                                                            |
| 006 Checkpoint format | split trio + legacy fallback + deprecation warning                                                             | CK-1..CK-7, CK-MIG-1, CK-RET-1      | **ADR text under-specifies the partial-trio case**: it says legacy is detected by `.safetensors` existence, while the implementation treats ANY split sidecar as authoritative and raises `CheckpointIncompleteError` on 1-2 (CK-2 pins the implementation). Recommend updating the ADR, not the code. |
| 009 AWQ               | group-quant search evaluates the same math as packed storage; `s > 1` direction                                | QUANT-3                             | partial: this report proves the shared group math/coverage, not the scale-search↔packed equivalence (LIMIT-QUANT-1)                                                                                                                                                                                    |
| 011 GGUF              | Q4_0/Q8_0 block layout, magic/metadata/alignment, reader/writer errors                                         | EXP-5                               | partial: only the Q4_0/Q8_0 block math is covered; container writer/reader are not (LIMIT-EXP-2)                                                                                                                                                                                                       |
| 014 ZeRO Stage-2      | all-reduce AVG into owner, discard non-owned grads, weights identical after step                               | DIST-4, DIST-5                      | partial: ownership/clipping are covered; the distributed Stage-2/3 equivalence needs multi-process gloo and is not covered (LIMIT-DIST-1)                                                                                                                                                              |
| 017 Structured output | JSON grammar + post-generation schema check + hard logit mask                                                  | JSON-1                              | partial: the schema validator is covered; the token-boundary grammar processor is not (LIMIT-SERV-1)                                                                                                                                                                                                   |

## Round 7: limitation closure and ADR alignment

| LIMIT         | Action in this round                                                                                                                                                                                                                                                        | Evidence / ADR change                                                                  | Residual (kept unproven unless stated) |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | -------------------------------------- |
| LIMIT-ATTN-1  | **Narrowed round 10.** PAGED-1 + ATTN-2 cover causal prefill, decode, GQA, mixed batches and a partial last block. Sparse/streaming masks are composed by the engine, not the kernel.                                                                                       | Residual: engine-level sparse mask composition is unproven here.                       |                                        |
| LIMIT-QUANT-1 | **Narrowed round 10.** QUANT-4 pins packed storage to the group-quant math; QUANT-3 covers group coverage. The full activation-weighted `_search_scale` coordinate search is pinned by the repo's own test, not re-proved here.                                             | Residual: search-vs-packed equivalence under calibration is outside this report.       |                                        |
| LIMIT-EXP-2   | **Narrowed round 10.** GGUF-1 covers the writer/reader container (metadata, tensor info/values, magic/version/counts, alignment, typed errors); EXP-5 covers block math.                                                                                                    | Residual: byte-level llama.cpp interoperability is an external check.                  |                                        |
| LIMIT-DIST-1  | **Kept unproven (explicit).** Multi-process Stage-2/3 equivalence needs gloo; the repo's `tests/training/distributed/test_zero_stage2_primitives.py` covers the primitives, and ADR-014 records the verification boundary. DIST-4/DIST-5 cover ownership and clipping only. | Unproven in this report; precondition: multi-process gloo run.                         |                                        |
| LIMIT-SERV-1  | **Narrowed round 10.** JSON-2 covers the grammar automaton (valid docs/prefixes, invalid docs, `json.loads` agreement, `done`/leading-whitespace rules); JSON-1 covers the schema validator.                                                                                | Residual: `GrammarConstrainedProcessor` token-boundary masking is outside this report. |                                        |

ADR corrections made (documentation only, no `src/` change): ADR-014's
``每个 step`` list still said ``reduce_scatter_tensor`` after the
"实现后修正" paragraph; it now names the actual per-parameter
``all_reduce(AVG)``. ADR-004/009/011/014/017 gained a
"Verification (invariants report)" section stating exactly what the executable
evidence covers. ADR-006 was already corrected by the lead (partial-trio
semantics).

## Round 8: proof reproducibility and ADR evidence audit

### Fresh-process hash-seed runs

The whole verification directory was run in three independent processes with
different `PYTHONHASHSEED` values, plus two clean runs during development:

| PYTHONHASHSEED | Command                                                          | Result     |
| -------------- | ---------------------------------------------------------------- | ---------- |
| 0              | `PYTHONHASHSEED=0 uv run --frozen pytest tests/verification`     | 148 passed |
| 1              | `PYTHONHASHSEED=1 uv run --frozen pytest tests/verification`     | 148 passed |
| 12345          | `PYTHONHASHSEED=12345 uv run --frozen pytest tests/verification` | 148 passed |

No order/hash/global-state dependence was observed. REPRO-1 adds a lightweight
fresh-process digest regression for the three state machines whose evidence
involves dicts/sets; REPRO-2 covers enumeration-order independence.

### Exhaustive checkers re-run with perturbed alphabets/sizes/seeds

| Checker             | Perturbation                                             | Evidence                                                                                                                                  | Result |
| ------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| BlockAllocator      | reversed op alphabet; Round-6 pool 4 + shuffled alphabet | `test_reproducibility.py::test_repro_2_...`, `test_independent_rechecks.py::test_recheck_ba_partition_with_a_different_pool_and_op_order` | pass   |
| BlockManager        | reversed alphabet; 3 layers / block_size 3 / 4 blocks    | `test_reproducibility.py::test_repro_2_...`, `test_independent_rechecks.py::test_recheck_bm_lockstep_...`                                 | pass   |
| SlotAllocator       | reversed alphabet; capacity 5                            | `test_reproducibility.py::test_repro_2_...`, `::test_recheck_slot_allocator_partition_with_other_capacity`                                | pass   |
| Scheduler           | reversed alphabet; max_batch/max_waiting 3               | `test_reproducibility.py::test_repro_2_...`, `::test_recheck_scheduler_capacity_and_fifo_with_other_limits`                               | pass   |
| Registry            | reversed alphabet; names c/d/e                           | `test_reproducibility.py::test_repro_2_...`, `::test_recheck_registry_semantics_with_other_names`                                         | pass   |
| Checkpoint paths    | new stems + reversed suffix order                        | `::test_recheck_ck1_resolution_with_other_stems_and_reverse_order`                                                                        | pass   |
| Distributed layouts | worlds 16/18/20                                          | `::test_recheck_distributed_layouts_for_worlds_16_18_20`                                                                                  | pass   |

The verdicts are stable under the declared perturbations; they remain bounded
checks (REPRO-2 tested, not proved).

### ADR Verification evidence audit

Every `## Verification (invariants report)` section in the five ADRs was parsed:
quoted invariant IDs and test names were checked against the report/test tree,
and quoted `tests/...py` paths against the filesystem. No drift was found.

| ADR                 | Evidence checked                                                                                                                | Result |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 004 Paged attention | PAGED-1 / ATTN-2 IDs are catalogued                                                                                             | match  |
| 009 AWQ             | `test_awq_search_matches_packed_dequantization` exists in `tests/quantization/test_awq_algorithm.py`; QUANT-3/QUANT-4 IDs exist | match  |
| 011 GGUF            | EXP-5 / GGUF-1 IDs exist                                                                                                        | match  |
| 014 ZeRO Stage-2    | DIST-4/DIST-5 IDs exist; `tests/training/distributed/test_zero_stage2_primitives.py` and `test_zero_optimizer.py` exist         | match  |
| 017 JSON grammar    | JSON-1/JSON-2 IDs exist; `tests/serving/test_structured_output.py` exists                                                       | match  |

The audit is executable as
`test_reproducibility.py::test_adr_verification_evidence_ids_files_and_names_are_live`.
(ADR files were not edited in this round; the write scope excluded them.)

### P23. Pipeline+DP layout (PP-1)

``pp_dp_layout`` uses ``divmod(rank, pp_size)`` for a positive divisor of the
world, exactly the mixed-radix bijection of P12: its inverse is
``rank = dp_rank * pp_size + pp_rank``, so every rank maps to one pair and every
pair in ``[0, dp_size) x [0, pp_size)`` is hit. ``pp_size <= 0`` normalizes to
``world_size`` (one DP group); the guards reject sizes that cannot tile the
world. Enumerated for worlds 1..12 and all divisors.

### P24. Pipeline stage partition (PP-2)

``partition_decoder_model`` computes boundaries ``floor(L * s / N)`` for
``s = 0..N``. The sequence is nondecreasing, starts at 0 and ends at
``L = len(transformer_blocks)``, so the sublists ``[b_s, b_{s+1})`` partition
``0..L-1`` exactly once and in order; each stage references the original block
objects. Consecutive floor boundaries differ by ``floor(L/N)`` or
``ceil(L/N)``, so stage sizes differ by at most one. Stage 0 is constructed with
the model's embedding and the last stage with final_norm/lm_head (shared
references); models without ``transformer_blocks`` raise ``NotImplementedError``
up front. The test checks identity, sizes and edge sharing for 1..6 stages.

### P25. IA3 merge algebra (PEFT-5)

IA3 forward is ``y = (x W^T + b) * l`` (per output channel). Merge stores
``W' = diag(l) W`` and ``b' = l * b`` and sets the active ``l = 1``; therefore
``y' = x W'^T + b' = l * (x W^T + b) = y``. A second merge is short-circuited on
``_merged_ia3_l`` (so it cannot snapshot ones or fold again). Unmerge restores
``l`` from the snapshot and computes ``W' / l`` and ``b' / l``, recovering the
pre-merge weights up to float32 round-off, then clears the marker; a second
unmerge returns immediately.

## Round 10: coverage audit

### Coverage matrix (module/subsystem vs. invariants)

| Subsystem                                                 | Current evidence                                    | Coverage    | Gaps                                                                                                              |
| --------------------------------------------------------- | --------------------------------------------------- | ----------- | ----------------------------------------------------------------------------------------------------------------- |
| Dense KV cache                                            | KV-1..KV-9, KV-7                                    | covered     | —                                                                                                                 |
| Paged attention / cache / allocator                       | PKV-1..7, BA-1..4, BM-1..5, ENG-2, PAGED-1, ATTN-2  | covered     | —                                                                                                                 |
| Scheduler / continuous batching                           | SLOT-1/2, SCH-1..4, ENG-1                           | covered     | —                                                                                                                 |
| Sampling / penalties                                      | SMP-1..8                                            | covered     | —                                                                                                                 |
| Registry / factory / export registry                      | REG-1..4, FAC-1/2, EXPORT-REG-1                     | covered     | —                                                                                                                 |
| Checkpoint format / migration / retention                 | CK-1..7, CK-MIG-1, CK-RET-1                         | covered     | —                                                                                                                 |
| Training step / pipeline loss                             | TRAIN-1, PP-2 (partition)                           | partial     | engine accumulation/clip ordering and pipeline parity not covered                                                 |
| Distributed layouts / ZeRO ownership / clipping           | DIST-1..5, PP-1                                     | partial     | TP sharding/collectives, FSDP wrapping/state-dict, Stage-2/3 multi-process equivalence not covered (LIMIT-DIST-1) |
| Quantization                                              | QUANT-1..4, EXP-5                                   | partial     | GPTQ/SmoothQuant/FP8 numerics and calibration not covered (LIMIT-COV-1)                                           |
| Streaming data                                            | DATA-1..4                                           | covered     | —                                                                                                                 |
| Data sources / dedup                                      | DEDUP-1/2 (new)                                     | partial     | compression wrappers, HF source, presets, fingerprints not covered                                                |
| Tokenization                                              | TOK-1..3                                            | partial     | `train_bpe` CLI path and tokenizer-vocab/model-vocab interaction not covered                                      |
| Export                                                    | EXP-1..5, EXPORT-REG-1, GGUF-1                      | partial     | ONNX graph verification, interop with external readers not covered                                                |
| Serving auth / errors / ids / JSON / middleware / metrics | AUTH-1/2, ERR-1, IDS-1, JSON-1/2, MW-1, MET-1 (new) | covered     | routers/SSE and full request lifecycle partly covered by repo tests                                               |
| PEFT (LoRA/adapter/IA3)                                   | PEFT-1..5                                           | partial     | nested IA3 disable is OPEN (DEF-8); prefix/AdaLoRA/BitFit/Pfeiffer/QLoRA not covered                              |
| Models / config                                           | FAC-1, TRAIN-1                                      | partial     | architecture branches (MoE, MLA, sparse) not invariants-covered                                                   |
| compat (HF loader/publisher)                              | —                                                   | not covered | high risk for checkpoint/weight compatibility                                                                     |
| evaluation / CLI / multimodal                             | —                                                   | not covered | lower priority for kernel invariants                                                                              |

### Round-10 new invariants

- **PP-1** proved: `pp_dp_layout` rank↔coordinate bijection (proof P23).
- **PP-2** proved: `partition_decoder_model` layer partition and shared edges
  (proof P24).
- **PEFT-5** proved: IA3 merge/unmerge forward/weight preservation (proof P25).
- **DEDUP-1/2** tested: per-pass/persisted dedup scope and survivor-count skip.
- **MW-1** tested: request-body limit rejection before buffering and 413 envelope.
- **MET-1** tested: ratio gauges validated before publish; token counter/histogram
  agreement.
- **TOK-3** tested: simple character tokenizer bijection/specials/error paths.
- **PEFT-4** OPEN counterexample (DEF-8): nested IA3 disable loses the scale.

No sampling artifact is promoted to proved; the new tested entries state their
finite/bounded evidence explicitly.

### P26. State-dict namespace normalization (STATE-1)

``_strip_compile_prefix`` removes ``_orig_mod.`` from EVERY key once any key
carries it (the helper normalizes a whole dict, not per key), preserving values;
a dict with no prefixed key is returned unchanged. ``_align_state_dict_keys``
compares ``prefixed_expected`` and ``prefixed_state``: it strips only when the
state is prefixed and expected is plain, adds the prefix only in the reverse
case, and is a no-op when they agree. Since stripping makes
``prefixed_state=False``, ``strip(align(plain, prefixed_expected))`` is the
plain dict again. Precondition: no two source keys collapse to one destination
key (otherwise the dict comprehension overwrites); the tests enumerate the four
prefix combinations and the empty dict.

### P27. PEFT adapter namespace stripping (STATE-2)

``_strip_peft_adapter_state`` first checks for any ``.base_layer.`` or
``.lora_`` key; if none, the input object is returned unchanged. Otherwise it
drops keys containing ``.lora_`` (adapter tensors are persisted by the PEFT
sidecar) and replaces ``.base_layer.`` with the plain namespace, leaving all
other keys/values untouched. The output therefore contains no ``.lora_`` or
``.base_layer.`` marker, so a second application takes the early-return path —
idempotence. The precondition is the documented one: adapter deltas are
available separately.

## Round 11: partial-domain invariants (distributed / quantization / export)

| Domain                              | New invariants                                                                                        | Evidence                                                  | Result                             |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ---------------------------------- |
| Distributed / pipeline / state dict | PP-3 (pipeline loss edges), STATE-1 (compile/expected-key namespace), STATE-2 (PEFT state-dict strip) | `test_coverage_round11.py` PP-3/STATE-1/2; proofs P26/P27 | STATE-1/2 proved; PP-3/DEF-9 fixed |
| Quantization                        | QUANT-5 (zero groups/config validation), QUANT-6 (GPTQ zero-scale geometry)                           | `::test_quant_5_...`, `::test_quant_6_...`                | tested                             |
| Export ONNX helpers                 | ONNX-1 (context window/cache geometry), ONNX-2 (RoPE generation-export rejection per layer)           | `::test_onnx_1_...`, `::test_onnx_2_...`                  | tested                             |

The three domains each gained two or more invariants. The quantization and ONNX
rows are helper-level contracts checked on finite inputs (not proves); the
distributed rows include DEF-9 (found, reported and fixed by the lead with
label/scale guards) and two proved normalization helpers.

## Round 12: remaining coverage (batching / tokenizer / state dict)

| Domain             | New invariants                                                                  | Evidence                                           | Result                                  |
| ------------------ | ------------------------------------------------------------------------------- | -------------------------------------------------- | --------------------------------------- |
| Map-style batching | DLOAD-1 (drop_last empty-epoch guard), DATA-5 (empty corpus/short sequences)    | `test_coverage_round12.py` DLOAD-1, DATA-5         | tested                                  |
| Tokenization       | TOK-4 (incremental decoder partial characters), TOK-5 (BPE empty/special-only)  | `::test_tok_4_...`, `::test_tok_5_...`             | tested                                  |
| State dict         | STATE-3 (mixed compile-namespace collision), STATE-4 (compile+PEFT composition) | `::test_state_3_...` (xfail), `::test_state_4_...` | STATE-4 tested; **STATE-3/DEF-10 OPEN** |

Empty/zero-length/drop_last edges are covered by DLOAD-1/DATA-5/TOK-4/TOK-5;
the mixed-namespace collision (DEF-10) was found, reported and fixed by the lead
with a collision check.

## Round 13: compat / evaluation / multimodal coverage

| Domain                     | New invariants                                                                                          | Evidence                                 | Result |
| -------------------------- | ------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ------ |
| Compat / HF weight mapping | COMPAT-1 (mapping injectivity/layer coverage/role split), COMPAT-2 (GGUF unmapped reporting)            | `test_coverage_round13.py` COMPAT-1/2    | tested |
| Evaluation metrics         | EVAL-1 (perplexity empty/all-ignored/single-token -> inf), EVAL-2 (accuracy/F1 empty/misaligned/tensor) | `::test_eval_1_...`, `::test_eval_2_...` | tested |
| Multimodal                 | MM-1 (patchify tiling/empty/shape checks), MM-2 (contrastive symmetric CE/shape)                        | `::test_mm_1_...`, `::test_mm_2_...`     | tested |

The three previously not-covered domains now have bounded CPU evidence. Full
HF loader strictness/publisher, optional generation metrics (ROUGE/BLEU/ChrF)
and the CLIP training loop remain outside this report; the empty-batch NaN in
`contrastive_loss` is recorded as a precondition (`LIMIT-MM-1`), not a
supported invariant.

## Round 2-3: resolution of the five unproven limits

Rounds 2-3 resolved the five limitations below. "In-tree" means the documented
production call paths in `src/`; "external" means a direct call to the public
class/method by another package or a future caller. Round 2 recorded the gaps,
round 3 applied and verified the guards.

| Limit       | Conclusion                                                                                                                                                                                                                                                        | Evidence (executable node ids)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Status                   | Suggested patch                                                       |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | --------------------------------------------------------------------- |
| LIMIT-KV-1  | Negative `start_pos` is rejected in eager mode (int -> ValueError; tensor -> ValueError after a host check) and in compiled graphs (`torch._check_tensor_all(start_pos >= 0)` -> RuntimeError), before any write. KV-8/KV-9 fixed.                                | `test_unproven_limits.py::test_def3_negative_start_pos_is_rejected_before_any_write`, `::test_def3_compiled_tensor_position_is_rejected`, `::test_def3_real_compiled_graph_rejects_negative_positions`; lead's `tests/core/test_cache_input_guards.py::test_dense_negative_scalar_start_pos_is_rejected_before_write`, `::test_dense_negative_tensor_start_pos_is_rejected_before_write`, `::test_dense_negative_tensor_start_pos_rejected_in_compiled_mode`, `::test_dense_negative_tensor_start_pos_rejected_through_torch_compile` | fixed (eager + compiled) | Guard implemented in both modes; no residual.                         |
| LIMIT-PKV-1 | Batch != 1 / mismatched k-v shapes are rejected before any table/token mutation; a later layer whose `S` differs from this step's layer-0 `S` raises before writing; `free` clears the step record.                                                               | `test_unproven_limits.py::test_def4_multi_row_update_is_rejected_before_any_state_change`, `::test_def4_mismatched_layer_token_count_is_rejected_before_write`; lead's `tests/core/test_cache_input_guards.py::test_paged_multi_row_update_is_rejected_before_any_state_change`, `::test_paged_mismatched_k_and_v_shapes_are_rejected_before_any_state_change`, `::test_paged_later_layer_with_a_different_token_count_is_rejected`                                                                                                   | fixed                    | Guards implemented as suggested.                                      |
| LIMIT-BM-1  | Public operations apply identical allocator calls to all layers from identical initial states (induction P7), so a later-layer-only failure is unreachable; forcing it requires mutating a private allocator.                                                     | `test_exhaustive_block_allocator.py::test_block_manager_matches_the_reference_over_every_operation_sequence`, `::test_block_manager_lifecycle_scan_depth_four`; `test_unproven_limits.py::test_limit_bm1_public_operations_never_expose_the_rollback_gap`, `::test_limit_bm1_partial_extension_requires_breaking_layer_lockstep`                                                                                                                                                                                                      | proved (public API)      | Optional defensive rollback, low priority (unreachable).              |
| LIMIT-FAC-1 | `from_config` returns `ModelFactory.build(model_type, **kwargs)`, which resolves through `MODEL_REGISTRY.get`; a replaced `"decoder"` builder IS used. The round-1 "bypasses the registry" claim was wrong.                                                       | `test_unproven_limits.py::test_limit_fac1_from_config_does_route_through_the_model_registry`; proof P8                                                                                                                                                                                                                                                                                                                                                                                                                                | proved (corrected)       | None.                                                                 |
| LIMIT-SMP-1 | NaN/`+inf` and rows with no finite entry raise at both sampling entry points; a `-inf` MASK ENTRY remains legal (pad/undecodable masks stay sampleable). The first guard iteration rejected all `-inf` and broke every engine request; the final guard allows it. | `test_unproven_limits.py::test_def5_non_finite_logits_are_rejected_and_inf_masks_are_allowed`; lead's `tests/inference/test_sampling_nonfinite_logits.py::test_greedy_sampling_refuses_non_finite_logits`, `::test_sampling_probs_refuses_non_finite_logits`, `::test_minus_inf_masks_are_still_sampleable`                                                                                                                                                                                                                           | fixed                    | Guard implemented as suggested (including the `-inf`-mask allowance). |

Round-2 corrections to round-1 text (kept here so the change is auditable):

- "batch>1 ... last wins" -> actually a loud `RuntimeError` (after partial
  mutation). See DEF-4.
- "from_config bypasses MODEL_REGISTRY" -> false; it routes through `build`.
  See P8/FAC-2.
- LIMIT-BM-1's "unproven" -> now proved unreachable via the public API, with
  the defensive gap kept as a low-priority note.

## Evidence index

Every node id in the tables above names an executable test. File links (relative
to this document):

| Evidence file                                                                                                                        | Content                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| [`test_exhaustive_block_allocator.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_exhaustive_block_allocator.py) | BA-1..BA-4, BM-1..BM-5 exhaustive state-space scans                 |
| [`test_exhaustive_scheduler.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_exhaustive_scheduler.py)             | SLOT-1/2, SCH-1..SCH-4, ENG-1                                       |
| [`test_exhaustive_registry.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_exhaustive_registry.py)               | REG-1..REG-4, FAC-1..FAC-2                                          |
| [`test_exhaustive_checkpoint.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_exhaustive_checkpoint.py)           | CK-1, CK-2, CK-4, CK-5 exhaustive matrices                          |
| [`test_kv_cache_invariants.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_kv_cache_invariants.py)               | KV-1..KV-6, PKV-1..PKV-6                                            |
| [`test_sampling_invariants.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_sampling_invariants.py)               | SMP-1..SMP-8                                                        |
| [`test_checkpoint_roundtrip.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_checkpoint_roundtrip.py)             | CK-3, CK-6, CK-7                                                    |
| [`test_counterexamples.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_counterexamples.py)                       | DEF-1/DEF-2 regression and engine-level repro                       |
| [`test_unproven_limits.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_unproven_limits.py)                       | LIMIT-KV-1/PKV-1/BM-1/FAC-1/SMP-1 resolution, DEF-3/4/5, KV-7, KV-9 |
| [`test_cache_input_guards.py`](https://github.com/pplmx/llm/blob/main/tests/core/test_cache_input_guards.py)                         | Round-3 KV/paged input guards (lead regression file)                |
| [`test_sampling_nonfinite_logits.py`](https://github.com/pplmx/llm/blob/main/tests/inference/test_sampling_nonfinite_logits.py)      | Round-3 non-finite logits guard (lead regression file)              |

Run one node by id, e.g.:

```bash
uv run --frozen pytest   "tests/verification/test_exhaustive_block_allocator.py::test_block_manager_lifecycle_scan_depth_four" -q
```

### P7. Lockstep induction makes the missing rollback unreachable (BM-5)

Premise: before any public manager operation, every layer allocator is in an
identical state (same free deque order, refcounts, pins); this holds initially.
Each public operation applies the same allocator calls to every layer, in the
same order:

- `allocate_sequence`/`extend_sequence`: `allocate_n(need)` per layer;
- `free_sequence`: `free_all(table)` per layer, same ids and order;
- `fork_sequence`/`allocate_sequence_shared_prefix`: validate all layers first,
  then `fork` the same ids on each layer;
- `cow_block`: `copy_on_write(block)` per layer; identical state implies the
  same sharedness and the same left-most free block;
- `pin_blocks`/`unpin_blocks`: validate every layer, then apply the same ops;
- `reset`: resets every layer.

Step: if layer 0 succeeds, every later layer faces the same free count/deque and
block state, so it succeeds and returns the same block ids; if an allocation is
impossible, layer 0 fails before any mutation and the earlier-layer rollback
loop has nothing to free. By induction no operation can fail after a later
layer was mutated, so `extend_sequence`/`cow_block` need no internal rollback
for public-API states. The exhaustive managers scan re-checks layer equality
after every transition; the forced-divergence test shows the gap is only
reachable by mutating a private allocator.

### P8. `from_config` routes through the registry (FAC-2)

`ModelFactory.from_config` has a single return statement at its end:
`return ModelFactory.build(model_type, **kwargs)`; both branches only compute
`kwargs`. `ModelFactory.build` begins with `builder = MODEL_REGISTRY.get(model_type)`.
Therefore every successful `from_config` call uses the same registry entry
`build` would use, including a replaced `"decoder"` builder. Executable check:
the test replaces `"decoder"` with a probe, observes the probe's return value
and kwargs, and restores the original in a `finally`.

### P9. Negative `start_pos` cannot arise from in-tree callers (KV-8)

`update_at_indices` is reached from attention only when `batch_indices` is not
``None`` (`mha.py`, `mla.py`); `DecoderModel` then forwards `position_ids` as
`start_pos` (`decoder.py:292`). In `src/` the only producer of `batch_indices`
is the continuous-batching engine (`batch_engine.py:882/907`). Its position
vectors are built at `batch_engine.py:785` (`prefix_len - 1`), `:805`
(`len(input_ids) - 1`), `:809/:812` (`range(len(ids))`), `:816`
(`seq.total_len - 1`). Prompts are non-empty (schema `min_length=1`), prefix
entries are only registered for non-empty prompts, and the padded columns are
zeros, so every element is `>= 0`. Eager/direct model calls do not pass
`batch_indices` and therefore use the dense `KVCache.update` path. The guard is
still missing for external direct callers (DEF-3).

### P10. Paged batch=1 and per-layer S consistency are structural in-tree (PKV-5/PKV-7)

`_forward_paged` writes row by row: `k[b : b + 1, ...]` and `v[b : b + 1, ...]`
(`mha.py:472`, `mla.py:538`), so the batch dimension handed to
`PagedKVCache.update` is exactly 1. For each row, `n` is derived from the same
`attn_mask` in every layer (`(~attn_mask[:, 0, :, 0]).sum(dim=-1)`); the decoder
builds/receives the mask once and passes the same tensor to every transformer
block, so all layers compute the same `S` for that row. Direct external callers
of `PagedKVCache.update` are not covered by this argument (DEF-4).

## Counterexamples

### DEF-1: paged prefix entry named a freed physical block (fixed)

**Invariant violated:** PKV-3/PKV-4/ENG-2 — a prefix-cache entry may only name
allocated blocks, and replay must succeed while the entry is advertised.

**Minimal unit input** (block_size=2, one layer):

```python
from llm.core.paged_attention.paged_kv_cache import PagedKVCache
import torch

cache = PagedKVCache(
    num_layers=1,
    num_kv_heads=1,
    head_dim=2,
    num_blocks=8,
    block_size=2,
    device="cpu",
    dtype=torch.float32,
    enable_prefix_cache=True,
)
toks = [1, 2, 3]
rows = torch.zeros(1, 3, 1, 2)
cache.update(0, rows, rows)  # A: table [0, 1]
cache.add_prefix(0, toks, cache.get_block_table(0))  # entry -> [0, 1]
cache.stage_prefix(1, [0, 1], 2)  # B shares the prefix
cache.update(0, rows[:, :1], rows[:, :1])  # A COWs block 1 -> A.table [0, 2]
cache.update(1, rows[:, 2:], rows[:, 2:])  # B writes the idempotent last token
cache.free(1)  # B frees block 1 (no pin existed)
cache.stage_prefix(2, cache.try_get_prefix_blocks(toks), 2)  # pre-fix: ValueError
```

**Actual (pre-fix):** `ValueError: Block 1 is not allocated`; the failing call
had already forked block 0 on every layer (`ref_counts[0]` 1 -> 2) with no
sequence owning the extra reference, i.e. a permanent leak. If block 1 had been
reallocated by another sequence first, `stage_prefix` would have succeeded while
sharing that sequence's K/V — a cross-request contamination hazard.

**Engine-level repro (pre-fix):** tiny 1-layer model, `use_paged_attention=True`,
`enable_prefix_cache=True`, `block_size=2`, tokenizer encoding every prompt to
`[1, 2, 3]`:

1. `add A("abc", max_new=4); step()` — A prefills blocks [0, 1] and registers the prefix.
2. `add B("abc", max_new=1); step()` — A decodes and B stages the prefix in the
   same batch; A COWs block 1, B finishes and releases it. The prefix entry
   still names [0, 1].
3. `add C("abc", max_new=1); step()` — pre-fix raised the same `ValueError` in
   `_lock_step_pre`. Every later `step()` re-raised (A also stopped decoding:
   engine livelock), and each retry inflated `ref_counts[0]` (measured 2 -> 3 ->
   4 -> 5).

**Expected:** step 3 succeeds, A keeps advancing, and teardown returns every
block.

**Root cause:** entries stored a snapshot of physical block ids and kept no
reference. The owner's own COW remapped its table away from the boundary block;
when the replayer released its copy, the block returned to the free list while
the entry still named it. `PagedKVCache.free` only removed the entry of the
sequence being freed, not entries pointing at blocks freed by someone else.

**Fix (in-tree):** independent `pin_counts` (pins keep a block allocated but do
not make it look shared); `add_prefix` pins the entry's blocks, and
`free`/LRU-eviction/re-registration unpin them; `PrefixCache.add` returns the
evicted hash so its pins can be released. Regression tests:
[`tests/core/test_paged_prefix_pinning.py`](https://github.com/pplmx/llm/blob/main/tests/core/test_paged_prefix_pinning.py),
[`tests/serving/test_prefix_cache_engine_regression.py`](https://github.com/pplmx/llm/blob/main/tests/serving/test_prefix_cache_engine_regression.py),
and [`tests/verification/test_counterexamples.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_counterexamples.py)
(this report's own pins).
**Status: counterexample -> fixed**; not proved.

### DEF-2: non-atomic shared-prefix staging (fixed)

**Invariant violated:** BM-4 — a rejected shared-prefix stage must fork nothing.

**Minimal input:** `BlockManager(num_blocks=4, block_size=2, num_layers=2)`,
allocate sequence 0 with 1 token (block 0), then

```python
manager.allocate_sequence_shared_prefix(1, [0, 1], 1)  # block 1 is free
```

**Actual (pre-fix):** looped layers/blocks, forked block 0 on layer 0, then
raised `ValueError: Block 1 is not allocated`, leaving layer 0 with
`ref_count[0] == 2` while no sequence named it (leak; with more layers, layer-0
vs layer-1 divergence). **Expected:** `ValueError` with all counts unchanged.

**Fix (in-tree):** validate every block on every layer — and reject duplicate
ids — before the first fork. Regression tests:
[`tests/verification/test_counterexamples.py`](https://github.com/pplmx/llm/blob/main/tests/verification/test_counterexamples.py)
(`test_def2_bad_prefix_is_rejected_before_any_block_is_forked`) and the pinning
regression files listed under DEF-1.
**Status: counterexample -> fixed**; not proved.

## Round-3 counterexamples: fixed (DEF-3, DEF-4, DEF-5)

DEF-3/4/5 were recorded in round 2 and fixed in round 3 by the lead's input
guards (`src/llm/core/kv_cache.py`, `src/llm/core/paged_attention/paged_kv_cache.py`,
`src/llm/generation/sampling.py`). The pre-fix measurements are kept so a
regression is recognisable. Lead regression files (not modified here):

- [`tests/core/test_cache_input_guards.py`](https://github.com/pplmx/llm/blob/main/tests/core/test_cache_input_guards.py)
- [`tests/inference/test_sampling_nonfinite_logits.py`](https://github.com/pplmx/llm/blob/main/tests/inference/test_sampling_nonfinite_logits.py)

### DEF-3: negative `start_pos` (KV-8/KV-9, fixed)

Pre-fix, an 8-slot `KVCache` silently wrapped a scalar position:

```python
cache = KVCache(1, 8, 1, 2, device="cpu", dtype=torch.float32)
k = torch.ones(1, 1, 1, 2)
cache.update_at_indices(torch.tensor([0]), k, k, -2)  # wrote position 6, no error
```

Fixed behaviour: int and tensor negative positions raise
`ValueError: start_pos must be >= 0` before the overflow check and before any
write; the test asserts the buffer stays zero. Evidence:
`test_unproven_limits.py::test_def3_negative_start_pos_is_rejected_before_any_write`
plus the lead's `test_dense_negative_scalar_start_pos_is_rejected_before_write`
and `test_dense_negative_tensor_start_pos_is_rejected_before_write`.

**Compiled half (KV-9, fixed):** while `torch.compiler.is_compiling()` the
tensor guard cannot use `.item()`, so it lowers
`torch._check_tensor_all(start_pos >= 0, "start_pos must be >= 0")` into the
graph; a negative tensor position raises `RuntimeError` inside the compiled
function instead of wrapping, and the eager path keeps its `ValueError`.
Evidence: `test_def3_compiled_tensor_position_is_rejected` (monkeypatched
branch) and `test_def3_real_compiled_graph_rejects_negative_positions`
(`torch.compile(backend="eager", fullgraph=True)`), plus the lead's
`test_dense_negative_tensor_start_pos_rejected_in_compiled_mode` and
`test_dense_negative_tensor_start_pos_rejected_through_torch_compile`.

### DEF-4: paged multi-row / per-layer token count (PKV-5/PKV-7, fixed)

Pre-fix 4a (block_size=2): the broadcast error arrived *after* state mutation:

```python
cache.update(0, rows, rows)  # 2 tokens, table [0]
try:
    cache.update(0, torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2))
except RuntimeError:
    pass
# pre-fix: num_tokens 3, table [0, 1] even though K/V was never written
```

Fixed behaviour: `ValueError: PagedKVCache.update expects exactly one row per
seq_id` (or `k_new and v_new must have the same shape`) is raised before
`allocate_sequence`/`extend_sequence`; the test asserts the full sequence/block
snapshot is unchanged for both an existing and a new sequence.
Pre-fix 4b: layer 0 wrote `S=2`, layer 1 wrote `S=1` and silently landed at the
shifted offset. Fixed: a later layer whose `S` differs from this step's layer-0
`S` raises `ValueError: layer 1 writes 1 tokens ... but layer 0 wrote 2` before
writing; correct pairing still writes both layers; `free` clears the recorded
step length (a fresh sequence cannot inherit a stale value). Evidence:
`test_unproven_limits.py::test_def4_multi_row_update_is_rejected_before_any_state_change`,
`::test_def4_mismatched_layer_token_count_is_rejected_before_write`, plus the
lead's `test_paged_multi_row_update_is_rejected_before_any_state_change`, `test_paged_mismatched_k_and_v_shapes_are_rejected_before_any_state_change` and `test_paged_later_layer_with_a_different_token_count_is_rejected`.

### DEF-5: non-finite logits (SMP-7, fixed)

Pre-fix, greedy sampling silently emitted token 0 for a non-finite row:

```python
sample_next_token(torch.tensor([float("nan"), 1.0, 2.0]), temperature=0.0)  # -> 0
```

Fixed behaviour: `_require_finite_logits` runs at both sampling entry points:

- NaN and `+inf` raise `ValueError: logits must not contain NaN or +inf`;
- a row with no finite entry raises
  `logits must contain at least one finite entry per row`;
- a `-inf` ENTRY remains a legal mask: `mask_undecodable_logits` tails and the
  engine's pad-token mask keep working (the distribution is renormalised over
  the finite entries). This distinction is important: the first iteration of
  the guard rejected all `-inf` and broke every engine request whose pad token
  differs from EOS; the final guard allows mask entries.

Evidence:
`test_unproven_limits.py::test_def5_non_finite_logits_are_rejected_and_inf_masks_are_allowed`,
plus the lead's `test_greedy_sampling_refuses_non_finite_logits`,
`test_sampling_probs_refuses_non_finite_logits` and
`test_minus_inf_masks_are_still_sampleable`.

## Counterexample fixed: DEF-6 (DATA-4)

### DEF-6: streaming snapshot/resume dropped the buffered tail (fixed)

The pre-fix window loop (and the `state.token_buffer` assignment) lived INSIDE
the per-line loop in `StreamingTextDataset.__iter__`, producing two symptoms of
the same missing persist/flush:

1. **A full buffer at source exhaustion was never emitted after resume.** With
   `texts=["a", "bb"]`, `max_seq_len=2`, `overlap=1`, tokens are
   `[97, 98, 98]`; the uninterrupted run emits `[[97, 98], [98, 98]]`. A
   snapshot after the first window stored `line_index == 2` (all lines read)
   and `token_buffer == [98, 98]` (exactly one more window); a fresh dataset
   from that payload skipped both lines (source exhausted), the line-loop body
   never ran, and the resumed run yielded **nothing**.
2. **A sub-window tail was never persisted.** With `max_seq_len=4`, the same
   tokens produce no window, but `state.token_buffer` stayed `[]` instead of
   `[97, 98, 98]`, so a snapshot could not resume those tokens.

**Fix (in `src/llm/data/datasets/streaming.py`):** the buffer is persisted
immediately after every line's `extend` (even with no complete window), window
emission is factored into `iter_windows`, and after the source loop the same
stride loop drains any remaining complete window. Regression tests:

- `test_streaming_resume_after_a_partial_window_does_not_drop_the_buffered_window`
  (resumed output is `[[98, 98]]`; `first + resumed == full`);
- `test_streaming_snapshot_persists_a_sub_window_tail` (snapshot round-trips
  `[97, 98, 98]`);
- `test_streaming_resume_at_window_boundaries_continues_exactly` (boundary);
- `test_streaming_snapshot_after_source_exhaustion_resumes_without_duplicates`
  (the new drain does not replay data after a full pass);
- lead's `tests/data/test_streaming.py` (23 passed).

**Status: counterexample -> fixed**; not proved (the resume equivalence is
tested over a finite grid, not proved for arbitrary streams).

## Counterexample fixed: DEF-7 (AUTH-2)

### DEF-7: `is_loopback` trusted any host string beginning with `127.` (fixed)

Pre-fix, `is_loopback` returned `host.startswith("127.")` without parsing an IP
literal. A DNS name was therefore misclassified:

```python
from llm.serving.auth import assert_safe_bind, is_loopback

assert is_loopback("127.attacker.example") is True  # pre-fix (wrong)
assert_safe_bind("127.0.0.1.example.com", None)  # pre-fix: no error
```

The bind host is resolved by the server, so an attacker-controlled DNS name
whose authority starts with `127.` could pass the fail-closed anonymous-bind
guard and, if it resolved to a public address, serve instruction-generating
endpoints without a key.

**Fix (in `src/llm/serving/auth.py`):** `is_loopback` now parses the value with
`ipaddress.ip_address` (special-casing the exact `localhost` name, bracketed
IPv6 and IPv4-mapped IPv6) and treats any non-literal as non-loopback. The guard
therefore raises for `assert_safe_bind("127.attacker.example", None)`.

Regression tests:

- `test_serving_invariants.py::test_auth_2_loopback_classification_parses_ip_literals_only`
  (127-prefixed names false, safe-bind raises, and the real loopback literals
  `127.5.6.7`/`[::1]`/`::ffff:127.0.0.1`/`localhost` still accepted);
- lead's `tests/serving/test_api_key.py`:
  `TestIsLoopback::test_127_prefixed_hostnames_are_not_loopback` (3
  parametrized hosts) and
  `::test_safe_bind_rejects_a_127_prefixed_hostname_without_key`.

**Status: counterexample -> fixed**; not proved (the classification is tested
over a finite host matrix, not all strings).

## Counterexample fixed: DEF-8 (PEFT-4)

### DEF-8: nested `disable_ia3` overwrote the saved scale (fixed)

Pre-fix, `disable_ia3` unconditionally snapshotted ``ia3_l`` and filled it with
ones; a second call snapshotted the ones, so a later ``enable_ia3`` restored ones
instead of the trained scale (same defect class the LoRA/adapter paths already
guarded against).

**Fix (in `src/llm/core/ia3.py`, applied by the lead):** snapshot only when no
``_original_ia3_l`` exists, and skip an already-merged wrapper (its scale is
folded into the base weight; there is nothing to disable). Guard 47 in
``verify_guards`` pins the guard.

Regression tests:

- `test_coverage_round10.py::test_peft_4_ia3_disable_enable_nests_and_preserves_the_scale`
  (nested disable restores `[2, 3]`; merged disable is a no-op and unmerge
  restores the scale);
- lead's `tests/core/test_ia3_disable_nested.py`:
  `test_nested_disable_restores_the_trained_scale`,
  `test_disable_then_enable_then_disable_again_still_snapshots`,
  `test_merged_wrapper_disable_is_a_noop_and_unmerge_restores_the_scale`.

**Status: counterexample -> fixed**; not proved (finite state-machine test).

## Counterexample fixed: DEF-9 (PP-3)

### DEF-9: pipeline `lm_shift_loss` returned NaN for all-ignored batches / bad scale (fixed)

Pre-fix, `lm_shift_loss` divided the shifted cross-entropy by ``scale`` without
the scale/finite checks the serial LM task has. An all-``-100`` label tensor made
every CE term ignored (``0/0``), and ``scale <= 0`` divided by zero or flipped
the sign; both returned ``nan`` silently.

**Fix (in `src/llm/training/distributed/pipeline.py`, applied by the lead):**
validate ``scale`` is finite and ``> 0``, then explicitly reject a shifted-label
tensor whose labels are all ``-100`` **before** cross-entropy. The guard is
deliberately label/scale-based rather than ``torch.isfinite(loss)``: torch's
pipeline metadata inference calls this loss with empty inference targets whose
logits are all NaN, so a finite-loss check would reject a healthy real batch
(reported by the lead as measured; guard 48).

Regression tests:

- `test_coverage_round11.py::test_pp_3_pipeline_loss_rejects_all_ignored_targets_and_nonpositive_scale`
  (all-ignored, four invalid scales, healthy scale-once, length-1 sequence);
- lead's `tests/training/distributed/test_pipeline_loss_guards.py` (6 tests,
  guard `pipeline-loss-all-ignored` / guard 48).

**Status: counterexample -> fixed**; not proved. Precondition/limit:
`LIMIT-PIPE-2` — non-finite **logits** with otherwise-valid labels are not
rejected by this helper (intentional, because the metadata-inference path passes
empty targets with NaN logits); callers must not feed non-finite logits on real
batches.

## Counterexample fixed: DEF-10 (STATE-3)

### DEF-10: mixed compiled/uncompiled namespace silently dropped a key (fixed)

Pre-fix, `_strip_compile_prefix`/`_align_state_dict_keys` normalized the
`_orig_mod.` namespace with a dict comprehension. A state dict containing both
spellings of one logical key kept the last value and silently dropped the
other.

**Fix (in `src/llm/training/distributed/parallel.py`, applied by the lead):**
normalization detects duplicate destination keys and raises
``ValueError("conflicting compiled/plain keys for ...")``; `_align_state_dict_keys`
normalizes first and reuses the same collision check. Unique mixed namespaces
still normalize (no false rejection). Guard 49
`state-dict-mixed-namespace-collision`, mutation-RED verified.

Regression tests:

- `test_coverage_round12.py::test_state_3_mixed_compile_namespace_collision_fails_loud`
  (both helpers raise; unique mixed namespace still works);
- lead's `tests/training/distributed/test_state_dict_namespace.py` (4 tests:
  strip/align duplicate rejection, unique mixed normalization, value
  preservation).

**Status: counterexample -> fixed**; not proved.

## Limitations and unproven boundaries

| Limit          | Description                                                                                                                                                                                                                                                                                                                          | Consequence                                                                                                                                               |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| LIMIT-KV-1     | **Resolved round 4 -> KV-8 and KV-9 fixed.** Negative `start_pos` raises in eager (`ValueError`) and inside compiled graphs (`RuntimeError` via `torch._check_tensor_all`), before any write.                                                                                                                                        | No residual.                                                                                                                                              |
| LIMIT-KV-2     | Dense `KVCache` has one `seq_len` for all batch rows; rows missing from an update are not invalidated.                                                                                                                                                                                                                               | Callers must advance every row in lockstep (this is how the eager backend uses it).                                                                       |
| LIMIT-KV-3     | `FunctionalKVCache` stores references to the caller's `k_new`/`v_new` and requires a constant batch size. This is the implemented contract recorded as KV-7 (history is the concatenation of the supplied objects); callers must not mutate previous inputs and must not change the batch size (the latter raises before appending). | Mutating an earlier tensor changes later history; changing batch raises loudly. Not an immutability guarantee.                                            |
| LIMIT-PKV-1    | **Resolved round 3 -> PKV-5/PKV-7 fixed.** batch/shape and per-layer `S` are validated before mutation; in-tree callers were already compliant (P10).                                                                                                                                                                                | Fixed for external callers too.                                                                                                                           |
| LIMIT-BM-1     | **Resolved in round 2 -> BM-5 proved.** The missing rollback in `extend_sequence`/`cow_block` is unreachable via the public API because per-layer lockstep makes a later-layer-only failure impossible (P7). Forcing it requires mutating a private allocator. Optional defensive rollback patch only.                               | Public API: no reachable input.                                                                                                                           |
| LIMIT-REG-1    | A warm-up that registers some entries and then raises leaves those entries in place; the retry runs `register` again and can raise "already registered".                                                                                                                                                                             | The `ensure_*` bootstraps are expected to be restartable; a non-restartable one can wedge the registry into repeated duplicate errors (loud, not silent). |
| LIMIT-FAC-1    | **Resolved in round 2 -> FAC-2 proved; round-1 claim was WRONG.** `from_config` does route through `MODEL_REGISTRY` (P8); a replaced `"decoder"` builder is used. No patch needed.                                                                                                                                                   | —                                                                                                                                                         |
| LIMIT-CK-1     | Atomic-write durability under a real crash (power loss between temp write and rename) is argued from temp+fsync+rename, not injected/tested.                                                                                                                                                                                         | No test kills the process mid-write; the no-residue/completeness half is tested.                                                                          |
| LIMIT-SMP-1    | **Resolved round 3 -> SMP-7 fixed.** NaN/+inf and all-`-inf` rows raise; `-inf` mask entries are allowed and keep zero mass.                                                                                                                                                                                                         | Fixed.                                                                                                                                                    |
| LIMIT-DATA-1   | **Resolved round 6 -> DATA-4 fixed.** The dataset now persists `token_buffer` after every line extend and drains remaining complete windows after the source loop; snapshot/resume is exact for the buffered tail and a full pass does not replay.                                                                                   | Fixed; regression tests listed under DEF-6.                                                                                                               |
| LIMIT-AUTH-1   | **Resolved round 8 -> AUTH-2/DEF-7 fixed.** `is_loopback` now parses IP literals (`ipaddress`) and treats DNS names as non-loopback; `127.`-prefixed names raise in `assert_safe_bind` without a key.                                                                                                                                | Fixed; regressions listed under DEF-7.                                                                                                                    |
| LIMIT-EXP-1    | TorchScript export fidelity is tested on one tiny CPU model; `torch.jit` is deprecated on Python 3.14 and tracing generalisation is not proved.                                                                                                                                                                                      | A future graph may trace differently without the test catching it.                                                                                        |
| LIMIT-TOK-1    | BPE round-trip correctness relies on the external `tokenizers` ByteLevel decoder and is tested on finite samples; `lowercase=True` is lossy by design.                                                                                                                                                                               | Arbitrary Unicode coverage is a library property, not proved here.                                                                                        |
| LIMIT-ATTN-1   | **Narrowed round 10.** PAGED-1 + ATTN-2 cover causal prefill, decode, GQA, mixed batches and a partial last block. Sparse/streaming masks are composed by the engine, not the kernel.                                                                                                                                                | Residual: engine-level sparse mask composition is unproven here.                                                                                          |
| LIMIT-QUANT-1  | **Narrowed round 10.** QUANT-4 pins packed storage to the group-quant math; QUANT-3 covers group coverage. The full activation-weighted `_search_scale` coordinate search is pinned by the repo's own test, not re-proved here.                                                                                                      | Residual: search-vs-packed equivalence under calibration is outside this report.                                                                          |
| LIMIT-EXP-2    | **Narrowed round 10.** GGUF-1 covers the writer/reader container (metadata, tensor info/values, magic/version/counts, alignment, typed errors); EXP-5 covers block math.                                                                                                                                                             | Residual: byte-level llama.cpp interoperability is an external check.                                                                                     |
| LIMIT-DIST-1   | **Kept unproven (explicit).** Multi-process Stage-2/3 equivalence needs gloo; the repo's `tests/training/distributed/test_zero_stage2_primitives.py` covers the primitives, and ADR-014 records the verification boundary. DIST-4/DIST-5 cover ownership and clipping only.                                                          | Unproven in this report; precondition: multi-process gloo run.                                                                                            |
| LIMIT-SERV-1   | **Narrowed round 10.** JSON-2 covers the grammar automaton (valid docs/prefixes, invalid docs, `json.loads` agreement, `done`/leading-whitespace rules); JSON-1 covers the schema validator.                                                                                                                                         | Residual: `GrammarConstrainedProcessor` token-boundary masking is outside this report.                                                                    |
| LIMIT-REPRO-1  | Reproducibility is tested on three explicit `PYTHONHASHSEED` values and one machine/CPython; order-independence is checked for the declared checker alphabets, not proved for every seed/ordering.                                                                                                                                   | A future hash/order dependence outside the sampled seeds would not be caught.                                                                             |
| LIMIT-PIPE-2   | Non-finite logits with valid labels are not rejected by `lm_shift_loss` by design: pipeline metadata inference calls it with empty targets whose logits are all NaN, so an `isfinite(loss)` guard would false-positive. Real batches must supply finite logits.                                                                      | A caller feeding NaN logits still gets a NaN loss.                                                                                                        |
| LIMIT-STATE-1  | **Resolved round 14 -> DEF-10 fixed.** Mixed `_orig_mod.`/plain keys now raise a named collision error; unique mixed namespaces normalize; collision guard 49 pins it.                                                                                                                                                               | Fixed.                                                                                                                                                    |
| LIMIT-COMPAT-1 | Only the weight-mapping/GGUF conversion helpers are covered; full `from_pretrained` strictness (missing/unexpected keys, dtype/shape mismatch), HF publisher/model-card generation are not.                                                                                                                                          | A malformed HF checkpoint can still load partially outside this report.                                                                                   |
| LIMIT-EVAL-1   | Perplexity/accuracy/F1 empty boundaries are covered; ROUGE/BLEU/ChrF (optional dependencies) and the lm-eval harness adapters are not.                                                                                                                                                                                               | Generation-quality metric regressions are outside this report.                                                                                            |
| LIMIT-MM-1     | `contrastive_loss(torch.empty(0, 0))` returns NaN; an empty batch is a documented precondition, not a supported training batch.                                                                                                                                                                                                      | Callers must not run a contrastive step on an empty batch.                                                                                                |
| LIMIT-PIPE-1   | **Resolved round 13 -> DEF-9 fixed.** `lm_shift_loss` validates finite `scale > 0` and rejects all-ignored shifted labels before CE; healthy loss scaling is pinned by verification + lead regressions.                                                                                                                              | Fixed.                                                                                                                                                    |
| LIMIT-PEFT-1   | **Resolved round 12 -> DEF-8 fixed.** `disable_ia3` snapshots only on the first disable and skips merged wrappers; nested disable/enable and merged no-op + unmerge are pinned by verification and lead regressions.                                                                                                                 | Fixed.                                                                                                                                                    |
| LIMIT-COV-1    | Coverage audit gaps not yet invariants: TP sharding/collectives, FSDP wrap/state-dict, GPTQ/SmoothQuant/FP8 numerics, HF loader/publisher, evaluation/CLI, and most PEFT subclasses.                                                                                                                                                 | High-risk domains remain covered only by repo tests, not by this report.                                                                                  |
| LIMIT-SMP-2    | `mask_undecodable_logits(logits, 0)` masks every logit; the following softmax is NaN and `multinomial` raises.                                                                                                                                                                                                                       | Precondition: tokenizer vocab size >= 1.                                                                                                                  |
| LIMIT-SCH-1    | Two active copies of the same request id (the documented double-add cleanup contract) share one slot and sample independently; output correctness under that state is not specified.                                                                                                                                                 | Intentional for generator cleanup; not a correctness guarantee.                                                                                           |
| LIMIT-ENG-1    | Engine tests are property tests against a tiny deterministic model; they do not enumerate thread interleavings.                                                                                                                                                                                                                      | ENG-1 is `tested`, not proved; the lock ordering argument lives in code comments, not in this report.                                                     |

## Revision history

- Round 1: catalogued 51 invariants; 36 proved (18 exhaustive), 6 tested,
  4 counterexample -> fixed (DEF-1, DEF-2), 5 unproven; 82 tests.
- Round 2: resolved the five unproven limits. Added KV-8
  (negative `start_pos`, open) and PKV-7 (per-layer `S`, open); upgraded BM-5
  and FAC-2 to proved (P7, P8); reclassified PKV-5 and SMP-7 as open
  counterexamples (DEF-4, DEF-5). Added P7-P10, the Round-2 resolution table,
  open counterexamples DEF-3/4/5 and the suggested patches. Corrected two
  round-1 statements: `batch > 1` is a loud `RuntimeError` (not "last wins"),
  and `from_config` does route through `MODEL_REGISTRY`. Totals: 53 invariants,
  38 proved, 6 tested, 4 fixed, 4 open, 1 unproven; 90 tests.
- Round 3: the lead's input guards fixed DEF-3 (eager negative
  `start_pos`, KV-8), DEF-4 (paged batch/shape and per-layer `S`, PKV-5/PKV-7)
  and DEF-5 (non-finite logits, SMP-7; `-inf` mask entries stay legal). Updated
  statuses and evidence to the lead's regression files plus this directory's
  tests; the compiled-mode tensor guard remains a deliberately open residual
  (KV-9). Totals: 54 invariants, 38 proved, 6 tested, 8 fixed, 1 open, 1
  unproven; 91 tests.
- Round 4: closed KV-9 (compiled graph now lowers `start_pos >= 0` to
  `torch._check_tensor_all`, raising `RuntimeError`) and resolved KV-7 by
  restating it as the implemented contract (history aliases the supplied tensor
  objects; batch size must stay constant and a change raises before appending;
  proof P11 + two tests). Totals: 54 invariants, 39 proved, 6 tested, 9 fixed,
  0 open, 0 unproven; 94 tests.
- Round 5 (task-10): expanded coverage to training/distributed/quantization/streaming.
  Added TRAIN-1 (LM masked loss), DIST-1..DIST-5 (TP/3D layouts, ZeRO
  ownership, TP-aware clipping), QUANT-1..QUANT-3 (fake-quant lattice/scale,
  AWQ group coverage), DATA-1..DATA-3 (shard keys, line partition, stride
  windows), and DATA-4 (snapshot/resume) which is an OPEN counterexample
  DEF-6: the streaming iterator does not persist a sub-window tail and does not
  flush a full buffer after resume at source exhaustion (two strict-xfail pins).
  Totals: 67 invariants, 51 proved (25 exhaustive/bounded), 6 tested, 9 fixed,
  1 open, 0 unproven; 107 passed + 2 xfailed (109 collected).
- Round 6: DEF-6 fixed in `src/llm/data/datasets/streaming.py` (persist the
  buffer after every line extend; drain remaining complete windows after the
  source loop via `iter_windows`). Converted the two strict-xfail pins into
  ordinary passing regressions and added a "snapshot after a complete pass
  emits no duplicates" test. Totals: 67 invariants, 51 proved, 6 tested,
  10 fixed, 0 open, 0 unproven; 110 passed.
- Round 7 (task-12): expanded coverage to export/serving/PEFT/checkpoint
  migration-retention/tokenizer. Added EXP-1..EXP-5 (clamp/dummy/wrapper,
  TorchScript fidelity, GGUF Q4_0/Q8_0 layout), AUTH-1/AUTH-2/ERR-1 (fail-closed
  bind guard, open `127.`-prefix loopback classification, error-code table),
  PEFT-1..PEFT-3 (LoRA merge/disable and adapter nested state machines),
  CK-MIG-1/CK-RET-1 (legacy migration round-trip, retention set/order),
  TOK-1/TOK-2 (byte-level BPE round-trip, lossy lowercase, save/load).
  Totals: 82 invariants, 61 proved (28 exhaustive/bounded), 10 tested,
  10 fixed, 1 open (DEF-7), 0 unproven; 124 passed + 1 xfailed (125 collected).
- Round 8: DEF-7/AUTH-2 fixed in `src/llm/serving/auth.py` (`is_loopback`
  parses IP literals with `ipaddress`, accepts localhost/bracketed/mapped IPv6,
  and no longer trusts `127.`-prefixed DNS names). Converted the strict-xfail
  pin into a normal regression and strengthened it with the accepted loopback
  literal forms; added the lead's `tests/serving/test_api_key.py` regressions to
  the evidence. Totals: 82 invariants, 61 proved, 10 tested, 11 fixed, 0 open,
  0 unproven; 125 passed.
- Round 9 (task-14): independent recheck of 12 proved invariants under new
  seeds/geometries/alphabet orders (all pass), ADR cross-check against ADR-003,
  004, 005, 006, 009, 011, 014 and 017, and a tested-entry review. Upgraded
  CK-7 to proved (P21); added PAGED-1, IDS-1, EXPORT-REG-1 (proved) and JSON-1
  from ADR contracts. Recorded five new limitations for ADR gaps (LIMIT-ATTN-1,
  LIMIT-QUANT-1, LIMIT-EXP-2, LIMIT-DIST-1, LIMIT-SERV-1). Totals: 86 invariants,
  63 proved, 12 tested, 11 fixed, 0 open, 0 unproven; 141 passed.
- Round 10 (task-16): closed/narrowed all five Round-6 ADR limitations.
  Added ATTN-2 (GQA/mixed/partial block), QUANT-4 (packed AWQ storage vs group
  math), GGUF-1 (writer/reader container + errors) and JSON-2 (grammar prefix /
  done / json.loads agreement). Updated ADR-004/009/011/014/017 with
  verification-boundary sections, fixed ADR-014's stale `reduce_scatter_tensor`
  step text to per-parameter `all_reduce(AVG)`, and kept LIMIT-DIST-1 explicitly
  unproven (multi-process gloo). Totals: 90 invariants, 63 proved, 16 tested,
  11 fixed, 0 open, 0 unproven; 145 passed.
- Round 11 (task-18): reproducibility pass. Ran the whole verification suite in
  three independent processes with `PYTHONHASHSEED=0/1/12345` (148 passed each);
  re-ran five exhaustive checkers with reversed alphabets and the Round-6
  size/seed variants; audited all ADR Verification evidence IDs/files/test names
  (no drift). Added REPRO-1 (fresh-process hash-seed digest) and REPRO-2
  (reversed-alphabet checker verdicts), both tested. Totals: 92 invariants,
  63 proved, 18 tested, 11 fixed, 0 open, 0 unproven; 148 passed.
- Round 12 (task-20): coverage audit across src/llm. Added PP-1/PP-2
  (pipeline layouts/partition), DEDUP-1/2 (dedup scope/skip), MW-1
  (body-size middleware), MET-1 (serving metrics validation), PEFT-4/PEFT-5
  (IA3 nested disable / merge) and TOK-3 (simple character tokenizer).
  PEFT-4/DEF-8 (nested IA3 disable lost the trained scale) was found and
  reported; the lead fixed it in `src/llm/core/ia3.py` with guard 47 and the
  regression suite, so PEFT-4 is now counterexample->fixed. Totals: 101
  invariants, 66 proved (29 exhaustive/bounded), 23 tested, 12 fixed, 0 open,
  0 unproven; 157 passed.
- Round 13 (task-22): coverage audit for three partial domains. Added
  PP-3 (pipeline loss edges), STATE-1/2 (compile/FSDP/PEFT state-dict
  normalization, proved), QUANT-5/6 (zero-group/GPTQ zero-scale edges),
  ONNX-1/2 (context/cache geometry, RoPE export rejection). Found DEF-9: the
  pipeline `lm_shift_loss` returned NaN for all-ignored labels and non-positive
  scale; reported with a guard and fixed by the lead (explicit label/scale
  checks; no `isfinite(loss)` because metadata inference passes NaN logits with
  empty targets). PEFT-/pipeline-limits updated. Totals: 108 invariants, 68
  proved (29 exhaustive/bounded), 27 tested, 13 fixed, 0 open, 0 unproven;
  164 passed.
- Round 14 (task-24): remaining coverage for map-style batching, tokenization
  and state-dict normalization. Added DLOAD-1 (drop_last empty-epoch guard),
  DATA-5 (empty corpus/short sequences), TOK-4 (incremental decoder partial
  characters), TOK-5 (BPE empty/special-only), STATE-4 (compile+PEFT
  composition) and STATE-3/DEF-10 (mixed compiled/uncompiled namespace
  collision silently dropped a key; reported and fixed by the lead with a
  named collision error, guard 49). Totals: 114 invariants, 68 proved
  (29 exhaustive/bounded), 32 tested, 14 fixed, 0 open, 0 unproven;
  170 passed.
- Round 15 (task-25): coverage for compat/evaluation/multimodal. Added
  COMPAT-1/2 (HF mapping injectivity/role split, GGUF unmapped reporting),
  EVAL-1/2 (perplexity empty/all-ignored -> inf; accuracy/F1 empty/misaligned),
  MM-1/2 (patchify tiling/shape validation; contrastive symmetric-CE/shape).
  Empty contrastive batch is recorded as a precondition (LIMIT-MM-1), not a
  supported invariant. Totals: 120 invariants, 68 proved (29 exhaustive/bounded),
  38 tested, 14 fixed, 0 open, 0 unproven; 176 passed.
