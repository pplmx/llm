"""Re-verify that a regression guard still fires when its fix is reverted.

A guard test is only as good as the day it was written. A later refactor can
quietly turn it into a test that passes both with and without the fix — it then
reports safety it does not provide, and nothing notices, because the suite is
green either way.

This script performs that check mechanically: for each entry it reverts one
fix in place, runs the named test file, records whether the test went RED, and
restores the file. A "STILL GREEN" verdict means the guard is dead.

Usage:
    uv run scripts/verify_guards.py
    uv run scripts/verify_guards.py --only alibi fp8

Exit status is 1 when any guard fails to fire, so this can run in CI if a
project wants that (it is a slow check — it runs one test file per entry).

Why the mutations live here rather than in the test suite: a test that reverts
production code would have to write to `src/`, which no test may do. This is a
developer tool, run deliberately.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Guard:
    """One fix, the code that fixes it, and the test that must notice its absence."""

    name: str
    source: str
    fixed: str
    broken: str
    test: str


#: Each entry records a defect fixed in this repository, the one-line change
#: that reintroduces it, and the test file that must go red.
GUARDS: tuple[Guard, ...] = (
    Guard(
        name="alibi-odd-exponents",
        source="src/llm/core/alibi.py",
        fixed="extra_powers = torch.arange(1, 2 * num_remaining, 2)",
        broken="extra_powers = torch.arange(1, num_remaining + 1)",
        test="tests/core/test_alibi.py",
    ),
    Guard(
        name="embedding-scale-flag",
        source="src/llm/compat/weight_mapping.py",
        fixed='"scale_embeddings": hf_config.get("scale_embeddings", False),',
        broken="",
        test="tests/compat/test_hf_loader.py",
    ),
    Guard(
        name="use-alibi-read-back",
        source="src/llm/compat/weight_mapping.py",
        fixed='"use_alibi": hf_config.get("use_alibi", False),',
        broken="",
        test="tests/compat/test_hf_loader.py",
    ),
    Guard(
        name="streaming-tail-kept",
        source="src/llm/data/datasets/streaming.py",
        fixed="                buffer = buffer[self.max_seq_len - self.overlap :]",
        broken="                buffer = buffer[self.max_seq_len - self.overlap :] if self.overlap > 0 else []",
        test="tests/data/test_streaming.py",
    ),
    Guard(
        name="grpo-lower-clip",
        source="src/llm/training/rlhf/grpo.py",
        fixed="torch.min(ratio * adv, clipped * adv).mean()",
        broken="(torch.min(ratio, clipped) * adv).mean()",
        test="tests/training/test_grpo.py",
    ),
    Guard(
        name="qat-with-peft",
        source="src/llm/training/tasks/lm_task.py",
        fixed="            self._apply_qat_if_enabled(model, t_cfg)\n            return model",
        broken="            return model",
        test="tests/training/test_peft_registry_integration.py",
    ),
    Guard(
        name="fp8-clamp",
        source="src/llm/quantization/_fp8_layer.py",
        fixed="return x_scaled.clamp(-fmax, fmax).to(fp8_dtype).to(x.dtype) * scale",
        broken="return x_scaled.to(fp8_dtype).to(x.dtype) * scale",
        test="tests/quantization/test_fp8_quantization.py",
    ),
    Guard(
        name="prune-whole-model",
        source="src/llm/quantization/prune.py",
        fixed=(
            "        elif isinstance(module, nn.Linear):\n"
            "            # An untouched dense layer counts in full and contributes no zeros.\n"
            "            total += module.weight.numel()"
        ),
        broken="",
        test="tests/quantization/test_prune.py",
    ),
    Guard(
        name="seed-one-refused",
        source="src/llm/serving/schemas.py",
        fixed='            "seed": self.seed,\n            "tools": self.tools,',
        broken=(
            '            "seed": self.seed if self.seed is not None and self.seed != 1 else None,\n'
            '            "tools": self.tools,'
        ),
        test="tests/serving/test_schemas.py",
    ),
    Guard(
        name="dotted-stem",
        source="src/llm/checkpoint/format.py",
        fixed=(
            "    stem = p.name\n"
            "    for suffix in (SAFETENSORS_SUFFIX, META_SUFFIX, EXTRA_STATE_SUFFIX, LEGACY_SUFFIX):\n"
            "        if stem.endswith(suffix):\n"
            "            stem = stem[: -len(suffix)]\n"
            "            break"
        ),
        broken="    stem = p.name[: -len(LEGACY_SUFFIX)] if p.suffix == LEGACY_SUFFIX else p.stem",
        test="tests/training/test_migrate_ckpt.py",
    ),
    Guard(
        name="cpu-compile",
        source="src/llm/serving/loader.py",
        fixed="    if not config.compile_model:\n        return model",
        broken='    if not config.compile_model or config.device == "cpu":\n        return model',
        test="tests/serving/test_compile_actually_compiles.py",
    ),
    Guard(
        name="responses-stream-semaphore",
        source="src/llm/serving/routers/responses.py",
        fixed="            async with inference_semaphore or _null_cm():\n                with metrics.track_inflight():\n                    iterator = _sync_stream_generate(",
        broken="            if True:\n                with metrics.track_inflight():\n                    iterator = _sync_stream_generate(",
        test="tests/serving/test_stream_timeout.py",
    ),
    Guard(
        name="batched-logits-processor",
        source="src/llm/generation/backends.py",
        fixed="            # Constrained decoding: the eager backend forwards this and the\n            # batched one did not, so ``response_format`` silently produced\n            # unconstrained text on this backend (the shipped production\n            # config). A request carrying a processor must never be sampled\n            # unmasked.\n            logits_processor=config.logits_processor,\n",
        broken="",
        test="tests/inference/test_batched_backend.py",
    ),
    Guard(
        name="legacy-sidecar-rule",
        source="src/llm/checkpoint/format.py",
        fixed="        actual_value = actual.get(field, _LEGACY_VALUE_FOR_ABSENT_FIELD.get(field, _MISSING))",
        broken="        actual_value = actual.get(field, _MISSING)",
        test="tests/training/test_checkpoint_manager.py",
    ),
    Guard(
        name="attn-sparse-guarded",
        source="src/llm/checkpoint/format.py",
        fixed='    "attn_sparse",\n',
        broken="",
        test="tests/training/test_checkpoint_manager.py",
    ),
    Guard(
        name="glu-refused",
        source="src/llm/utils/common.py",
        fixed='        case "glu":',
        broken='        case "glu":\n            return nn.GLU',
        test="tests/utils/test_common.py",
    ),
    # --- the structured-output series -------------------------------------
    #
    # Every fix below shipped with a test that fails when the fix is reverted,
    # but "it fails today" is exactly the claim that decays: a later refactor can
    # turn the test into one that passes with and without the code, and the
    # suite stays green. Recording the mutation here makes that decay
    # mechanical instead of a matter of review memory.
    Guard(
        name="mask-replays-each-token",
        source="src/llm/serving/json_grammar.py",
        fixed=("    probe = grammar.clone()\n    return probe.feed(text)"),
        broken=(
            "    allowed = grammar.allowed_characters()\n"
            "    return allowed is ANY_CHARACTER or (bool(allowed) and all(c in allowed for c in text))"
        ),
        test="tests/serving/test_structured_output.py",
    ),
    Guard(
        name="clone-copies-every-field",
        source="src/llm/serving/json_grammar.py",
        fixed=(
            "        clone = copy.copy(self)\n"
            "        clone.stack = [copy.copy(frame) for frame in self.stack]\n"
            "        return clone"
        ),
        broken=(
            "        return JSONGrammar(\n"
            "            state=self.state,\n"
            "            stack=[_Frame(f.kind, f.phase, f.count, f.saw_comma) for f in self.stack],\n"
            "            literal_target=self.literal_target,\n"
            "            literal_index=self.literal_index,\n"
            "            unicode_remaining=self.unicode_remaining,\n"
            "            started=self.started,\n"
            "            done=self.done,\n"
            "        )"
        ),
        test="tests/serving/test_structured_output.py",
    ),
    Guard(
        name="chat-checks-its-schema",
        source="src/llm/serving/routers/chat.py",
        fixed="        problems = check_completion_against_schema(completion, _format_schema)",
        broken="        problems = []",
        test="tests/serving/test_structured_output.py",
    ),
    Guard(
        name="schema-boundary-keywords",
        source="src/llm/serving/json_grammar.py",
        fixed="    if isinstance(value, (int, float)) and not isinstance(value, bool):\n        _validate_number(value, schema, path=path, problems=problems)",
        broken="    if False:  # boundaries removed\n        _validate_number(value, schema, path=path, problems=problems)",
        test="tests/serving/test_structured_output.py",
    ),
    Guard(
        name="stream-decodes-whole-characters",
        source="src/llm/generation/eager.py",
        fixed="        text_chunk = incremental.push(token_id)",
        broken="        text_chunk = tokenizer.decode([token_id])",
        test="tests/generation/test_eager.py",
    ),
    Guard(
        name="batch-stop-decodes-whole-characters",
        source="src/llm/generation/eager.py",
        fixed="            decoder = IncrementalDecoder(tokenizer)\n            gen_start = len(encoded_prompts[i])\n            for tid in generated_ids[i][gen_start:]:\n                generated_part += decoder.push(tid)",
        broken="            running = prompt_texts[i]\n            p_len = len(prompt_texts[i])\n            gen_start = len(encoded_prompts[i])\n            for tid in generated_ids[i][gen_start:]:\n                running += tokenizer.decode([tid])\n                generated_part = running[p_len:]",
        test="tests/generation/test_eager.py",
    ),
    Guard(
        name="stream-flushes-the-decoder",
        source="src/llm/generation/eager.py",
        fixed="    tail = incremental.finalize()",
        broken="    tail = ''",
        test="tests/generation/test_eager.py",
    ),
    Guard(
        name="padding-idx-is-recorded",
        source="src/llm/runtime/model_factory.py",
        fixed='        "padding_idx": config.padding_idx,',
        broken="",
        test="tests/training/test_checkpoint_manager.py",
    ),
    Guard(
        name="infinite-memory-keeps-gradient",
        source="src/llm/core/attn/infinite.py",
        fixed="        denom = phi_q @ self.z\n        if denom.item() == 0.0:",
        broken="        denom = float(phi_q @ self.z)\n        if denom == 0.0:",
        test="tests/core/attn/test_infinite.py",
    ),
    # --- the shifted next-token factorization ---------------------------------
    #
    # Four independent copies of the same shift live in the tree (lm_task, GRPO,
    # multimodal, distill), and getting it wrong is invisible in the loss value:
    # an un-shifted pair still produces a finite number, just one that lets the
    # model copy its input instead of predicting the next token. Three of the
    # four had no test until recently, so the mutations are recorded here to keep
    # the new tests honest.
    Guard(
        name="grpo-shifted-log-probs",
        source="src/llm/training/tasks/grpo_task.py",
        fixed="        shift_logits = logits[..., :-1, :].contiguous()\n        shift_ids = ids[..., 1:].contiguous()",
        broken="        shift_logits = logits.contiguous()\n        shift_ids = ids.contiguous()",
        test="tests/training/test_grpo.py",
    ),
    Guard(
        name="multimodal-shifted-loss",
        source="src/llm/multimodal/task.py",
        fixed="        shift_logits = logits[..., :-1, :].contiguous()\n        shift_labels = labels[..., 1:].contiguous()",
        broken="        shift_logits = logits.contiguous()\n        shift_labels = labels.contiguous()",
        test="tests/multimodal/test_task.py",
    ),
    Guard(
        name="distill-shifted-pair",
        source="src/llm/training/tasks/distill_task.py",
        fixed="        shift_logits = logits[..., :-1, :].contiguous()\n        shift_labels = labels[..., 1:].contiguous()",
        broken="        shift_logits = logits.contiguous()\n        shift_labels = labels.contiguous()",
        test="tests/training/test_distill_task.py",
    ),
    # --- the length guards every next-token path shares -----------------------
    Guard(
        name="lm-task-length-guards",
        source="src/llm/training/tasks/lm_task.py",
        fixed='            raise ValueError("sequence length must be > 1 for next-token language modeling")',
        broken="            pass",
        test="tests/training/tasks/test_lm_shift_guards.py",
    ),
    # --- the frozen KL / DPO reference must survive a resume ------------------
    Guard(
        name="dpo-reference-persisted",
        source="src/llm/training/tasks/dpo_task.py",
        fixed="            self.ref_model.load_state_dict(ref_state)",
        broken="            pass",
        test="tests/training/test_dpo_checkpoint_state.py",
    ),
    Guard(
        name="dpo-reference-not-overwritten",
        source="src/llm/training/tasks/dpo_task.py",
        fixed="        if self._ref_from_checkpoint:\n            return",
        broken="        if False:\n            return",
        test="tests/training/test_dpo_checkpoint_state.py",
    ),
    Guard(
        name="grpo-reference-persisted",
        source="src/llm/training/tasks/grpo_task.py",
        fixed="            self._reference.load_state_dict(ref_state)",
        broken="            pass",
        test="tests/training/test_grpo_checkpoint_state.py",
    ),
    # --- the ZeRO subset optimizer must use the parameters it was given -------
    Guard(
        name="zero-subset-optimizer",
        source="src/llm/training/tasks/base_task.py",
        fixed="        return self.build_optimizer(_ParameterCollection(list(params)))",
        broken="        return self.build_optimizer(nn.Linear(8, 8).parameters())",
        test="tests/training/tasks/test_build_optimizer_for.py",
    ),
    # --- a config field that must stay validated ------------------------------
    #
    # Easy for a later refactor to "simplify" back to str; that would silently
    # disable three tests at once (the env round trip, the rejection case and the
    # parametrised forwarding), and the suite would stay green.
    Guard(
        name="compile-mode-validated",
        source="src/llm/serving/config.py",
        fixed='    compile_mode: Literal["default", "lite", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune"] = Field(',
        broken="    compile_mode: str = Field(",
        test="tests/test_serving_env_doc_coverage.py",
    ),
    # --- a YAML null must not silently win without saying so ------------------
    Guard(
        name="yaml-null-shadows-env-warns",
        source="src/llm/serving/config.py",
        fixed=(
            '_SHADOW_SENSITIVE_FIELDS = frozenset({"api_key", "model_path", "peft_adapter_path", "tokenizer_path"})'
        ),
        broken="_SHADOW_SENSITIVE_FIELDS = frozenset()",
        test="tests/serving/test_config_env_shadowing.py",
    ),
    # --- a non-finite sampling temperature must not reach torch.multinomial ---
    Guard(
        name="sampling-temperature-finite",
        source="src/llm/generation/sampling.py",
        fixed="    if not math.isfinite(temperature):",
        broken="    if False:",
        test="tests/inference/test_sampling.py",
    ),
    # --- the fused penalty path is the one decode loops call ------------------
    #
    # Distinct from the standalone helpers above: every decode loop (eager,
    # speculative, continuous batching) goes through `apply_penalties`, so guarding
    # only the helpers left the production path unguarded.
    Guard(
        name="fused-penalties-finite",
        source="src/llm/generation/sampling.py",
        fixed="        if not math.isfinite(value):",
        broken="        if False:",
        test="tests/inference/test_sampling.py",
    ),
    # --- non-finite values in the two training-side numeric guards -----------
    Guard(
        name="distillation-temperature-finite",
        source="src/llm/training/distillation.py",
        fixed="        if not math.isfinite(temperature):",
        broken="        if False:",
        test="tests/training/test_distillation.py",
    ),
    Guard(
        name="clip-max-norm-finite",
        source="src/llm/training/distributed/zero.py",
        fixed="        if not math.isfinite(max_norm):",
        broken="        if False:",
        test="tests/training/distributed/test_zero_optimizer.py",
    ),
    # --- a second disable must not overwrite the saved weights with zeros -----
    Guard(
        name="disable-adapter-idempotent",
        source="src/llm/core/adapter.py",
        fixed='            if not hasattr(module, "_original_up_weight"):',
        broken="            if True:",
        test="tests/core/test_adapter.py",
    ),
    # IA3 had the same nested-disable bug as the adapter path: every call
    # re-snapshotted the active (one) scale, so the next enable restored ones
    # and the trained multiplier was gone.
    Guard(
        name="disable-adalora-idempotent",
        source="src/llm/core/adalora.py",
        fixed=(
            "        if module._merged_scaling is not None:\n"
            "            continue  # merged: the adapter is already inert, keep the snapshot\n"
            '        if getattr(module, "_original_scaling", None) is not None:\n'
            "            continue  # already disabled: keep the first snapshot\n"
            "        module._original_scaling = module.scaling\n"
        ),
        broken="        module._original_scaling = module.scaling\n",
        test="tests/core/test_adalora.py",
    ),
    Guard(
        name="disable-ia3-idempotent",
        source="src/llm/core/ia3.py",
        fixed='            if getattr(module, "_original_ia3_l", None) is None:\n                module._original_ia3_l = module.ia3_l.detach().clone()',
        broken="            if True:\n                module._original_ia3_l = module.ia3_l.detach().clone()",
        test="tests/core/test_ia3_disable_nested.py",
    ),
    # Pipeline LM loss: a fully padded batch (all ignored labels) used to turn
    # CE into 0/0 and feed NaN into the schedule; the serial path already raised.
    Guard(
        name="pipeline-loss-all-ignored",
        source="src/llm/training/distributed/pipeline.py",
        fixed="    if bool((shift_labels == -100).all().item()):",
        broken="    if False:",
        test="tests/training/distributed/test_pipeline_loss_guards.py",
    ),
    # State-dict namespace normalization: a mixed compiled/plain dict used a
    # dict comprehension and silently dropped one value (DEF-10); ambiguous
    # namespaces now fail before a checkpoint load can lose a parameter.
    Guard(
        name="state-dict-mixed-namespace-collision",
        source="src/llm/training/distributed/parallel.py",
        fixed="            if plain in stripped:",
        broken="            if False:",
        test="tests/training/distributed/test_state_dict_namespace.py",
    ),
    # --- MoE routing: shape contract and prefix-cache block lifetime ----------
    #
    # ``view`` requires a contiguous input. The MoE layer sits after a
    # transformer block, where callers can legitimately transpose/slice, so the
    # input contract is shape-based. The property test feeds a strided tensor.
    Guard(
        name="moe-noncontiguous-reshape",
        source="src/llm/core/moe/moe.py",
        fixed="        x = x.reshape(-1, self.hidden_size)  # Flatten to [batch_size * seq_len, hidden_size]",
        broken="        x = x.view(-1, self.hidden_size)  # Flatten to [batch_size * seq_len, hidden_size]",
        test="tests/core/moe/test_moe_routing_properties.py",
    ),
    # --- a cached prefix's blocks must stay allocated ------------------------
    #
    # The cache stores a snapshot of the owner's physical block ids. Without a
    # pin, the owner's COW plus a replayer's free returns those blocks to the
    # pool while the entry still names them; the next replay forks a freed id
    # (ValueError after already forking the earlier blocks) and the engine
    # retries the same poisoned step forever.
    Guard(
        name="prefix-cache-pins-blocks",
        source="src/llm/core/paged_attention/paged_kv_cache.py",
        fixed="        if seq_id in self.block_manager.sequences:\n            self.block_manager.validate_blocks_allocated(block_ids)",
        broken="        if False:\n            self.block_manager.validate_blocks_allocated(block_ids)",
        test="tests/core/test_paged_prefix_pinning.py",
    ),
    # The same replay path must validate every (layer, block) BEFORE forking:
    # a mid-way failure used to leave the already-forked blocks referenced.
    Guard(
        name="stage-prefix-atomic-validation",
        source="src/llm/core/paged_attention/block_manager.py",
        fixed=(
            "        for allocator in self.allocators:\n"
            "            for block_id in prefix_block_ids:\n"
            "                if not allocator.is_allocated(block_id):\n"
            '                    raise ValueError(f"Block {block_id} is not allocated")\n'
            "        for allocator in self.allocators:\n"
            "            for block_id in prefix_block_ids:\n"
            "                allocator.fork(block_id)"
        ),
        broken=(
            "        for allocator in self.allocators:\n"
            "            for block_id in prefix_block_ids:\n"
            "                allocator.fork(block_id)"
        ),
        test="tests/core/test_paged_prefix_pinning.py",
    ),
    # --- cache input guards found by the round-2 invariant sweep -------------
    #
    # A negative start position is not a wrap-around contract: the scalar branch
    # writes at the wrong tail position (or no-ops), and tensor branches can
    # write some rows before raising. The guard must fire before any write.
    Guard(
        name="dense-negative-start-pos",
        source="src/llm/core/kv_cache.py",
        fixed='            if start_pos < 0:\n                raise ValueError(f"start_pos must be >= 0, got {start_pos!r}")',
        broken='            if False:\n                raise ValueError(f"start_pos must be >= 0, got {start_pos!r}")',
        test="tests/core/test_cache_input_guards.py",
    ),
    # The paged cache writes one row per seq_id. A multi-row tensor used to
    # advance the block table/token count and only then fail, leaving state with
    # no matching K/V.
    Guard(
        name="paged-update-single-row",
        source="src/llm/core/paged_attention/paged_kv_cache.py",
        fixed="        if k_new.shape[0] != 1 or v_new.shape[0] != 1:",
        broken="        if False:",
        test="tests/core/test_cache_input_guards.py",
    ),
    # Later layers in one forward step must write the same S as layer 0; a
    # mismatch used to derive the start offset and write at the wrong positions.
    Guard(
        name="paged-layer-step-tokens",
        source="src/llm/core/paged_attention/paged_kv_cache.py",
        fixed="            if expected_tokens is not None and expected_tokens != num_new_tokens:",
        broken="            if False:",
        test="tests/core/test_cache_input_guards.py",
    ),
    # NaN/inf logits used to make greedy argmax emit token 0 with no error and
    # non-greedy sampling fail later inside torch.multinomial.
    Guard(
        name="sampling-finite-logits",
        source="src/llm/generation/sampling.py",
        fixed="    if has_invalid:",
        broken="    if False:",
        test="tests/inference/test_sampling_nonfinite_logits.py",
    ),
)


def _run_guard(guard: Guard) -> str:
    """Revert one fix, run its test file, restore. Returns a verdict string."""
    path = REPO_ROOT / guard.source
    original = path.read_text(encoding="utf-8")
    if guard.fixed not in original:
        return "STALE (pattern no longer in the source)"
    if guard.fixed == guard.broken:
        return "INVALID (fixed and broken text are identical)"

    mutated = original.replace(guard.fixed, guard.broken, 1)
    try:
        path.write_text(mutated, encoding="utf-8")
        completed = subprocess.run(  # noqa: S603 - fixed argv, repo-relative paths
            [sys.executable, "-m", "pytest", guard.test, "-q", "--tb=no", "-p", "no:cacheprovider"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=900,
        )
    finally:
        path.write_text(original, encoding="utf-8")

    return "RED (guard fires)" if completed.returncode != 0 else "GREEN (guard is dead)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="Run only these guards (substring match on the name).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the registered guards and exit.",
    )
    args = parser.parse_args()

    if args.list:
        for guard in GUARDS:
            print(f"{guard.name:24} {guard.source}  ->  {guard.test}")
        return 0

    selected = [g for g in GUARDS if not args.only or any(token in g.name for token in args.only)]
    if not selected:
        print(f"no guard matched {args.only!r}", file=sys.stderr)
        return 2

    # Refuse to run on a dirty tree: the script rewrites source files in place,
    # and a dirty file would make "restore" write back the wrong content.
    status = subprocess.run(  # noqa: S603
        [shutil.which("git") or "git", "status", "--porcelain", "--", "src/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if status.stdout.strip():
        print(
            "refusing to run: src/ has uncommitted changes, so restoring a mutated "
            "file could discard them:\n" + status.stdout,
            file=sys.stderr,
        )
        return 2

    width = max(len(g.name) for g in selected)
    print(f"{'guard':{width}}  verdict")
    print("-" * (width + 40))
    dead: list[str] = []
    for guard in selected:
        verdict = _run_guard(guard)
        print(f"{guard.name:{width}}  {verdict}")
        if not verdict.startswith("RED"):
            dead.append(guard.name)

    print()
    if dead:
        print(f"{len(dead)} guard(s) do not fire when their fix is reverted: {dead}", file=sys.stderr)
        return 1
    print(f"all {len(selected)} guards fire when their fix is reverted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
