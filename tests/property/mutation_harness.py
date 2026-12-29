"""Mutation harness: prove the property tests notice the original defects.

Each entry in ``scripts/verify_guards.py`` pairs a fixed defect with the one-line
change that reintroduces it. That file runs the *guard* tests; this harness runs
the **property tests** in this directory against the same mutations, so a
property test can only be called discriminative if it actually goes RED.

This is a developer tool, deliberately not a test: a test that rewrites ``src/``
would break isolation and drag a multi-second mutation run into every suite.

Usage::

    uv run python tests/property/mutation_harness.py            # every mapping
    uv run python tests/property/mutation_harness.py --list
    uv run python tests/property/mutation_harness.py --only alibi fp8

Exit status: 0 when every mapped guard fires, 1 when one stays green, 2 when the
run could not be performed safely (dirty ``src/``, stale mutation anchor, or a
restore that did not reproduce the original bytes).
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROPERTY_TESTS = "tests/property"

#: guard name -> pytest node ids in this directory that must go red.
MAPPING: dict[str, tuple[str, ...]] = {
    "embedding-scale-flag": (f"{PROPERTY_TESTS}/test_compat_mapping.py::test_embedding_scale_flag_is_honoured",),
    "use-alibi-read-back": (f"{PROPERTY_TESTS}/test_compat_mapping.py::test_alibi_flag_is_honoured",),
    "alibi-odd-exponents": (
        f"{PROPERTY_TESTS}/test_alibi_slopes.py::test_alibi_slopes_follow_the_paper_sequence",
        f"{PROPERTY_TESTS}/test_alibi_slopes.py::test_every_head_gets_its_own_usable_slope",
    ),
    "streaming-tail-kept": (
        f"{PROPERTY_TESTS}/test_streaming_windows.py::test_streaming_windows_deliver_every_token_exactly_once",
    ),
    "grpo-lower-clip": (
        f"{PROPERTY_TESTS}/test_grpo_clip_objective.py::test_a_negative_advantage_is_not_capped_above_the_upper_clip",
        f"{PROPERTY_TESTS}/test_grpo_clip_objective.py::test_a_negative_advantage_is_flat_below_the_lower_clip",
    ),
    "fp8-clamp": (
        f"{PROPERTY_TESTS}/test_fp8_activation_range.py::test_static_activation_scale_never_overflows_the_format",
        f"{PROPERTY_TESTS}/test_fp8_activation_range.py::test_a_calibrated_e5m2_scale_does_not_destroy_a_larger_input",
    ),
    "prune-whole-model": (f"{PROPERTY_TESTS}/test_prune_sparsity.py::test_sparsity_counts_every_linear_in_the_model",),
    "seed-one-refused": (f"{PROPERTY_TESTS}/test_serving_schemas.py::test_every_integer_seed_is_refused",),
    "dotted-stem": (f"{PROPERTY_TESTS}/test_checkpoint_compat.py::test_dotted_checkpoint_stems_are_never_truncated",),
    "legacy-sidecar-rule": (
        f"{PROPERTY_TESTS}/test_checkpoint_compat.py::test_a_sidecar_without_an_optional_field_still_compares_it",
    ),
    "attn-sparse-guarded": (
        f"{PROPERTY_TESTS}/test_checkpoint_compat.py::test_every_compared_field_has_a_legacy_rule",
    ),
    "glu-refused": (f"{PROPERTY_TESTS}/test_activation_factory.py::test_glu_is_refused_with_an_actionable_message",),
    "mask-replays-each-token": (
        f"{PROPERTY_TESTS}/test_json_grammar_properties.py::test_the_mask_admits_exactly_the_tokens_the_grammar_accepts",
    ),
    "clone-copies-every-field": (
        f"{PROPERTY_TESTS}/test_json_grammar_properties.py::test_a_clone_is_an_independent_complete_copy",
        f"{PROPERTY_TESTS}/test_json_grammar_properties.py::test_clone_preserves_non_default_leading_whitespace",
        f"{PROPERTY_TESTS}/test_json_grammar_properties.py::test_clone_keeps_the_string_key_flag",
    ),
    "schema-boundary-keywords": (
        f"{PROPERTY_TESTS}/test_schema_validation.py::test_boundary_keywords_accept_exactly_the_values_the_schema_allows",
    ),
    "stream-decodes-whole-characters": (
        f"{PROPERTY_TESTS}/test_streaming_decoder.py::test_streamed_text_equals_the_non_streamed_decode",
    ),
    "stream-flushes-the-decoder": (
        f"{PROPERTY_TESTS}/test_streaming_decoder.py::test_a_stream_cut_mid_character_reports_its_held_tail",
    ),
    "padding-idx-is-recorded": (
        f"{PROPERTY_TESTS}/test_checkpoint_compat.py::test_padding_idx_reaches_the_decoder_constructor",
    ),
    "infinite-memory-keeps-gradient": (
        f"{PROPERTY_TESTS}/test_infinite_attention_gradient.py::test_retrieval_gradient_matches_a_finite_difference",
    ),
    "grpo-shifted-log-probs": (
        f"{PROPERTY_TESTS}/test_training_numeric_guards.py::test_grpo_per_token_log_probs_read_the_next_id",
    ),
    "distill-shifted-pair": (
        f"{PROPERTY_TESTS}/test_training_numeric_guards.py::test_distillation_shift_aligns_logits_with_the_next_label",
    ),
    "lm-task-length-guards": (
        f"{PROPERTY_TESTS}/test_training_numeric_guards.py::test_lm_log_probs_refuse_a_single_token_sequence",
    ),
    "zero-subset-optimizer": (
        f"{PROPERTY_TESTS}/test_optimizer_subset.py::test_the_subset_optimizer_covers_exactly_the_given_parameters",
    ),
    "compile-mode-validated": (
        f"{PROPERTY_TESTS}/test_serving_config_properties.py::test_compile_mode_accepts_exactly_torchs_modes",
    ),
    "yaml-null-shadows-env-warns": (
        f"{PROPERTY_TESTS}/test_serving_config_properties.py::test_a_null_yaml_value_warns_for_every_sensitive_field",
    ),
    "sampling-temperature-finite": (
        f"{PROPERTY_TESTS}/test_sampling_guards.py::test_every_sampling_entry_point_refuses_a_non_finite_temperature",
    ),
    "fused-penalties-finite": (
        f"{PROPERTY_TESTS}/test_sampling_guards.py::test_every_penalty_entry_point_refuses_a_non_finite_value",
    ),
    "distillation-temperature-finite": (
        f"{PROPERTY_TESTS}/test_training_numeric_guards.py::test_distillation_temperature_must_be_finite",
    ),
    "clip-max-norm-finite": (
        f"{PROPERTY_TESTS}/test_training_numeric_guards.py::test_zero_clipping_refuses_a_non_finite_max_norm",
    ),
    "batch-stop-decodes-whole-characters": (
        f"{PROPERTY_TESTS}/test_streaming_decoder.py::test_batch_generate_with_a_stop_decodes_whole_characters",
    ),
    "disable-adapter-idempotent": (
        f"{PROPERTY_TESTS}/test_adapter_idempotence.py::test_balanced_disable_enable_restores_the_trained_adapter",
    ),
    # --- round 10: the remaining guard-table entries ---------------------
    # Six guards already had regression tests outside tests/property.
    "moe-noncontiguous-reshape": (
        "tests/core/moe/test_moe_routing_properties.py::test_non_contiguous_input_is_accepted",
    ),
    "prefix-cache-pins-blocks": (
        "tests/core/test_paged_prefix_pinning.py::test_prefix_blocks_survive_owner_cow_and_replayer_free",
    ),
    "stage-prefix-atomic-validation": (
        "tests/core/test_paged_prefix_pinning.py::test_stage_prefix_with_dangling_block_is_atomic",
    ),
    "paged-update-single-row": (
        "tests/core/test_cache_input_guards.py::test_paged_multi_row_update_is_rejected_before_any_state_change",
    ),
    "paged-layer-step-tokens": (
        "tests/core/test_cache_input_guards.py::test_paged_later_layer_with_a_different_token_count_is_rejected",
    ),
    "sampling-finite-logits": (
        "tests/inference/test_sampling_nonfinite_logits.py::test_greedy_sampling_refuses_non_finite_logits",
        "tests/inference/test_sampling_nonfinite_logits.py::test_sampling_probs_refuses_non_finite_logits",
    ),
    # Ten guards gained a property test in tests/property/test_guards_round10.py.
    "batched-logits-processor": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_the_batched_backend_forwards_the_logits_processor",
    ),
    "chat-checks-its-schema": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_the_chat_route_warns_when_a_reply_violates_its_schema",
    ),
    "cpu-compile": (f"{PROPERTY_TESTS}/test_guards_round10.py::test_a_cpu_model_is_compiled_when_requested",),
    "dense-negative-start-pos": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_a_negative_scalar_start_pos_is_rejected_before_any_write",
    ),
    "dpo-reference-not-overwritten": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_a_restored_dpo_reference_is_not_overwritten_by_the_policy",
    ),
    "dpo-reference-persisted": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_the_dpo_reference_is_restored_from_checkpoint_state",
    ),
    "grpo-reference-persisted": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_the_grpo_reference_is_restored_from_checkpoint_state",
    ),
    "multimodal-shifted-loss": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_the_multimodal_loss_compares_each_state_with_the_next_label",
    ),
    "qat-with-peft": (f"{PROPERTY_TESTS}/test_guards_round10.py::test_qat_is_applied_after_a_peft_method",),
    "responses-stream-semaphore": (
        f"{PROPERTY_TESTS}/test_guards_round10.py::test_the_responses_stream_holds_the_inference_semaphore",
    ),
    # Lead added this guard with its regression test in round 10.
    "disable-adalora-idempotent": (
        f"{PROPERTY_TESTS}/test_adapter_idempotence.py::test_adalora_balanced_disable_enable_restores_the_adapter",
    ),
    "disable-ia3-idempotent": (
        "tests/core/test_ia3_disable_nested.py::test_nested_disable_restores_the_trained_scale",
        "tests/core/test_ia3_disable_nested.py::test_disable_then_enable_then_disable_again_still_snapshots",
    ),
    "pipeline-loss-all-ignored": (
        "tests/training/distributed/test_pipeline_loss_guards.py::test_all_ignored_labels_raise_before_cross_entropy",
    ),
    "state-dict-mixed-namespace-collision": (
        "tests/training/distributed/test_state_dict_namespace.py::test_strip_rejects_duplicate_compiled_and_plain_keys",
        "tests/training/distributed/test_state_dict_namespace.py::test_align_rejects_duplicate_compiled_and_plain_keys",
    ),
}


@dataclass(frozen=True)
class Mutation:
    """A round-2 defect without a ``verify_guards.py`` entry.

    Fields mirror :class:`Guard`; the original broken behaviour is reconstructed
    from the fix commit's diff (recorded in the docstring of the property test).
    """

    name: str
    source: str
    fixed: str
    broken: str
    tests: tuple[str, ...]


#: Property-testable defects converted from example-guard/unclassified records.
#: Each ``fixed`` string is the code the fix introduced; ``broken`` reintroduces
#: the defect exactly as the fix commit shows it.
CUSTOM_MUTATIONS: tuple[Mutation, ...] = (
    Mutation(
        "compat-norm-impl-inference",
        "src/llm/compat/weight_mapping.py",
        '"norm_impl": hf_config.get("norm_impl", "rms_norm" if "rms_norm_eps" in hf_config else "layer_norm"),',
        '"norm_impl": hf_config.get("norm_impl", "layer_norm"),',
        (f"{PROPERTY_TESTS}/test_compat_mapping.py::test_norm_impl_is_inferred_from_the_rms_marker",),
    ),
    Mutation(
        "eager-pad-eos-skip",
        "src/llm/generation/eager.py",
        "    eos_ids = normalize_eos_ids(eos_token_id)\n    if eos_ids and pad_token_id in eos_ids:\n        return",
        "    eos_ids = normalize_eos_ids(eos_token_id)\n    if False:\n        return",
        (f"{PROPERTY_TESTS}/test_eos_and_stop_sequences.py::test_pad_and_eos_sharing_an_id_keeps_eos_emittable",),
    ),
    Mutation(
        "accuracy-tensor-guard",
        "src/llm/evaluation/metrics/accuracy.py",
        '        for label, value in (("predictions", predictions), ("references", references)):\n            if isinstance(value, Tensor):',
        '        for label, value in (("predictions", predictions), ("references", references)):\n            if False:',
        (f"{PROPERTY_TESTS}/test_evaluation_properties.py::test_accuracy_is_the_fraction_of_exact_matches",),
    ),
    Mutation(
        "preset-dedup-source",
        "src/llm/data/presets.py",
        '    if not config.data_source.startswith("dedup_"):\n        config.data_source = "hf"',
        '    config.data_source = "hf"',
        (f"{PROPERTY_TESTS}/test_data_presets.py::test_preset_keeps_the_callers_source_flavour",),
    ),
    Mutation(
        "gpus-per-node-worker-count",
        "src/llm/training/core/config.py",
        "        if requested > 1 and requested > available:",
        "        if requested > available:",
        (f"{PROPERTY_TESTS}/test_distributed_config.py::test_gpus_per_node_is_a_worker_count_not_a_hardware_demand",),
    ),
    Mutation(
        "unused-parallel-sizes-dp",
        "src/llm/training/core/config.py",
        '            "dp_size": {"3d"},',
        "",
        (
            f"{PROPERTY_TESTS}/test_distributed_config.py::test_a_size_knob_warns_exactly_under_the_strategies_that_ignore_it",
        ),
    ),
    Mutation(
        "rouge-empty-keys",
        "src/llm/evaluation/metrics/generation.py",
        '            return {t.replace("rouge", "rouge-").lower(): 0.0 for t in self.rouge_types}',
        "            return {}",
        (
            f"{PROPERTY_TESTS}/test_evaluation_properties.py::test_rouge_reports_zero_for_every_requested_dimension_on_empty_input",
        ),
    ),
    Mutation(
        "norm-registry-warmup",
        "src/llm/core/registry.py",
        "NORM_REGISTRY.set_warmup(ensure_norms_registered)",
        "pass",
        (f"{PROPERTY_TESTS}/test_runtime_registry.py::test_public_reads_see_the_builtins_from_a_cold_registry",),
    ),
    Mutation(
        "model-size-quantized-branch",
        "src/llm/quantization/ptq.py",
        "        if isinstance(module, (GPTQQuantizedLinear, AWQQuantizedLinear)):",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_quantized_model_size.py::test_every_quantized_layer_flavour_is_counted",),
    ),
    Mutation(
        "model-size-4bit-weights",
        "src/llm/quantization/ptq.py",
        '            weights_per_byte = 2 if getattr(module, "bits", 4) == 4 else 1',
        "            weights_per_byte = 1",
        (f"{PROPERTY_TESTS}/test_quantized_model_size.py::test_four_bit_layers_report_true_weights_not_packed_bytes",),
    ),
    Mutation(
        "normalize-stop-empty",
        "src/llm/generation/eager.py",
        "    filtered = [s for s in stop if s]",
        "    filtered = list(stop)",
        (f"{PROPERTY_TESTS}/test_eos_and_stop_sequences.py::test_stop_sequences_never_keep_an_empty_string",),
    ),
    Mutation(
        "serializable-multi-element",
        "src/llm/evaluation/runner.py",
        "        if obj.numel() == 1:\n            return _to_serializable(obj.item())\n        return _to_serializable(obj.tolist())",
        "        return _to_serializable(obj.item())",
        (f"{PROPERTY_TESTS}/test_evaluation_properties.py::test_every_tensor_becomes_json_safe_whatever_its_shape",),
    ),
    Mutation(
        "prefix-hash-int-ids",
        "src/llm/serving/batch_engine.py",
        '        return hashlib.sha256(array.array("i", tokens).tobytes()).hexdigest()',
        "        return hashlib.sha256(bytes(tokens)).hexdigest()",
        (f"{PROPERTY_TESTS}/test_prefix_token_hash.py::test_ids_past_the_byte_range_hash_without_crashing",),
    ),
    # --- round 3 ---------------------------------------------------------
    Mutation(
        "compat-hidden-act",
        "src/llm/compat/weight_mapping.py",
        '"mlp_activation": hf_config.get("hidden_act", "silu"),',
        '"mlp_activation": "gelu",',
        (f"{PROPERTY_TESTS}/test_compat_architecture.py::test_hidden_act_is_mapped_to_the_mlp_activation",),
    ),
    Mutation(
        "compat-qwen-moe-unknown",
        "src/llm/compat/weight_mapping.py",
        'elif model_type in {"qwen2_moe", "qwen2moe", "qwen3", "qwen3_moe", "qwen3moe"}:',
        "elif False:",
        (f"{PROPERTY_TESTS}/test_compat_architecture.py::test_unsupported_qwen_variants_are_not_silently_mapped",),
    ),
    Mutation(
        "compat-unsupported-sentinel",
        "src/llm/compat/weight_mapping.py",
        "    if architecture in _KNOWN_UNSUPPORTED:",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_compat_architecture.py::test_unsupported_sentinels_refuse_a_weight_mapping",),
    ),
    Mutation(
        "config-lr-alias",
        "src/llm/training/core/config.py",
        '        validation_alias=AliasChoices("lr", "learning_rate"),',
        "",
        (f"{PROPERTY_TESTS}/test_config_validation_round3.py::test_lr_accepts_both_spellings",),
    ),
    Mutation(
        "config-data-max-seq-len",
        "src/llm/training/core/config.py",
        "    max_seq_len: int = Field(\n        512,\n        gt=0,",
        "    max_seq_len: int = Field(\n        512,",
        (f"{PROPERTY_TESTS}/test_config_validation_round3.py::test_data_max_seq_len_must_be_positive",),
    ),
    Mutation(
        "config-rope-theta-finite",
        "src/llm/models/config.py",
        '        if not math.isfinite(value) or value <= 0.0:\n            raise ValueError(f"rope_theta must be a finite value > 0, got {value!r}")',
        "        return value",
        (
            f"{PROPERTY_TESTS}/test_config_validation_round3.py::test_a_non_finite_or_non_positive_rope_theta_is_refused",
        ),
    ),
    Mutation(
        "config-num-kv-heads",
        "src/llm/models/config.py",
        "        if self.num_kv_heads is not None:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_validation_round3.py::test_num_kv_heads_is_validated_once_for_every_backend",),
    ),
    Mutation(
        "scheduler-snapshot",
        "src/llm/serving/scheduler.py",
        "            return list(self.running)",
        "            return self.running",
        (f"{PROPERTY_TESTS}/test_serving_scheduler_round3.py::test_schedule_returns_a_snapshot_not_the_internal_list",),
    ),
    Mutation(
        "tokenizer-empty-corpus",
        "src/llm/runtime/tokenizer_factory.py",
        "        if default_corpus is None:",
        "        if not default_corpus:",
        (f"{PROPERTY_TESTS}/test_tokenizer_and_gguf_round3.py::test_an_empty_explicit_corpus_stays_empty",),
    ),
    Mutation(
        "gguf-alignment-spec",
        "src/llm/export/gguf/writer.py",
        "        if alignment < GGUF_DEFAULT_ALIGNMENT:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_tokenizer_and_gguf_round3.py::test_writer_alignment_must_match_the_spec",),
    ),
    Mutation(
        "schemas-presence-penalty",
        "src/llm/serving/schemas.py",
        '    presence_penalty: float = Field(\n        0.0,\n        ge=-2.0,\n        le=2.0,\n        description="OpenAI-compatible per-presence penalty.",\n    )',
        "",
        (
            f"{PROPERTY_TESTS}/test_export_and_serving_schemas_round3.py::test_every_generation_endpoint_accepts_presence_penalty",
        ),
    ),
    Mutation(
        "export-wrapper-use-cache",
        "src/llm/export/_wrapper.py",
        "        output = self.model(input_ids, use_cache=False)",
        "        output = self.model(input_ids, use_cache=True)",
        (
            f"{PROPERTY_TESTS}/test_export_and_serving_schemas_round3.py::test_the_export_wrapper_forces_use_cache_false_and_unwraps",
        ),
    ),
    Mutation(
        "cli-migrate-ckpt-registration",
        "src/llm/cli/main.py",
        '@app.command("migrate-ckpt", help="Convert legacy v0.0.5 checkpoints to the v2 layout.")',
        '@app.command("migrate-ckpt-legacy", help="Convert legacy v0.0.5 checkpoints to the v2 layout.")',
        (f"{PROPERTY_TESTS}/test_cli_registration_round3.py::test_every_documented_root_command_answers_help",),
    ),
    # --- round 4 ---------------------------------------------------------
    Mutation(
        "config-log-interval",
        "src/llm/training/core/config.py",
        "    log_interval: int = Field(10, gt=0)",
        "    log_interval: int = 10",
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_log_interval_and_prefetch_factor_must_be_positive",),
    ),
    Mutation(
        "ppo-response-budget",
        "src/llm/training/core/config.py",
        "        if self.response_max_len <= 0:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_ppo_response_budget_must_be_positive",),
    ),
    Mutation(
        "ppo-kl-coef-warning",
        "src/llm/training/core/config.py",
        '        if not self.use_ref_model and "kl_coef" in self.model_fields_set:',
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_kl_coef_warns_only_without_a_reference_model",),
    ),
    Mutation(
        "data-hf-knobs-warning",
        "src/llm/training/core/config.py",
        '        if self.data_source in ("hf", "dedup_hf"):',
        "        if True:",
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_hf_only_knobs_warn_on_a_non_hf_source",),
    ),
    Mutation(
        "data-hash-algo-pattern",
        "src/llm/training/core/config.py",
        'pattern=r"^[a-z0-9]+([_-][a-z0-9]+)*$",',
        'pattern="^[a-z0-9_]+$",',
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_every_hashlib_algorithm_name_is_accepted",),
    ),
    Mutation(
        "optimization-inert-groups",
        "src/llm/training/core/config.py",
        '            "use_compile": ("compile_mode", "compile_dynamic"),',
        '            # "use_compile": ("compile_mode", "compile_dynamic"),',
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_optimization_suboptions_warn_when_their_switch_is_off",),
    ),
    Mutation(
        "peft-bitfit-inert-group",
        "src/llm/training/core/config.py",
        '            "use_bitfit": ("bitfit_target_modules",),',
        "",
        (f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_peft_suboptions_warn_when_their_switch_is_off",),
    ),
    Mutation(
        "config-legacy-alias-choices",
        "src/llm/training/core/config.py",
        'AliasChoices("lr", "learning_rate")',
        'AliasChoices("lr")',
        (
            f"{PROPERTY_TESTS}/test_core_and_alias_round4.py::test_the_legacy_learning_rate_spelling_survives_config_validation",
        ),
    ),
    Mutation(
        "data-window-vs-model-context",
        "src/llm/training/train.py",
        "    if config.data.max_seq_len > config.model.max_seq_len:",
        "    if False:",
        (
            f"{PROPERTY_TESTS}/test_config_guards_round4.py::test_a_data_window_longer_than_the_model_context_is_refused",
        ),
    ),
    Mutation(
        "schemas-max-completion-fold",
        "src/llm/serving/schemas.py",
        "        if self.max_completion_tokens is not None:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_schemas_and_fingerprint_round4.py::test_the_new_spelling_wins_and_is_never_dropped",),
    ),
    Mutation(
        "fingerprint-partial-descriptor",
        "src/llm/data/sources.py",
        "    if isinstance(func, functools.partial):",
        "    if False:",
        (
            f"{PROPERTY_TESTS}/test_schemas_and_fingerprint_round4.py::test_the_descriptor_is_stable_and_address_free",
            f"{PROPERTY_TESTS}/test_schemas_and_fingerprint_round4.py::test_partials_with_different_arguments_have_different_descriptors",
        ),
    ),
    Mutation(
        "mlp-norm-dtype-move",
        "src/llm/core/mlp.py",
        "                        moved_norm = self.norm.to(device=device, dtype=dtype)",
        "                        moved_norm = self.norm",
        (f"{PROPERTY_TESTS}/test_core_and_alias_round4.py::test_a_provided_norm_instance_is_moved_to_the_model_dtype",),
    ),
    Mutation(
        "block-none-kv-guard",
        "src/llm/core/transformer_block.py",
        "            return output, current_kv",
        '            if current_kv is None:\n                raise RuntimeError("use_cache=True requires the attention KV tuple")\n            return output, current_kv',
        (f"{PROPERTY_TESTS}/test_core_and_alias_round4.py::test_a_backend_that_manages_its_own_cache_may_return_none",),
    ),
    # --- round 5 ---------------------------------------------------------
    Mutation(
        "sparse-config-validation",
        "src/llm/models/config.py",
        "            builder = _SPARSE_BUILDERS.get(kind)",
        "            builder = None",
        (
            f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_sparse_attention_parameters_are_validated_at_config_time",
        ),
    ),
    Mutation(
        "rope-odd-head-dim",
        "src/llm/core/rope.py",
        "        if dim % 2 != 0:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_rope_rejects_odd_head_dimensions",),
    ),
    Mutation(
        "sequence-penalty-fields",
        "src/llm/serving/schemas.py",
        "    presence_penalty: float = 0.0",
        "",
        (f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_sequence_carries_the_penalty_and_stop_fields",),
    ),
    Mutation(
        "sampler-empty-guard",
        "src/llm/data/modules/map_base.py",
        "        if len(train_sampler) == 0:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_an_empty_train_sampler_fails_loudly",),
    ),
    Mutation(
        "ddp-cpu-warning",
        "src/llm/training/distributed/parallel.py",
        '        if parallel_strategy in ("ddp", "fsdp") and world_size > 1:',
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_ddp_fsdp_on_cpu_warns_when_ranks_are_lost",),
    ),
    Mutation(
        "eval-interval-boundary",
        "src/llm/training/core/callbacks.py",
        "        if eval_interval < 1:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_evaluation_callback_refuses_a_zero_interval",),
    ),
    Mutation(
        "export-input-shape-clamp",
        "src/llm/export/_wrapper.py",
        "    return batch_size, min(seq_len, capacity)",
        "    return shape",
        (
            f"{PROPERTY_TESTS}/test_config_and_core_guards_round5.py::test_export_input_shape_is_clamped_to_the_model_context",
        ),
    ),
    Mutation(
        "chat-empty-generation-prefix",
        "src/llm/serving/chat_template.py",
        "    gp = DEFAULT_CHAT_GENERATION_PREFIX if generation_prefix is None else generation_prefix",
        "    gp = generation_prefix or DEFAULT_CHAT_GENERATION_PREFIX",
        (
            f"{PROPERTY_TESTS}/test_serving_chat_and_tokenizer_round5.py::test_an_explicit_empty_chat_prefix_is_honoured",
        ),
    ),
    Mutation(
        "printable-corpus-specials",
        "src/llm/runtime/tokenizer_factory.py",
        "        return SimpleCharacterTokenizer(DEFAULT_SIMPLE_CORPUS)",
        "        import string\n\n        return SimpleCharacterTokenizer([string.printable])",
        (
            f"{PROPERTY_TESTS}/test_serving_chat_and_tokenizer_round5.py::test_the_printable_corpus_tokenizer_can_stop_generation",
        ),
    ),
    Mutation(
        "decoder-kwargs-norm-first",
        "src/llm/runtime/model_factory.py",
        '        "norm_first": config.norm_first,',
        '        "norm_first": True,',
        (
            f"{PROPERTY_TESTS}/test_flags_mla_import_round5.py::test_every_model_defining_flag_reaches_the_decoder_kwargs",
        ),
    ),
    Mutation(
        "mla-latent-projection-dims",
        "src/llm/core/attn/mla.py",
        "        self.latent_v_proj = nn.Linear(hidden_size, self.latent_dim, bias=bias, **factory_kwargs)",
        "        self.latent_v_proj = nn.Linear(self.latent_dim, hidden_size, bias=bias, **factory_kwargs)",
        (
            f"{PROPERTY_TESTS}/test_flags_mla_import_round5.py::test_mla_latent_projections_compress_and_restore_the_hidden_size",
        ),
    ),
    Mutation(
        "decoder-kv-cache-import",
        "src/llm/models/decoder.py",
        "from llm.core.kv_cache import KVCache",
        "KVCache = None  # type: ignore[assignment]",
        (
            f"{PROPERTY_TESTS}/test_flags_mla_import_round5.py::test_kv_cache_is_importable_at_runtime_from_the_decoder_module",
        ),
    ),
    # --- round 6 ---------------------------------------------------------
    Mutation(
        "sparse-with-flash-attn",
        "src/llm/models/decoder.py",
        '        if attn_sparse is not None and attn_impl == "flash_attn":',
        "        if False:",
        (
            f"{PROPERTY_TESTS}/test_config_and_peft_round6.py::test_a_sparse_scheme_requires_a_backend_that_honours_the_mask",
        ),
    ),
    Mutation(
        "tokenizer-vocab-overrun",
        "src/llm/training/train.py",
        "    if actual > config.model.vocab_size:",
        "    if False:",
        (
            f"{PROPERTY_TESTS}/test_config_and_peft_round6.py::test_a_tokenizer_larger_than_the_model_vocabulary_is_refused",
        ),
    ),
    Mutation(
        "peft-zero-adapter-refusal",
        "src/llm/core/peft/registry.py",
        "    if not has_adaptable_layer:",
        "    if False:",
        (
            f"{PROPERTY_TESTS}/test_config_and_peft_round6.py::test_apply_peft_refuses_a_model_where_the_method_adapts_nothing",
        ),
    ),
    Mutation(
        "rope-scalar-start-pos",
        "src/llm/core/attn/mha.py",
        "            if start_pos.ndim == 0:",
        "            if False:",
        (f"{PROPERTY_TESTS}/test_config_and_peft_round6.py::test_rope_positions_handle_an_int_or_scalar_tensor_start",),
    ),
    Mutation(
        "adalora-qr-low-precision",
        "src/llm/core/adalora.py",
        "    if matrix.dtype in (torch.float16, torch.bfloat16):",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_config_and_peft_round6.py::test_orthonormalization_works_in_low_precision",),
    ),
    Mutation(
        "adalora-orth-reg-raw-params",
        "src/llm/core/adalora.py",
        "        P = self.lora_P  # noqa: N806\n        Q = self.lora_Q  # noqa: N806",
        "        P = self._orthonormalized_P()  # noqa: N806\n        Q = self._orthonormalized_Q()  # noqa: N806",
        (f"{PROPERTY_TESTS}/test_config_and_peft_round6.py::test_orth_reg_loss_penalises_the_raw_parameters",),
    ),
    Mutation(
        "eager-eos-halt",
        "src/llm/generation/eager.py",
        "        if eos_ids and token_id in eos_ids:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_generation_round6.py::test_eager_stream_halts_on_eos_and_excludes_the_junk_after_it",),
    ),
    Mutation(
        "batch-zero-budget-stop",
        "src/llm/generation/eager.py",
        '            generated_part = ""',
        "",
        (
            f"{PROPERTY_TESTS}/test_generation_round6.py::test_a_zero_token_budget_with_a_stop_sequence_returns_the_prompt",
        ),
    ),
    Mutation(
        "generation-engine-window",
        "src/llm/serving/routers/generate.py",
        "    if prompt_len + max_new_tokens > budget:",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_generation_round6.py::test_generation_bounds_cover_the_engine_window",),
    ),
    Mutation(
        "factory-builder-signature",
        "src/llm/runtime/model_factory.py",
        "            if all(arg in params for arg in ModelFactory._DECODER_SHAPE_ARGS):",
        "            if False:",
        (f"{PROPERTY_TESTS}/test_factory_and_import_round6.py::test_factory_shapes_kwargs_to_the_registered_builder",),
    ),
    Mutation(
        "engine-tensorboard-import",
        "src/llm/training/core/engine.py",
        "from llm.data.base import BaseDataModule",
        "import tensorboard\n\nfrom llm.data.base import BaseDataModule",
        (
            f"{PROPERTY_TESTS}/test_factory_and_import_round6.py::test_the_training_engine_imports_without_tensorboard_installed",
        ),
    ),
    # --- round 7 ---------------------------------------------------------
    Mutation(
        "advantages-population-std",
        "src/llm/training/rlhf/rollout_buffer.py",
        "            std = all_advantages.std(unbiased=False) + 1e-8",
        "            std = all_advantages.std() + 1e-8",
        (
            f"{PROPERTY_TESTS}/test_rlhf_config_round7.py::test_advantage_normalization_stays_finite_for_a_single_element",
        ),
    ),
    Mutation(
        "plateau-needs-validation-warning",
        "src/llm/training/core/config.py",
        '        if self.scheduler_type == "plateau" and not self.run_validation:',
        "        if False:",
        (f"{PROPERTY_TESTS}/test_rlhf_config_round7.py::test_plateau_schedule_warns_without_validation",),
    ),
    Mutation(
        "kl-shifted-state-mask",
        "src/llm/training/rlhf/ppo_trainer.py",
        "        state_mask = response_mask[:, 1:]\n        kl = (kl[:, :-1] * state_mask).sum() / state_mask.sum().clamp(min=1)",
        "        state_mask = response_mask\n        kl = (kl * state_mask).sum() / state_mask.sum().clamp(min=1)",
        (f"{PROPERTY_TESTS}/test_rlhf_config_round7.py::test_kl_masks_the_states_that_predict_response_tokens",),
    ),
    Mutation(
        "qat-resume-signature",
        "src/llm/training/core/engine.py",
        '        if getattr(training_cfg, "use_qat", False):',
        "        if False:",
        (f"{PROPERTY_TESTS}/test_rlhf_config_round7.py::test_a_qat_resume_records_the_quantizer_signature",),
    ),
    Mutation(
        "rms-norm-fp32-accumulation",
        "src/llm/core/rms_norm.py",
        "        mean_square = torch.mean(hidden_states.float().pow(2), dim=dims_to_normalize, keepdim=True)",
        "        mean_square = torch.mean(hidden_states.pow(2), dim=dims_to_normalize, keepdim=True)",
        (f"{PROPERTY_TESTS}/test_core_quant_round7.py::test_rms_norm_does_not_collapse_large_half_precision_inputs",),
    ),
    Mutation(
        "reward-model-fully-masked",
        "src/llm/training/tasks/reward_task.py",
        "            if int((seq_lengths < 0).sum()):",
        "            if False:",
        (f"{PROPERTY_TESTS}/test_core_quant_round7.py::test_reward_model_refuses_a_fully_masked_row",),
    ),
    Mutation(
        "awq-nonfinite-weights",
        "src/llm/quantization/awq.py",
        "        if weight.numel() and not torch.isfinite(weight).all():",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_core_quant_round7.py::test_quantizers_refuse_non_finite_weights",),
    ),
    Mutation(
        "gptq-effective-group-clamp",
        "src/llm/quantization/gptq.py",
        "        gs = min(self.config.group_size, self.in_features)",
        "        gs = self.config.group_size",
        (
            f"{PROPERTY_TESTS}/test_core_quant_round7.py::test_group_size_is_validated_against_the_effective_clamped_group",
        ),
    ),
    Mutation(
        "gptq-forward-input-dtype",
        "src/llm/quantization/_gptq_layer.py",
        "        return out.to(dtype)",
        "        return out",
        (f"{PROPERTY_TESTS}/test_core_quant_round7.py::test_a_quantized_forward_returns_the_input_dtype",),
    ),
    Mutation(
        "sdpa-float-additive-mask",
        "src/llm/core/attn/sdpa.py",
        "            elif attn_mask.dtype.is_floating_point:",
        "            elif False:",
        (f"{PROPERTY_TESTS}/test_core_quant_round7.py::test_a_float_additive_mask_matches_its_boolean_equivalent",),
    ),
    Mutation(
        "mlp-plugin-signature-filter",
        "src/llm/core/transformer_block.py",
        "        if accepted and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_plugin_kwargs_round7.py::test_a_narrow_mlp_plugin_builds_a_block",),
    ),
    # --- round 8 ---------------------------------------------------------
    Mutation(
        "shard-key-zero-workers",
        "src/llm/data/stream_state.py",
        "        if num_workers < 1:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_pe_and_shard_round8.py::test_a_zero_worker_count_cannot_form_a_shard_key",),
    ),
    Mutation(
        "serving-config-bounds",
        "src/llm/serving/config.py",
        '    max_concurrent_requests: int = Field(4, ge=1, description="Max concurrent inference requests")',
        "    max_concurrent_requests: int = 4",
        (f"{PROPERTY_TESTS}/test_config_validation_round8.py::test_serving_numeric_knobs_are_bounded",),
    ),
    Mutation(
        "mla-rejects-kv-heads",
        "src/llm/core/attn/mla.py",
        "        if num_kv_heads is not None and num_kv_heads != num_heads:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_validation_round8.py::test_mla_refuses_kv_heads_it_cannot_implement",),
    ),
    Mutation(
        "registry-impl-keys",
        "src/llm/models/config.py",
        "        if self.norm_impl not in NORM_REGISTRY.names():",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_validation_round8.py::test_registry_backed_model_config_keys_are_validated",),
    ),
    Mutation(
        "stop-list-cap",
        "src/llm/serving/schemas.py",
        "        if len(value) > MAX_STOP_STRINGS:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_validation_round8.py::test_more_than_four_stop_sequences_are_refused",),
    ),
    Mutation(
        "yaml-unknown-keys",
        "src/llm/training/core/config.py",
        "        unknown = [key for key in mapping if key not in known]",
        "        unknown = []",
        (f"{PROPERTY_TESTS}/test_config_validation_round8.py::test_unknown_yaml_keys_are_rejected_with_context",),
    ),
    Mutation(
        "pe-odd-hidden-size",
        "src/llm/core/positional_encoding.py",
        "            pe[0, :, 1::2] = torch.cos(position * div_term[: hidden_size // 2])",
        "            pe[0, :, 1::2] = torch.cos(position * div_term)",
        (f"{PROPERTY_TESTS}/test_pe_and_shard_round8.py::test_sinusoidal_pe_handles_odd_hidden_sizes",),
    ),
    Mutation(
        "pe-non-persistent-buffer",
        "src/llm/core/positional_encoding.py",
        '            self.register_buffer("pe", pe, persistent=False)',
        '            self.register_buffer("pe", pe)',
        (f"{PROPERTY_TESTS}/test_pe_and_shard_round8.py::test_the_sine_table_is_not_persisted",),
    ),
    Mutation(
        "perplexity-ignore-index",
        "src/llm/evaluation/metrics/perplexity.py",
        '            loss = functional.cross_entropy(logits, labels, reduction="mean", ignore_index=self.ignore_index)',
        '            loss = functional.cross_entropy(logits, labels, reduction="mean")',
        (f"{PROPERTY_TESTS}/test_perplexity_round8.py::test_ignore_index_masks_padded_targets",),
    ),
    Mutation(
        "perplexity-all-ignored-inf",
        "src/llm/evaluation/metrics/perplexity.py",
        "        if self.ignore_index is not None and labels.numel() > 0 and bool((labels == self.ignore_index).all().item()):",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_perplexity_round8.py::test_an_all_ignored_batch_reports_inf_not_nan",),
    ),
    Mutation(
        "q4-0-negative-reciprocal",
        "src/llm/export/gguf/quant.py",
        "        return np.where(scale != 0, 1.0 / scale, 0.0)",
        "        return np.where(scale > 0, 1.0 / scale, 0.0)",
        (f"{PROPERTY_TESTS}/test_gguf_quant_round8.py::test_the_reciprocal_handles_negative_scales",),
    ),
    # --- round 11 --------------------------------------------------------
    Mutation(
        "metrics-nonfinite-ratio",
        "src/llm/serving/metrics.py",
        "        if not math.isfinite(ratio):",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_metrics_peft_round11.py::test_a_non_finite_ratio_is_refused",),
    ),
    Mutation(
        "generation-metric-alignment",
        "src/llm/evaluation/metrics/generation.py",
        "    if len(predictions) != len(references):",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_metrics_peft_round11.py::test_generation_metrics_require_aligned_lists",),
    ),
    Mutation(
        "lora-merge-output-preserving",
        "src/llm/core/lora.py",
        "            self.scaling = 0.0",
        "            pass",
        (f"{PROPERTY_TESTS}/test_metrics_peft_round11.py::test_merging_lora_preserves_the_forward_output",),
    ),
    Mutation(
        "lora-merge-idempotent",
        "src/llm/core/lora.py",
        "        if self._merged_scaling is not None:\n            return",
        "        if False:\n            return",
        (
            f"{PROPERTY_TESTS}/test_metrics_peft_round11.py::test_merging_twice_then_unmerging_restores_the_original_base",
        ),
    ),
    Mutation(
        "peft-blank-target-patterns",
        "src/llm/core/peft/types.py",
        "    blank = [p for p in patterns if not p or not p.strip()]",
        "    blank = []",
        (f"{PROPERTY_TESTS}/test_metrics_peft_round11.py::test_blank_target_patterns_are_rejected",),
    ),
    Mutation(
        "mlp-intermediate-size-guard",
        "src/llm/core/mlp.py",
        "        if intermediate_size is not None and intermediate_size < 1:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_core_misc_round11.py::test_a_non_positive_intermediate_size_is_refused",),
    ),
    Mutation(
        "rope-ntk-formula",
        "src/llm/core/rope.py",
        "            base = self.base * (self.scaling_factor ** (self.dim / (self.dim - 2)))",
        "            base = self.base",
        (f"{PROPERTY_TESTS}/test_core_misc_round11.py::test_ntk_scaling_changes_the_inverse_frequencies",),
    ),
    Mutation(
        "synthetic-dedicated-rng",
        "src/llm/data/modules/synthetic.py",
        "        generator = torch.Generator()\n        generator.manual_seed(0)",
        "        generator = None",
        (f"{PROPERTY_TESTS}/test_core_misc_round11.py::test_synthetic_data_ignores_the_global_rng",),
    ),
    Mutation(
        "tokenizer-marker-fastpath",
        "src/llm/tokenization/simple_tokenizer.py",
        "        if text in (self.pad_char, self.eos_char, self.bos_char) and text in self.stoi:",
        "        if text in (self.pad_char, self.eos_char, self.bos_char):",
        (
            f"{PROPERTY_TESTS}/test_core_misc_round11.py::test_an_unregistered_marker_falls_through_to_the_contextual_error",
        ),
    ),
    Mutation(
        "batch-left-pad-mask",
        "src/llm/generation/eager.py",
        "            pad_mask[i, 0, 0, :pad_len] = True",
        "            pass",
        (
            f"{PROPERTY_TESTS}/test_core_misc_round11.py::test_a_left_padded_batch_tells_the_model_which_columns_are_padding",
        ),
    ),
    # --- round 12 --------------------------------------------------------
    Mutation(
        "bleu-corpus-scoring",
        "src/llm/evaluation/metrics/generation.py",
        "        refs = [list(references)]",
        "        refs = [[r] for r in references]",
        (
            f"{PROPERTY_TESTS}/test_metrics_guards_round12.py::test_bleu_scores_the_whole_corpus_not_just_the_first_sentence",
        ),
    ),
    Mutation(
        "empty-bleu-inputs",
        "src/llm/evaluation/metrics/generation.py",
        "        if not predictions or not references:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_metrics_guards_round12.py::test_empty_bleu_inputs_report_zero_instead_of_crashing",),
    ),
    Mutation(
        "dedup-knobs-warning",
        "src/llm/training/core/config.py",
        '        if self.data_source.startswith("dedup_"):',
        "        if True:",
        (f"{PROPERTY_TESTS}/test_config_export_round12.py::test_dedup_knobs_warn_only_without_a_dedup_source",),
    ),
    Mutation(
        "rope-theta-inert-warning",
        "src/llm/models/config.py",
        '        if not self.use_rope and "rope_theta" in self.model_fields_set:',
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_export_round12.py::test_rope_theta_warns_when_explicitly_set_without_rope",),
    ),
    Mutation(
        "export-vocab-bound",
        "src/llm/export/_wrapper.py",
        "    if isinstance(num_embeddings, int):\n        return num_embeddings",
        "    if isinstance(num_embeddings, int):\n        return 100",
        (f"{PROPERTY_TESTS}/test_config_export_round12.py::test_the_export_vocab_is_the_models_embedding_rows",),
    ),
    Mutation(
        "gguf-norm-eps",
        "src/llm/export/gguf/exporter.py",
        "            if eps is not None:\n                return float(eps)",
        "            if False:\n                return float(eps)",
        (f"{PROPERTY_TESTS}/test_config_export_round12.py::test_the_export_records_the_models_live_norm_epsilon",),
    ),
    Mutation(
        "perplexity-horizon",
        "src/llm/evaluation/metrics/perplexity.py",
        "        label_width = max(min(references.shape[1] - 1, _seq_len - 1), 0)",
        "        label_width = max(references.shape[1] - 1, 0)",
        (f"{PROPERTY_TESTS}/test_metrics_guards_round12.py::test_perplexity_scores_the_shared_prediction_horizon",),
    ),
    Mutation(
        "gguf-nonfinite-weights",
        "src/llm/export/gguf/writer.py",
        "    if flat.size and not np.isfinite(flat).all():",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_config_export_round12.py::test_the_gguf_payload_refuses_non_finite_weights",),
    ),
    Mutation(
        "bpe-normalizer-lowercase",
        "src/llm/tokenization/bpe_tokenizer.py",
        "    if lowercase:",
        "    if True:",
        (f"{PROPERTY_TESTS}/test_tokenizer_round12.py::test_the_normalizer_lowercases_only_when_asked",),
    ),
    Mutation(
        "bpe-pad-zero",
        "src/llm/tokenization/bpe_tokenizer.py",
        "        if pad_id is not None:\n            return pad_id",
        "        if pad_id:\n            return pad_id",
        (f"{PROPERTY_TESTS}/test_tokenizer_round12.py::test_pad_id_keeps_a_literal_zero_pad_token",),
    ),
    # --- round 13 --------------------------------------------------------
    Mutation(
        "warmup-longer-than-run-warning",
        "src/llm/training/core/config.py",
        "        if self.warmup_epochs > self.epochs:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_config_guards_round13.py::test_a_warmup_longer_than_the_run_warns",),
    ),
    Mutation(
        "inert-switch-suboptions-warning",
        "src/llm/training/core/config.py",
        "            if getattr(self, master, False):\n                continue",
        "            if False:\n                continue",
        (f"{PROPERTY_TESTS}/test_config_guards_round13.py::test_switch_suboptions_warn_only_when_the_switch_is_off",),
    ),
    Mutation(
        "unused-parallel-size-warning",
        "src/llm/training/core/config.py",
        "            if self.parallel_strategy in strategies:\n                continue",
        "            if True:\n                continue",
        (f"{PROPERTY_TESTS}/test_config_guards_round13.py::test_a_parallel_size_under_an_ignoring_strategy_warns",),
    ),
    Mutation(
        "empty-f1-zero",
        "src/llm/evaluation/metrics/accuracy.py",
        '        if not predictions:\n            return {"f1": 0.0}',
        '        if False:\n            return {"f1": 0.0}',
        (f"{PROPERTY_TESTS}/test_config_guards_round13.py::test_an_empty_f1_batch_reports_zero",),
    ),
    Mutation(
        "kquant-constant-block",
        "src/llm/export/gguf/quant.py",
        "    max_negmin = float(np.maximum(-mins, 0.0).max()) if mins.size else 0.0\n\n    if max_span == 0.0:",
        "    max_negmin = float(np.maximum(-mins, 0.0).max()) if mins.size else 0.0\n\n    if False:",
        (f"{PROPERTY_TESTS}/test_quant_hf_config_round13.py::test_a_constant_positive_block_keeps_its_value",),
    ),
    Mutation(
        "q3-k-group-scale-axis",
        "src/llm/export/gguf/quant.py",
        "        max_abs = groups[np.arange(16), np.abs(groups).argmax(axis=1)]",
        "        max_abs = groups[np.abs(groups).argmax(axis=1), np.arange(16)]",
        (f"{PROPERTY_TESTS}/test_quant_hf_config_round13.py::test_the_q3_k_roundtrip_is_accurate_per_group",),
    ),
    Mutation(
        "hf-config-norm-impl",
        "src/llm/compat/hf_publisher.py",
        '        "norm_impl": norm_impl,',
        '        "norm_impl": "layer_norm",',
        (f"{PROPERTY_TESTS}/test_quant_hf_config_round13.py::test_the_hf_config_persists_the_norm_impl",),
    ),
    Mutation(
        "hf-config-sliding-window",
        "src/llm/compat/hf_publisher.py",
        "    if window_size is not None:",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_quant_hf_config_round13.py::test_the_hf_config_persists_the_sliding_window",),
    ),
    Mutation(
        "hf-config-bias-flags",
        "src/llm/compat/hf_publisher.py",
        '        "qkv_bias": qkv_bias,',
        '        "qkv_bias": True,',
        (f"{PROPERTY_TESTS}/test_quant_hf_config_round13.py::test_the_hf_config_persists_every_bias_flag",),
    ),
    Mutation(
        "published-dtype-quantized-head",
        "src/llm/compat/hf_publisher.py",
        '    lm_head = getattr(model, "lm_head", None)\n    weight = getattr(lm_head, "weight", None)\n    if isinstance(weight, torch.Tensor):\n        return weight.dtype',
        "    return model.lm_head.weight.dtype",
        (
            f"{PROPERTY_TESTS}/test_quant_hf_config_round13.py::test_the_published_dtype_falls_back_to_the_embedding_for_a_quantized_head",
        ),
    ),
    # --- round 60: distributed topology bounds, /v1/models created, RLHF
    # observers, tokenizer weights_only and streaming world_size resume ---
    Mutation(
        "distributed-node-rank-validation",
        "src/llm/training/core/config.py",
        "        if self.node_rank >= self.num_nodes:\n            raise ValueError(",
        "        if False:\n            raise ValueError(",
        (
            f"{PROPERTY_TESTS}/test_dist_config_models_rlhf_tok_stream_round60.py::test_distributed_config_rejects_node_rank_past_num_nodes",
        ),
    ),
    Mutation(
        "models-endpoint-created-field",
        "src/llm/serving/routers/health.py",
        '                "created": _SERVER_STARTED_AT,\n',
        "",
        (
            f"{PROPERTY_TESTS}/test_dist_config_models_rlhf_tok_stream_round60.py::test_models_endpoint_emits_created_field",
        ),
    ),
    Mutation(
        "lr-callback-tolerate-no-optimizer",
        "src/llm/training/core/callbacks.py",
        "        optimizer = self.engine.optimizer\n        if optimizer is None:\n            # Custom-loop tasks (PPO/RLHF) own their optimizers inside the\n            # trainer, so ``engine.optimizer`` is deliberately unset — there\n            # is nothing to observe here. Not an error: the\n            # engine validates the standard-loop contract at setup.\n            return",
        '        optimizer = self.engine.optimizer\n        if optimizer is None:\n            raise RuntimeError("optimizer is not available")',
        (
            f"{PROPERTY_TESTS}/test_dist_config_models_rlhf_tok_stream_round60.py::test_lr_scheduler_callback_tolerates_missing_optimizer",
        ),
    ),
    Mutation(
        "tokenizer-loader-weights-only",
        "src/llm/runtime/tokenizer_factory.py",
        '        return torch.load(path, map_location="cpu", weights_only=True)',
        '        return torch.load(path, map_location="cpu", weights_only=False)',
        (
            f"{PROPERTY_TESTS}/test_dist_config_models_rlhf_tok_stream_round60.py::test_tokenizer_loader_refuses_malicious_pickle",
        ),
    ),
    Mutation(
        "streaming-world-size-validate",
        "src/llm/data/modules/streaming.py",
        "        if int(saved_world_size) != self._world_size:\n            raise ValueError(",
        "        if False:\n            raise ValueError(",
        (
            f"{PROPERTY_TESTS}/test_dist_config_models_rlhf_tok_stream_round60.py::test_streaming_module_rejects_world_size_mismatch",
        ),
    ),
    # --- round 59: empty paged blocks, use_cache forwarding, dedup recycle,
    # prefix ownership and causal mask from real positions ---
    Mutation(
        "paged-attention-empty-block-guard",
        "src/llm/core/paged_attention/attention.py",
        "        if k_seq:\n            k_full = torch.cat(k_seq, dim=1)\n            v_full = torch.cat(v_seq, dim=1)\n        else:",
        "        if True:\n            k_full = torch.cat(k_seq, dim=1)\n            v_full = torch.cat(v_seq, dim=1)\n        else:",
        (
            f"{PROPERTY_TESTS}/test_paged_cache_generation_dedup_round59.py::test_paged_attention_forward_handles_empty_or_oob_blocks",
        ),
    ),
    Mutation(
        "eager-backend-forwards-use-cache",
        "src/llm/generation/backends.py",
        "            use_cache=config.use_cache,\n            stop=config.stop,\n        )",
        "            stop=config.stop,\n        )",
        (f"{PROPERTY_TESTS}/test_paged_cache_generation_dedup_round59.py::test_eager_backend_forwards_use_cache",),
    ),
    Mutation(
        "dedup-reset-cross-run-seen",
        "src/llm/data/sources.py",
        "        self._persisted = set()\n\n    def _should_persist_writes",
        "        pass\n\n    def _should_persist_writes",
        (
            f"{PROPERTY_TESTS}/test_paged_cache_generation_dedup_round59.py::test_dedup_reset_cross_run_seen_recycles_corpus",
        ),
    ),
    Mutation(
        "paged-kv-prefix-owner-guard",
        "src/llm/core/paged_attention/paged_kv_cache.py",
        "            if prefix_hash is not None and self._hash_to_owner.get(prefix_hash) == seq_id:",
        "            if prefix_hash is not None:",
        (
            f"{PROPERTY_TESTS}/test_paged_cache_generation_dedup_round59.py::test_free_hitting_sequence_preserves_owner_prefix",
        ),
    ),
    Mutation(
        "causal-mask-from-real-positions",
        "src/llm/serving/batch_engine.py",
        "        run_attn_mask = col_indices > padded_position_ids[:, None, :, None]",
        "        zero_positions = torch.zeros_like(padded_position_ids)\n        run_attn_mask = col_indices > zero_positions[:, None, :, None]",
        (f"{PROPERTY_TESTS}/test_paged_cache_generation_dedup_round59.py::test_engine_greedy_matches_eager_reference",),
    ),
    # --- round 58: queue_full error, context window, step lock and ONNX
    # half-precision LayerNorm typing ---
    Mutation(
        "scheduler-typed-queue-full-error",
        "src/llm/serving/scheduler.py",
        "                raise QueueFullError(",
        "                raise RuntimeError(",
        (
            f"{PROPERTY_TESTS}/test_serving_onnx_thread_round58.py::test_scheduler_full_queue_raises_typed_queue_full_error",
        ),
    ),
    Mutation(
        "generation-bounds-engineless",
        "src/llm/serving/routers/generate.py",
        '    backend = getattr(service, "backend", None)\n    engine_max = getattr(getattr(backend, "engine", None), "max_seq_len", None)\n    budget_vals = [bound for bound in (model_max_seq, engine_max) if isinstance(bound, int)]\n    if not budget_vals:\n        # No model window surfaced (model without ``max_seq_len``) — nothing\n        # to budget against; the ``max_new_tokens``-only guard above already\n        # ran.\n        return\n    budget = min(budget_vals)',
        '    backend = getattr(service, "backend", None)\n    engine_max = getattr(getattr(backend, "engine", None), "max_seq_len", None)\n    if not isinstance(engine_max, int):\n        return\n    budget_vals = [bound for bound in (model_max_seq, engine_max) if isinstance(bound, int)]\n    budget = min(budget_vals)',
        (f"{PROPERTY_TESTS}/test_serving_onnx_thread_round58.py::test_context_window_rejects_engineless_over_budget",),
    ),
    Mutation(
        "step-lock-across-forward",
        "src/llm/serving/batch_engine.py",
        "        with self._step_lock:\n            inputs = self._lock_step_pre()\n            if inputs is None:\n                stats = StepStats(scheduled=0, total_active_slots=self.slot_allocator.total_slots)\n            else:\n                result = self._forward_and_sample(inputs)\n                stats = self._lock_step_post(result)\n            if self._on_step is not None:\n                self._on_step(stats)\n        return stats",
        "        inputs = self._lock_step_pre()\n        if inputs is None:\n            stats = StepStats(scheduled=0, total_active_slots=self.slot_allocator.total_slots)\n        else:\n            result = self._forward_and_sample(inputs)\n            stats = self._lock_step_post(result)\n        if self._on_step is not None:\n            self._on_step(stats)\n        return stats",
        (f"{PROPERTY_TESTS}/test_serving_onnx_thread_round58.py::test_step_is_serialized_under_concurrent_calls",),
    ),
    Mutation(
        "onnx-layernorm-dtype-normalize",
        "src/llm/export/onnx.py",
        "        _normalize_layer_norm_dtypes(output_path)",
        "        pass",
        (f"{PROPERTY_TESTS}/test_serving_onnx_thread_round58.py::test_onnx_half_export_loads_in_onnxruntime",),
    ),
    # --- round 57: mixed-batch KV decode, MLA mask collapse, GGUF fsync,
    # K-quant positive blocks and EarlyStopping resume ---
    Mutation(
        "kv-cache-decode-start-pos-flatten",
        "src/llm/core/kv_cache.py",
        "            start_pos = start_pos.reshape(-1)",
        "            pass",
        (
            f"{PROPERTY_TESTS}/test_kvcache_mla_gguf_earlystop_round57.py::test_kv_cache_decode_writes_only_each_slots_own_position",
        ),
    ),
    Mutation(
        "mla-mask-last-real-query-row",
        "src/llm/core/attn/mla.py",
        "            row_has_visible = ~flat.all(dim=-1)  # [B, S_q]\n            q_idx = torch.arange(flat.shape[1], device=flat.device)\n            last_real = (q_idx.unsqueeze(0) * row_has_visible).max(dim=-1).values  # [B]\n            view = flat[torch.arange(flat.shape[0], device=flat.device), last_real]  # [B, S_k]",
        "            view = flat[:, -1, :]  # [B, S_k]",
        (
            f"{PROPERTY_TESTS}/test_kvcache_mla_gguf_earlystop_round57.py::test_mla_latent_attention_uses_real_last_query_row",
        ),
    ),
    Mutation(
        "gguf-writer-fsync-before-rename",
        "src/llm/export/gguf/writer.py",
        '    with tmp.open("rb+") as f, contextlib.suppress(OSError):\n        os.fsync(f.fileno())',
        '    with tmp.open("rb+") as f, contextlib.suppress(OSError):\n        pass',
        (f"{PROPERTY_TESTS}/test_kvcache_mla_gguf_earlystop_round57.py::test_gguf_writer_fsyncs_before_rename",),
    ),
    Mutation(
        "k-quant-positive-constant-block",
        "src/llm/export/gguf/quant.py",
        "        if value > 0.0:\n            return value / 15.0, 0.0, spans",
        "        if value > 0.0:\n            return 0.0, 0.0, spans",
        (f"{PROPERTY_TESTS}/test_kvcache_mla_gguf_earlystop_round57.py::test_k_quant_positive_block_roundtrips",),
    ),
    Mutation(
        "early-stopping-restore-patience",
        "src/llm/training/core/callbacks.py",
        '        stored = state.get("early_stopping")\n        if stored is None:\n            return\n        self._resumed = True\n        self.wait = int(stored.get("wait", self.wait))\n        self.stopped_epoch = int(stored.get("stopped_epoch", self.stopped_epoch))\n        if stored.get("best_value") is not None:\n            self.best_value = stored["best_value"]',
        '        stored = state.get("early_stopping")\n        if stored is None:\n            return\n        self._resumed = True',
        (
            f"{PROPERTY_TESTS}/test_kvcache_mla_gguf_earlystop_round57.py::test_early_stopping_persists_patience_across_resume",
        ),
    ),
    # --- round 56: validation-error JSON safety, rank-gated PEFT/dedup writes,
    # RoPE pre-seed and FSDP knob forwarding ---
    Mutation(
        "validation-error-json-safe",
        "src/llm/serving/errors.py",
        '        details={"errors": [_json_safe(error) for error in exc.errors()]},',
        '        details={"errors": list(exc.errors())},',
        (
            f"{PROPERTY_TESTS}/test_errors_dedup_peft_export_fsdp_round56.py::test_validation_error_envelope_is_json_serializable",
        ),
    ),
    Mutation(
        "peft-sidecar-rank0-only",
        "src/llm/training/core/callbacks.py",
        '        if getattr(self.engine, "rank", 0) != 0:\n            # Non-rank-0 processes must NOT write the shared sidecar.\n            return\n',
        "",
        (f"{PROPERTY_TESTS}/test_errors_dedup_peft_export_fsdp_round56.py::test_peft_sidecar_write_is_rank_zero_only",),
    ),
    Mutation(
        "dedup-seen-rank0-only",
        "src/llm/data/sources.py",
        "        if dist.is_available() and dist.is_initialized():\n            return dist.get_rank() == 0\n        return True",
        "        return True",
        (
            f"{PROPERTY_TESTS}/test_errors_dedup_peft_export_fsdp_round56.py::test_dedup_nonzero_rank_does_not_persist_hashes",
        ),
    ),
    Mutation(
        "torchscript-preseed-rope-cache",
        "src/llm/export/torchscript.py",
        "        for module in model.modules():\n            if isinstance(module, RotaryPositionEmbedding):\n                module._update_cos_sin_cache(\n                    example_seq_len, next(model.parameters()).device, next(model.parameters()).dtype\n                )\n",
        "",
        (
            f"{PROPERTY_TESTS}/test_errors_dedup_peft_export_fsdp_round56.py::test_torchscript_export_preseed_rope_cache",
        ),
    ),
    Mutation(
        "engine-forward-fsdp-knobs",
        "src/llm/training/core/engine.py",
        "            fsdp_mixed_precision=self.config.distributed.fsdp_mixed_precision,\n            fsdp_auto_wrap_min_params=self.config.distributed.fsdp_auto_wrap_min_params,\n            fsdp_cpu_offload=self.config.distributed.fsdp_cpu_offload,\n",
        "",
        (
            f"{PROPERTY_TESTS}/test_errors_dedup_peft_export_fsdp_round56.py::test_engine_forwards_fsdp_knobs_to_wrapper",
        ),
    ),
    # --- round 55: corpus cycling, chat first token, empty JSONL warning,
    # scheduler lock and prefix-cache invalidation ---
    Mutation(
        "engine-cycle-exhausted-corpus-reset",
        "src/llm/training/core/engine.py",
        '                    reset()\n                    data_iter = iter(self.dataloader)\n                    try:\n                        batch = next(data_iter)\n                    except StopIteration:\n                        raise RuntimeError("streaming corpus is empty; nothing to train on") from None',
        "                    data_iter = iter(self.dataloader)\n                    batch = next(data_iter)",
        (
            f"{PROPERTY_TESTS}/test_corpus_chat_jsonl_locks_round55.py::test_iter_training_batches_cycles_exhausted_streaming_corpus",
        ),
    ),
    Mutation(
        "chat-stream-keeps-prompt-prefix-token",
        "src/llm/serving/routers/chat.py",
        "                        # Count the decoded tokens, not the SSE chunk — with\n                        # ``stop`` sequences the backend yields several tokens\n                        # through its stop buffer as one multi-token chunk.\n                        token_count += _token_count(token)",
        "                        if prompt.startswith(token):\n                            continue\n                        token_count += _token_count(token)",
        (
            f"{PROPERTY_TESTS}/test_corpus_chat_jsonl_locks_round55.py::test_chat_stream_does_not_drop_prompt_prefix_token",
        ),
    ),
    Mutation(
        "sft-dataset-empty-file-warns",
        "src/llm/data/datasets/sft.py",
        '            logger.warning(\n                f"Parsed 0 usable examples from {self.file_path}: every row was skipped "\n                "(non-object JSON rows, missing instruction/input/output keys, or responses already at "\n                "max_seq_len). Training cannot start from this file."\n            )',
        "            pass",
        (f"{PROPERTY_TESTS}/test_corpus_chat_jsonl_locks_round55.py::test_sft_dataset_warns_when_every_row_skipped",),
    ),
    Mutation(
        "scheduler-get-sequence-lock",
        "src/llm/serving/scheduler.py",
        "        with self._lock:\n            for s in self.running:\n                if s.request_id == request_id:\n                    return s\n            for s in self.waiting:\n                if s.request_id == request_id:\n                    return s\n            return None",
        "        for s in self.running:\n            if s.request_id == request_id:\n                return s\n        for s in self.waiting:\n            if s.request_id == request_id:\n                return s\n        return None",
        (f"{PROPERTY_TESTS}/test_corpus_chat_jsonl_locks_round55.py::test_scheduler_get_sequence_takes_internal_lock",),
    ),
    Mutation(
        "batch-engine-invalidate-prefix-on-release",
        "src/llm/serving/batch_engine.py",
        "        if self.prefix_cache is not None:\n            # The slot is back in the free pool; a later request may reuse it\n            # and overwrite the cached K/V. A leftover prefix entry would\n            # replay stale/in-flight K/V on a prompt match.\n            self.prefix_cache.invalidate_for_slot(slot)",
        "        if self.prefix_cache is not None:\n            pass",
        (f"{PROPERTY_TESTS}/test_corpus_chat_jsonl_locks_round55.py::test_kv_slot_release_invalidates_prefix_cache",),
    ),
    # --- round 54: sklearn F1, engine KV-window bounds, stream error message
    # and atomic quantize save ---
    Mutation(
        "f1-metric-sklearn",
        "src/llm/evaluation/metrics/accuracy.py",
        "        f1 = sklearn_metrics.f1_score(references, predictions, average=self.average, zero_division=0)",
        "        labels = sorted(set(predictions) | set(references), key=str)\n        tp = sum(1 for p, r in zip(predictions, references, strict=True) if p == r and p != 0)\n        score = tp / len(predictions) if predictions else 0.0\n        f1 = score",
        (f"{PROPERTY_TESTS}/test_f1_engine_error_atomic_round54.py::test_f1_metric_matches_sklearn",),
    ),
    Mutation(
        "generation-bounds-backend-engine",
        "src/llm/serving/routers/generate.py",
        '    engine_max = getattr(getattr(backend, "engine", None), "max_seq_len", None)',
        '    engine_max = getattr(getattr(service, "engine", None), "max_seq_len", None)',
        (
            f"{PROPERTY_TESTS}/test_f1_engine_error_atomic_round54.py::test_generation_bounds_reads_backend_engine_window",
        ),
    ),
    Mutation(
        "stream-generator-fixed-error-message",
        "src/llm/serving/routers/generate.py",
        '            yield "Error: stream failed"',
        '            yield "Error: RuntimeError"',
        (
            f"{PROPERTY_TESTS}/test_f1_engine_error_atomic_round54.py::test_stream_generator_error_hides_exception_class_and_counts_partial_tokens",
        ),
    ),
    Mutation(
        "quantize-atomic-save-temp",
        "src/llm/cli/quantize.py",
        '    tmp = output.with_suffix(output.suffix + ".tmp")\n    tmp.unlink(missing_ok=True)\n    torch.save(model_obj, tmp)',
        '    tmp = output.with_suffix(output.suffix + ".tmp")\n    tmp.unlink(missing_ok=True)\n    torch.save(model_obj, output)',
        (
            f"{PROPERTY_TESTS}/test_f1_engine_error_atomic_round54.py::test_atomic_save_leaves_loadable_output_and_no_tmp",
        ),
    ),
    # --- round 53: CLI config validation/apply, 413 framing, bare module blob
    # and legacy compile-prefix stripping ---
    Mutation(
        "cli-serve-config-path-required",
        "src/llm/serving/cli.py",
        '        resolved = Path(config_path)\n        if not resolved.is_file():\n            typer.echo(\n                f"Error: serving config not found: {config_path}. Check the --config value.",\n                err=True,\n            )\n            raise typer.Exit(code=1)\n        cfg = ServingConfig.from_yaml(resolved)',
        "        cfg = ServingConfig.from_yaml(Path(config_path))",
        (f"{PROPERTY_TESTS}/test_cli_middleware_loader_round53.py::test_serve_cli_rejects_missing_config_path",),
    ),
    Mutation(
        "cli-serve-apply-config",
        "src/llm/serving/cli.py",
        "    _api.apply_config(config)",
        "    pass",
        (f"{PROPERTY_TESTS}/test_cli_middleware_loader_round53.py::test_serve_cli_hands_config_to_the_app",),
    ),
    Mutation(
        "middleware-413-send-body",
        "src/llm/serving/middleware.py",
        '        await send({"type": "http.response.body", "body": body})',
        "        pass",
        (f"{PROPERTY_TESTS}/test_cli_middleware_loader_round53.py::test_413_sends_complete_envelope_response",),
    ),
    Mutation(
        "loader-detect-bare-module-blob",
        "src/llm/serving/loader.py",
        '        if isinstance(obj, torch.nn.Module):\n            logger.info("Loading bare quantized model blob from %s", ckpt_path)\n            return TrainingCheckpoint(\n                path=ckpt_path,\n                model_state=obj.state_dict(),\n                model_obj=obj,\n            )',
        "        if False:\n            return TrainingCheckpoint(path=ckpt_path, model_state=obj.state_dict(), model_obj=obj)",
        (
            f"{PROPERTY_TESTS}/test_cli_middleware_loader_round53.py::test_load_training_checkpoint_detects_bare_module_blob",
        ),
    ),
    Mutation(
        "loader-strip-orig-mod-prefix",
        "src/llm/serving/loader.py",
        '        model_state=_strip_compile_prefix(payload["model_state"]),',
        '        model_state=payload["model_state"],',
        (
            f"{PROPERTY_TESTS}/test_cli_middleware_loader_round53.py::test_load_training_checkpoint_strips_orig_mod_prefix",
        ),
    ),
    # --- round 52: paged prefix shortcut/write, ZeRO stage, framework error
    # envelope and CPU compile ---
    Mutation(
        "paged-prefix-shortcut-disabled",
        "src/llm/serving/batch_engine.py",
        "                use_prefix_shortcut = self.prefix_cache is not None and self.paged_kv_cache is None",
        "                use_prefix_shortcut = self.prefix_cache is not None",
        (
            f"{PROPERTY_TESTS}/test_paged_prefix_zero_envelope_round52.py::test_paged_engine_disables_dense_prefix_shortcut",
        ),
    ),
    Mutation(
        "paged-path-dense-prefix-write-disabled",
        "src/llm/serving/batch_engine.py",
        "            if (\n                self.prefix_cache\n                and self.paged_kv_cache is None\n                and len(seq.generated_ids) == 1\n                and not inputs.prefix_full_hits[i]\n            ):",
        "            if (\n                self.prefix_cache\n                and len(seq.generated_ids) == 1\n                and not inputs.prefix_full_hits[i]\n            ):",
        (
            f"{PROPERTY_TESTS}/test_paged_prefix_zero_envelope_round52.py::test_paged_path_does_not_populate_dense_prefix_cache",
        ),
    ),
    Mutation(
        "zero-stage-recorded-and-validated",
        "src/llm/training/distributed/zero.py",
        '            "zero_stage": getattr(self, "_stage", 1),',
        '            "zero_stage": 1,',
        (
            f"{PROPERTY_TESTS}/test_paged_prefix_zero_envelope_round52.py::test_zero_stage_is_recorded_and_cross_stage_load_rejected",
        ),
    ),
    Mutation(
        "framework-http-exception-envelope",
        "src/llm/serving/errors.py",
        "    @app.exception_handler(StarletteHTTPException)",
        "    from fastapi import HTTPException as _FastAPIHTTPException\n    @app.exception_handler(_FastAPIHTTPException)",
        (
            f"{PROPERTY_TESTS}/test_paged_prefix_zero_envelope_round52.py::test_unknown_path_returns_envelope_with_request_id",
        ),
    ),
    Mutation(
        "compile-model-on-cpu",
        "src/llm/serving/loader.py",
        "    if not config.compile_model:\n        return model\n    # The previous version refused to compile on CPU",
        '    if not config.compile_model:\n        return model\n    if config.device == "cpu":\n        return model\n    # The previous version refused to compile on CPU',
        (f"{PROPERTY_TESTS}/test_paged_prefix_zero_envelope_round52.py::test_compile_if_requested_compiles_on_cpu",),
    ),
    # --- round 51: 4-byte token hashing, tokenizer-aware counts, marker counts,
    # multi-byte stop decoding and KV-slot backpressure ---
    Mutation(
        "prefix-hash-4byte-ids",
        "src/llm/serving/batch_engine.py",
        '        return hashlib.sha256(array.array("i", tokens).tobytes()).hexdigest()',
        "        return hashlib.sha256(bytes(tokens)).hexdigest()",
        (f"{PROPERTY_TESTS}/test_hash_tokcount_marker_stop_round51.py::test_prefix_hash_accepts_large_token_ids",),
    ),
    Mutation(
        "batch-generate-token-count-tokens",
        "src/llm/serving/routers/generate.py",
        "            GenerationResponse(generated_text=text, token_count=_token_count(text))",
        "            GenerationResponse(generated_text=text, token_count=len(text))",
        (
            f"{PROPERTY_TESTS}/test_hash_tokcount_marker_stop_round51.py::test_batch_generate_token_count_is_tokenizer_tokens",
        ),
    ),
    Mutation(
        "token-count-special-marker-one",
        "src/llm/serving/routers/generate.py",
        '    for marker in markers:\n        occurrences = rest.count(marker)\n        if not occurrences:\n            continue\n        total += occurrences  # one token per occurrence\n        rest = rest.replace(marker, "")\n    if rest:\n        total += _plain_token_count(encoder, rest)\n    return total',
        "    return _plain_token_count(encoder, text)",
        (f"{PROPERTY_TESTS}/test_hash_tokcount_marker_stop_round51.py::test_token_count_counts_special_marker_as_one",),
    ),
    Mutation(
        "batch-stop-incremental-decoder",
        "src/llm/generation/eager.py",
        "            decoder = IncrementalDecoder(tokenizer)\n            gen_start = len(encoded_prompts[i])\n            for tid in generated_ids[i][gen_start:]:\n                generated_part += decoder.push(tid)\n                truncated = False\n                for s in stops:\n                    if generated_part.endswith(s):\n                        generated_part = generated_part[: -len(s)]\n                        truncated = True\n                        break\n                if truncated:\n                    break\n            generated_part += decoder.finalize()",
        "            gen_start = len(encoded_prompts[i])\n            for tid in generated_ids[i][gen_start:]:\n                generated_part += tokenizer.decode([tid])\n                truncated = False\n                for s in stops:\n                    if generated_part.endswith(s):\n                        generated_part = generated_part[: -len(s)]\n                        truncated = True\n                        break\n                if truncated:\n                    break",
        (
            f"{PROPERTY_TESTS}/test_hash_tokcount_marker_stop_round51.py::test_batch_generate_stop_path_assembles_multibyte_text",
        ),
    ),
    Mutation(
        "slot-allocator-no-free-slots-error",
        "src/llm/serving/batch_engine.py",
        '            raise NoFreeSlotsError(f"all {self.total_slots} KV cache slots are in use")',
        '            raise RuntimeError(f"all {self.total_slots} KV cache slots are in use")',
        (
            f"{PROPERTY_TESTS}/test_hash_tokcount_marker_stop_round51.py::test_slot_allocator_exhaustion_raises_no_free_slots",
        ),
    ),
    # --- round 50: EOS exclusion, prompt-echo strip, streamed token counts,
    # PEFT-free checkpoint keys and empty rejection sets ---
    Mutation(
        "batch-engine-exclude-eos-text",
        "src/llm/serving/batch_engine.py",
        "            if eos_ids and token_id in eos_ids:\n                break",
        "            if False:\n                break",
        (f"{PROPERTY_TESTS}/test_serving_peft_rejection_round50.py::test_batched_engine_excludes_eos_text",),
    ),
    Mutation(
        "generate-route-strip-prompt-echo",
        "src/llm/serving/routers/generate.py",
        "    completion = _strip_prompt_echo(request.prompt, generated_text)",
        "    completion = generated_text",
        (
            f"{PROPERTY_TESTS}/test_serving_peft_rejection_round50.py::test_generate_route_strips_prompt_echo_from_response",
        ),
    ),
    Mutation(
        "stream-generator-decoded-token-count",
        "src/llm/serving/routers/generate.py",
        "                        token_count += _token_count(chunk)",
        "                        token_count += 1",
        (
            f"{PROPERTY_TESTS}/test_serving_peft_rejection_round50.py::test_stream_generator_counts_decoded_tokens_per_chunk",
        ),
    ),
    Mutation(
        "model-state-dict-normalise-peft",
        "src/llm/training/distributed/parallel.py",
        "    return _strip_peft_adapter_state(_strip_compile_prefix(state))",
        "    return _strip_compile_prefix(state)",
        (f"{PROPERTY_TESTS}/test_serving_peft_rejection_round50.py::test_model_state_dict_normalises_peft_wrappers",),
    ),
    Mutation(
        "rejection-sample-empty-keep-raises",
        "src/llm/data/modules/rejection_sample.py",
        "        if kept.shape[0] == 0:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_serving_peft_rejection_round50.py::test_rejection_sample_rejects_empty_keep_set",),
    ),
    # --- round 49: top_p no-op filter, HF tokenizer path validation,
    # dedup warning, SlotPrefixCache LRU promotion and safe-globals retry ---
    Mutation(
        "sampling-top-p-noop-above-one",
        "src/llm/generation/sampling.py",
        "    if top_p is not None and top_p <= 0:",
        "    if top_p is not None and not (0.0 < top_p < 1.0):",
        (f"{PROPERTY_TESTS}/test_sampling_tokenizer_data_round49.py::test_top_p_at_or_above_one_is_a_noop_filter",),
    ),
    Mutation(
        "tokenizer-factory-hf-path-required",
        "src/llm/runtime/tokenizer_factory.py",
        '        if getattr(config, "tokenizer_type", None) == "hf":\n            raise ValueError("tokenizer_path must be specified for HF tokenizer.")\n',
        "",
        (f"{PROPERTY_TESTS}/test_sampling_tokenizer_data_round49.py::test_serving_config_hf_requires_tokenizer_path",),
    ),
    Mutation(
        "streaming-dedup-inmemory-warning",
        "src/llm/data/modules/streaming.py",
        '        if isinstance(text_source, DedupTextSource) and not text_source.write_seen_hashes:\n            logger.warning(\n                "DedupTextSource is running with in-memory only state "\n                "(write_seen_hashes=False). Checkpoint resume re-creates the source, "\n                "so previously-deduplicated records will be re-processed after a resume. "\n                "Set data.seen_hashes_path + data.write_seen_hashes=True for cross-run "\n                "dedup consistency."\n            )\n',
        "",
        (
            f"{PROPERTY_TESTS}/test_sampling_tokenizer_data_round49.py::test_streaming_dedup_without_persisted_state_warns",
        ),
    ),
    Mutation(
        "slot-prefix-cache-lru-promotion",
        "src/llm/serving/batch_engine.py",
        "        key = self.hash_tokens(tokens)\n        if key in self._entries:\n            # Promote to most-recently-used so LRU eviction evicts the\n            # correct entry.\n            self._entries.move_to_end(key)\n            return self._entries[key]\n        return None",
        "        key = self.hash_tokens(tokens)\n        return self._entries.get(key)",
        (f"{PROPERTY_TESTS}/test_sampling_tokenizer_data_round49.py::test_slot_prefix_cache_get_promotes_to_mru",),
    ),
    Mutation(
        "safe-globals-partial-retryable",
        "src/llm/utils/serialization.py",
        '    if failures:\n        logger.warning(\n            "safe-globals allowlist is PARTIAL: %d submodule(s) failed to import "\n            "(soft deps absent, or a broken module). Registration is NOT finalised "\n            "so the next call retries. First failures: %s",\n            len(failures),\n            "; ".join(failures[:5]),\n        )\n    else:\n        _SAFE_GLOBALS_REGISTERED = True',
        "    _SAFE_GLOBALS_REGISTERED = True",
        (f"{PROPERTY_TESTS}/test_sampling_tokenizer_data_round49.py::test_safe_globals_partial_walk_is_retryable",),
    ),
    # --- round 48: forward failure FINISHED, paged KV layer scoping,
    # prefix-cache invalidation, host device resolution and MoE DDP ---
    Mutation(
        "serving-forward-failure-finish",
        "src/llm/serving/batch_engine.py",
        "            for i, seq in enumerate(inputs.running_sequences):\n                seq.status = RequestState.FINISHED\n                self._release_request_slots(seq.request_id, inputs.batch_slots_list[i])",
        "            for i, seq in enumerate(inputs.running_sequences):\n                self._release_request_slots(seq.request_id, inputs.batch_slots_list[i])",
        (f"{PROPERTY_TESTS}/test_serving_paged_kv_device_round48.py::test_forward_failure_marks_sequence_finished",),
    ),
    Mutation(
        "paged-kv-layer-scoped-write",
        "src/llm/core/paged_attention/paged_kv_cache.py",
        "            self.k_cache[layer_idx, block_id, :, in_block_start : in_block_start + count, :] = k_transposed[\n                :, :, token_start:token_end, :\n            ]",
        "            self.k_cache[:, block_id, :, in_block_start : in_block_start + count, :] = k_transposed[\n                :, :, token_start:token_end, :\n            ]",
        (f"{PROPERTY_TESTS}/test_serving_paged_kv_device_round48.py::test_paged_kv_update_scopes_each_layer",),
    ),
    Mutation(
        "paged-kv-free-prefix-invalidate",
        "src/llm/core/paged_attention/paged_kv_cache.py",
        "        if self.prefix_cache is not None:\n            prefix_hash = self._seq_to_hash.pop(seq_id, None)",
        "        if self.prefix_cache is not None:\n            prefix_hash = None",
        (f"{PROPERTY_TESTS}/test_serving_paged_kv_device_round48.py::test_paged_kv_free_invalidates_prefix_entries",),
    ),
    Mutation(
        "resolve-device-host-fallback",
        "src/llm/utils/common.py",
        '    if device is None or device == "auto":\n        return torch.device("cuda" if torch.cuda.is_available() else "cpu")',
        '    if device is None or device == "auto":\n        return torch.device("cuda")',
        (f"{PROPERTY_TESTS}/test_serving_paged_kv_device_round48.py::test_default_device_resolves_to_host",),
    ),
    Mutation(
        "ddp-moe-unused-parameters",
        "src/llm/training/distributed/parallel.py",
        "            find_unused_parameters=uses_moe,",
        "            find_unused_parameters=False,",
        (f"{PROPERTY_TESTS}/test_serving_paged_kv_device_round48.py::test_ddp_enables_unused_parameters_for_moe",),
    ),
    # --- round 47: distill RNG scoping, prefix device/dtype, quantized upcast,
    # logit_bias keys and rolling loglikelihood windows ---
    Mutation(
        "distill-build-model-rng-fork",
        "src/llm/training/tasks/distill_task.py",
        "        with torch.random.fork_rng(devices=[]):\n            torch.manual_seed(_STUDENT_SEED)\n            student = ModelFactory.from_config(self.config.model)\n            teacher = self._build_teacher()\n",
        "        torch.manual_seed(_STUDENT_SEED)\n        student = ModelFactory.from_config(self.config.model)\n        teacher = self._build_teacher()\n",
        (
            f"{PROPERTY_TESTS}/test_distill_peft_quant_eval_round47.py::test_distill_build_model_does_not_leak_global_rng",
        ),
    ),
    Mutation(
        "prefix-tuning-device-dtype",
        "src/llm/core/prefix_tuning.py",
        "        device = first_param.device\n        dtype = first_param.dtype",
        "        device = None\n        dtype = None",
        (
            f"{PROPERTY_TESTS}/test_distill_peft_quant_eval_round47.py::test_prefix_tuning_parameters_follow_base_device_and_dtype",
        ),
    ),
    Mutation(
        "gptq-layer-input-upcast",
        "src/llm/quantization/_gptq_layer.py",
        "            x.to(torch.float32),",
        "            x,",
        (f"{PROPERTY_TESTS}/test_distill_peft_quant_eval_round47.py::test_gptq_quantized_layer_accepts_half_input",),
    ),
    Mutation(
        "generation-request-logit-bias-keys",
        "src/llm/serving/schemas.py",
        '    logit_bias: dict[int | str, float] | None = Field(\n        None,\n        description="OpenAI-compatible per-token additive bias. JSON keys are token ids (as strings); int keys are accepted too, for programmatic callers.",\n    )\n    stream: bool = Field(False, description="Whether to use streaming output (SSE).")',
        '    logit_bias: dict[str, float] | None = Field(\n        None,\n        description="OpenAI-compatible per-token additive bias. JSON keys are token ids (as strings); int keys are accepted too, for programmatic callers.",\n    )\n    stream: bool = Field(False, description="Whether to use streaming output (SSE).")',
        (f"{PROPERTY_TESTS}/test_distill_peft_quant_eval_round47.py::test_logit_bias_accepts_int_and_str_keys",),
    ),
    Mutation(
        "rolling-loglikelihood-window-overlap",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "                start = end - 1  # overlap one context token for the next window",
        "                start = end",
        (
            f"{PROPERTY_TESTS}/test_distill_peft_quant_eval_round47.py::test_rolling_loglikelihood_scores_whole_document",
        ),
    ),
    # --- round 46: TensorBoard degrade, context window guard, folded prefix
    # params, attention scaling and LoRA disabled merge/root wrapper ---
    Mutation(
        "tensorboard-logger-degrade",
        "src/llm/training/core/callbacks.py",
        "            try:\n                self.writer = self._make_writer(log_path)\n            except ImportError:",
        "            if True:\n                self.writer = self._make_writer(log_path)\n            if False:",
        (
            f"{PROPERTY_TESTS}/test_engine_serving_peft_round46.py::test_tensorboard_logger_degrades_when_tensorboard_missing",
        ),
    ),
    Mutation(
        "serving-add-request-context-guard",
        "src/llm/serving/batch_engine.py",
        "        if len(input_ids) + request.max_new_tokens > budget:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_engine_serving_peft_round46.py::test_add_request_rejects_over_context_generation",),
    ),
    Mutation(
        "prefix-tuning-folded-skip",
        "src/llm/core/prefix_tuning.py",
        '            if not hasattr(module, "prefix_small"):\n                # Folded (prefix_small + reparam MLPs removed); no trainable\n                # prefix parameters remain to collect.\n                continue\n',
        "",
        (f"{PROPERTY_TESTS}/test_engine_serving_peft_round46.py::test_folded_prefix_tuning_yields_no_parameters",),
    ),
    Mutation(
        "mla-attention-scale-inverse-sqrt",
        "src/llm/core/attn/mla.py",
        "        self.scale = 1 / math.sqrt(self.head_dim)",
        "        self.scale = math.sqrt(self.head_dim)",
        (f"{PROPERTY_TESTS}/test_engine_serving_peft_round46.py::test_mla_attention_scale_is_inverse_sqrt_head_dim",),
    ),
    Mutation(
        "lora-merge-while-disabled-noop",
        "src/llm/core/lora.py",
        '        if getattr(self, "_original_scaling", None) is not None:\n            # A disabled adapter contributes nothing, so there is no active\n            # delta to fold. Treat merge as a no-op and keep the disable\n            # snapshot intact for a later enable.\n            return',
        "        if False:\n            return",
        (
            f"{PROPERTY_TESTS}/test_engine_serving_peft_round46.py::test_lora_merge_while_disabled_is_noop_and_round_trips",
        ),
    ),
    # --- round 45: auth byte compare, flash block kwargs, streaming window tail,
    # PEFT shape check and periodic-eval state persistence ---
    Mutation(
        "auth-constant-time-compare",
        "src/llm/serving/auth.py",
        '    return hmac.compare_digest(\n        provided.encode("utf-8", "surrogatepass"),\n        expected.encode("utf-8", "surrogatepass"),\n    )',
        "    return provided == expected",
        (f"{PROPERTY_TESTS}/test_auth_flash_stream_peft_round45.py::test_api_key_check_uses_constant_time_comparison",),
    ),
    Mutation(
        "auth-credentials-byte-compare",
        "src/llm/serving/auth.py",
        '    return hmac.compare_digest(\n        provided.encode("utf-8", "surrogatepass"),\n        expected.encode("utf-8", "surrogatepass"),\n    )',
        "    return hmac.compare_digest(provided, expected)",
        (f"{PROPERTY_TESTS}/test_auth_flash_stream_peft_round45.py::test_credentials_match_accepts_non_ascii",),
    ),
    Mutation(
        "flash-attn-block-kwargs",
        "src/llm/core/attn/flash_attn.py",
        "        self.window_size = window_size",
        "        self.window_size = None",
        (f"{PROPERTY_TESTS}/test_auth_flash_stream_peft_round45.py::test_flash_attention_accepts_block_kwargs",),
    ),
    Mutation(
        "streaming-window-tail-carried",
        "src/llm/data/datasets/streaming.py",
        "                buffer = buffer[self.max_seq_len - self.overlap :]",
        "                buffer = buffer[self.max_seq_len - self.overlap :] if self.overlap > 0 else []",
        (f"{PROPERTY_TESTS}/test_auth_flash_stream_peft_round45.py::test_streaming_window_tail_is_not_discarded",),
    ),
    Mutation(
        "load-peft-shape-mismatch-error",
        "src/llm/core/peft/checkpoint.py",
        "            if tuple(saved_tensor.shape) != tuple(p.shape):\n                raise RuntimeError(",
        "            if False:\n                raise RuntimeError(",
        (
            f"{PROPERTY_TESTS}/test_auth_flash_stream_peft_round45.py::test_load_peft_shape_mismatch_names_param_and_shapes",
        ),
    ),
    Mutation(
        "evaluation-callback-state-persisted",
        "src/llm/training/core/callbacks.py",
        '        return {"periodic_eval": {"last_eval_step": self._last_eval_step}}',
        "        return None",
        (f"{PROPERTY_TESTS}/test_auth_flash_stream_peft_round45.py::test_evaluation_callback_persists_last_eval_step",),
    ),
    # --- round 44: eval cadence on global_step, batches_seen telemetry,
    # interior micro-step grad norm, flash-attn probe and NaN loss warning ---
    Mutation(
        "evaluation-callback-global-step-gate",
        "src/llm/training/core/callbacks.py",
        "        if global_step < 1 or global_step % self.eval_interval != 0:\n            return",
        "        if global_step < 0:\n            return",
        (f"{PROPERTY_TESTS}/test_training_telemetry_flash_round44.py::test_evaluation_callback_gates_on_global_step",),
    ),
    Mutation(
        "tensorboard-logger-batches-seen",
        "src/llm/training/core/callbacks.py",
        '            global_step = getattr(self.engine, "batches_seen", self.engine.global_step)',
        "            global_step = self.engine.global_step",
        (f"{PROPERTY_TESTS}/test_training_telemetry_flash_round44.py::test_batch_telemetry_x_index_is_batches_seen",),
    ),
    Mutation(
        "engine-no-placeholder-grad-norm",
        "src/llm/training/core/engine.py",
        "                grad_norm = None\n\n            # ``loss`` here is the RAW micro-batch loss",
        "                grad_norm = torch.tensor(0.0, device=self.device)\n\n            # ``loss`` here is the RAW micro-batch loss",
        (
            f"{PROPERTY_TESTS}/test_training_telemetry_flash_round44.py::test_interior_micro_steps_have_no_gradient_norm",
        ),
    ),
    Mutation(
        "flash-attn-availability-gate",
        "src/llm/core/attn/flash_attn.py",
        "        if not FLASH_ATTN_AVAILABLE:",
        "        if False:",
        (
            f"{PROPERTY_TESTS}/test_training_telemetry_flash_round44.py::test_flash_attention_unavailable_raises_import_error",
        ),
    ),
    Mutation(
        "lm-task-nan-loss-warning",
        "src/llm/training/tasks/lm_task.py",
        '            logger.warning(\n                "Non-finite training loss detected (%s) — criterion returned %s. Reporting "\n                "loss 0.0 / ppl 1.0 so the run continues, but this batch was NOT "\n                "learned; check learning rate, dtype, and data for divergence.",\n                "NaN" if torch.isnan(loss) else ("+inf" if loss.item() > 0 else "-inf"),\n                loss.item(),\n            )',
        "            pass",
        (f"{PROPERTY_TESTS}/test_training_telemetry_flash_round44.py::test_lm_task_warns_on_nan_loss",),
    ),
    # --- round 43: plugin failure isolation, builtins bootstrap lock,
    # DVC graceful degradation and checkpoint config/structural mismatch ---
    Mutation(
        "plugins-isolate-broken-import",
        "src/llm/runtime/plugins.py",
        "    try:\n        return ep.load()\n    except Exception as exc:  # noqa: BLE001 - one bad plugin must not block others\n        logger.error(\n            \"Failed to load plugin entry point '%s' in group '%s': %s: %s\",\n            name,\n            group,\n            type(exc).__name__,\n            exc,\n        )\n        return None",
        "    return ep.load()",
        (f"{PROPERTY_TESTS}/test_runtime_checkpoint_data_round43.py::test_plugin_loader_isolates_broken_plugins",),
    ),
    Mutation(
        "bootstrap-double-checked-lock",
        "src/llm/runtime/bootstrap.py",
        '    with _registration_lock:\n        if _builtins_registered:\n            return\n\n        load_entry_point_registry("llm.models", MODEL_REGISTRY)',
        '    if True:\n        load_entry_point_registry("llm.models", MODEL_REGISTRY)',
        (f"{PROPERTY_TESTS}/test_runtime_checkpoint_data_round43.py::test_builtins_bootstrap_cold_start_race_is_safe",),
    ),
    Mutation(
        "dvc-init-no-op-degrade",
        "src/llm/data/dvc.py",
        '    if not DVC_AVAILABLE:\n        # Same no-op+warning degradation as dvc_add / dvc_pull (\n        # ): previously init_dvc shelled out anyway and\n        # raised FileNotFoundError when the dvc CLI was absent.\n        logger.warning(\n            "init_dvc(%s) skipped: DVC is not installed. Install with `uv sync --extra dvc` to enable data versioning.",\n            repo_root,\n        )\n        return False',
        "    pass",
        (f"{PROPERTY_TESTS}/test_runtime_checkpoint_data_round43.py::test_init_dvc_degrades_when_dvc_unavailable",),
    ),
    Mutation(
        "checkpoint-reject-model-config-mismatch",
        "src/llm/checkpoint/manager.py",
        '        if expected_model_config and payload.get("model_config"):\n            mismatches = _model_config_mismatches(expected_model_config, payload["model_config"])\n            if mismatches:\n                raise ValueError(\n                    f"Checkpoint at {ckp_path} was saved with a different model/schedule "\n                    f"configuration: {\', \'.join(f\'{k} (ckpt {v[0]}, now {v[1]})\' for k, v in mismatches.items())}. "\n                    "Refusing to silently resume with mismatched weights — fix the config or "\n                    "point resume_from_checkpoint at a compatible checkpoint."\n                )',
        '        if False:\n            raise ValueError("mismatch")',
        (f"{PROPERTY_TESTS}/test_runtime_checkpoint_data_round43.py::test_resume_rejects_mismatched_model_config",),
    ),
    Mutation(
        "checkpoint-raise-structural-mismatch",
        "src/llm/checkpoint/manager.py",
        '            if isinstance(e, RuntimeError) and any(\n                marker in message\n                for marker in ("size mismatch", "unexpected key", "missing key", "too many dimensions")\n            ):\n                raise RuntimeError(\n                    f"Checkpoint at {ckp_path} does not match the current model architecture "\n                    f"(state_dict mismatch: {message.splitlines()[0]}). Refusing to silently "\n                    "restart from scratch — fix the model config or point resume_from_checkpoint "\n                    "at a compatible checkpoint."\n                ) from e',
        '            if False:\n                raise RuntimeError("architecture mismatch") from e',
        (
            f"{PROPERTY_TESTS}/test_runtime_checkpoint_data_round43.py::test_resume_structural_mismatch_raises_not_scratch",
        ),
    ),
    # --- round 42: strict publish mapping, multimodal disjoint val split,
    # fusion embed_dim and F1 sklearn install hint ---
    Mutation(
        "publish-strict-unmapped-weights",
        "src/llm/compat/weight_mapping.py",
        '        if strict:\n            # Publishing path: unmapped weights mean the checkpoint would be a\n            # STRICT SUBSET of the model. Measured on an MoE model\n            # (vocab=64, hidden=32, layers=2, heads=4, num_experts=4, top_k=2):\n            # 73,408 of 80,000 parameters (91.8%) vanished, the file could not\n            # be loaded back, and the caller saw success. A warning cannot carry\n            # that.\n            raise ValueError(\n                f"{len(unmapped)} weight(s) have no HuggingFace mapping for architecture "\n                f"{architecture!r} (first: {unmapped[:5]}). Publishing would silently drop them, "\n                "producing a checkpoint that cannot be loaded back. This architecture is not "\n                "supported for export."\n            )\n        logger.warning(f"Unmapped weights (ours -> HF): {unmapped[:10]}{\'...\' if len(unmapped) > 10 else \'\'}")',
        '        if False:\n            raise ValueError("unmapped")\n        logger.warning(f"Unmapped weights (ours -> HF): {unmapped[:10]}")',
        (f"{PROPERTY_TESTS}/test_publish_multimodal_f1_round42.py::test_save_pretrained_refuses_unmapped_weights",),
    ),
    Mutation(
        "multimodal-disjoint-val-split",
        "src/llm/multimodal/data.py",
        "            self.val_dataset = TensorDataset(inputs[num:], labels[num:], modal_embeds[num:])",
        "            self.val_dataset = self.train_dataset",
        (
            f"{PROPERTY_TESTS}/test_publish_multimodal_f1_round42.py::test_multimodal_validation_split_is_disjoint_from_train",
        ),
    ),
    Mutation(
        "multimodal-val-dataloader-split",
        "src/llm/multimodal/data.py",
        "        if self.val_dataset is None:\n            return None, None\n        sampler = DistributedSampler(\n            self.val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False\n        )\n        return self.build_dataloader(self.val_dataset, sampler, collate_fn=self._collate), sampler",
        "        if self.train_dataset is None:\n            return None, None\n        sampler = DistributedSampler(\n            self.train_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False\n        )\n        return self.build_dataloader(self.train_dataset, sampler, collate_fn=self._collate), sampler",
        (
            f"{PROPERTY_TESTS}/test_publish_multimodal_f1_round42.py::test_multimodal_val_dataloader_serves_validation_split",
        ),
    ),
    Mutation(
        "multimodal-fusion-embed-dim",
        "src/llm/multimodal/task.py",
        '            modal_dim=getattr(self.data_module, "embed_dim", None),',
        "            modal_dim=None,",
        (
            f"{PROPERTY_TESTS}/test_publish_multimodal_f1_round42.py::test_multimodal_embed_dim_reaches_fusion_projection",
        ),
    ),
    Mutation(
        "f1-sklearn-install-hint",
        "src/llm/evaluation/metrics/accuracy.py",
        '        try:\n            sklearn_metrics = import_module("sklearn.metrics")\n        except ImportError as exc:\n            raise ImportError(\n                "scikit-learn is an optional evaluation dependency. Install with `pip install \'llm[eval]\'`."\n            ) from exc',
        '        sklearn_metrics = import_module("sklearn.metrics")',
        (
            f"{PROPERTY_TESTS}/test_publish_multimodal_f1_round42.py::test_f1_metric_names_eval_extra_when_sklearn_missing",
        ),
    ),
    # --- round 41: plugin registry callable/overwrite/collision, LMTask
    # batch guard and hf_loader unexpected weights ---
    Mutation(
        "plugins-registry-callable-check",
        "src/llm/runtime/plugins.py",
        "        if not callable(factory):\n            logger.error(\n                \"Entry point '%s' in group '%s' resolved to %s, which is not callable; skipped.\",\n                ep.name,\n                group,\n                type(factory).__name__,\n            )\n            continue\n",
        "",
        (
            f"{PROPERTY_TESTS}/test_registry_loader_eval_round41.py::test_registry_loader_rejects_non_callable_entry_points",
        ),
    ),
    Mutation(
        "plugins-registry-overwrite-replace",
        "src/llm/runtime/plugins.py",
        "        if preexisting:\n            # ``overwrite=True`` and the name is already registered:\n            # ``Registry.register`` would raise, so use the explicit\n            # replace path.\n            registry.replace(ep.name, factory)\n        else:\n            registry.register(ep.name, factory)",
        "        registry.register(ep.name, factory)",
        (f"{PROPERTY_TESTS}/test_registry_loader_eval_round41.py::test_registry_loader_overwrite_replaces_existing",),
    ),
    Mutation(
        "plugins-registry-collision-warning",
        "src/llm/runtime/plugins.py",
        '            logger.warning(\n                "Skipping entry point \'%s\' in group \'%s\': name already "\n                "registered (built-in or earlier plugin); pass overwrite=True "\n                "to replace it.",\n                ep.name,\n                group,\n            )\n            continue',
        "            continue",
        (f"{PROPERTY_TESTS}/test_registry_loader_eval_round41.py::test_registry_loader_warns_on_builtin_collision",),
    ),
    Mutation(
        "lm-task-positive-batch-size",
        "src/llm/evaluation/eval_tasks/lm_task.py",
        '        if batch_size < 1:\n            # ``batched(x, 0)`` raises a bare "n must be at least one" that\n            # names neither the caller\'s config nor the offending value —\n            # not a usable config error. Fail fast at construction.\n            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")',
        '        if False:\n            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")',
        (f"{PROPERTY_TESTS}/test_registry_loader_eval_round41.py::test_lm_task_rejects_nonpositive_batch_size",),
    ),
    Mutation(
        "hf-loader-reject-foreign-weights",
        "src/llm/compat/hf_loader.py",
        '    if foreign_unconsumed:\n        raise ValueError(\n            f"checkpoint has {len(foreign_unconsumed)} weight(s) the {architecture!r} mapping does not cover "\n            f"(first: {sorted(foreign_unconsumed)[:5]}); refusing to silently drop them at random init"\n        )',
        '    if False:\n        raise ValueError("foreign")',
        (f"{PROPERTY_TESTS}/test_registry_loader_eval_round41.py::test_from_pretrained_rejects_unexpected_extra_keys",),
    ),
    # --- round 40: SFT front truncation, over-window completion drop,
    # non-finite penalties/logit_bias, perplexity coercion and metric names ---
    Mutation(
        "sft-front-truncation",
        "src/llm/data/datasets/sft.py",
        "        if len(input_ids) > self.max_seq_len:\n            input_ids = input_ids[-self.max_seq_len :]\n            labels = labels[-self.max_seq_len :]",
        "        if len(input_ids) > self.max_seq_len:\n            input_ids = input_ids[: self.max_seq_len]\n            labels = labels[: self.max_seq_len]",
        (f"{PROPERTY_TESTS}/test_data_eval_metrics_round40.py::test_sft_truncation_keeps_supervised_response_tail",),
    ),
    Mutation(
        "sft-drop-overwindow-response",
        "src/llm/data/datasets/sft.py",
        '                    if len(self.tokenizer.encode(_response_text)) >= self.max_seq_len:\n                        logger.warning(\n                            "Skipping SFT row whose response alone reaches max_seq_len=%d: "\n                            "no prompt context could survive truncation.",\n                            self.max_seq_len,\n                        )\n                        continue',
        "                    if False:\n                        continue",
        (f"{PROPERTY_TESTS}/test_data_eval_metrics_round40.py::test_sft_drops_response_over_window",),
    ),
    Mutation(
        "sampling-nonfinite-penalty",
        "src/llm/generation/sampling.py",
        '    if not math.isfinite(repetition_penalty):\n        # NaN fails both `<= 0` and `== 1.0`, so it passed the guard below and the\n        # early return, then wrote NaN into every seen token\'s score (measured:\n        # 3 of 20 entries became NaN). The softmax that follows then produces a\n        # NaN distribution and generation dies far from the cause.\n        raise ValueError(f"repetition_penalty must be finite, got {repetition_penalty!r}")\n',
        "",
        (f"{PROPERTY_TESTS}/test_data_eval_metrics_round40.py::test_penalty_helpers_reject_nonfinite_values",),
    ),
    Mutation(
        "sampling-nonfinite-logit-bias",
        "src/llm/generation/sampling.py",
        '    for bias_value in logit_bias.values():\n        if not math.isfinite(bias_value):\n            raise ValueError(f"logit_bias values must be finite, got {bias_value!r}")',
        "    pass",
        (f"{PROPERTY_TESTS}/test_data_eval_metrics_round40.py::test_logit_bias_rejects_nonfinite_values",),
    ),
    Mutation(
        "perplexity-1d-references",
        "src/llm/evaluation/metrics/perplexity.py",
        "        references = torch.atleast_2d(references)",
        "        pass",
        (
            f"{PROPERTY_TESTS}/test_data_eval_metrics_round40.py::test_perplexity_accepts_1d_and_rejects_ragged_references",
        ),
    ),
    Mutation(
        "metrics-resolve-unknown-spot",
        "src/llm/evaluation/metrics/__init__.py",
        '            available = ", ".join(sorted(METRIC_REGISTRY))',
        '            available = ", ".join(sorted(METRIC_REGISTRY))\n            continue',
        (f"{PROPERTY_TESTS}/test_data_eval_metrics_round40.py::test_resolve_metrics_rejects_unknown_names",),
    ),
    # --- round 39: HF arch detection, weight-role mapping, tied embeddings,
    # attention_bias mapping and MLA roundtrip ---
    Mutation(
        "compat-mixtral-distinct",
        "src/llm/compat/weight_mapping.py",
        '    if "llama" in model_type:\n        return "llama"\n    elif "mixtral" in model_type:',
        '    if "llama" in model_type:\n        return "llama"\n    elif "mixtral" in model_type:\n        return "llama"\n    elif False:',
        (f"{PROPERTY_TESTS}/test_hf_compat_round39.py::test_unsupported_architectures_are_detected_distinctly",),
    ),
    Mutation(
        "compat-unknown-rejected",
        "src/llm/compat/weight_mapping.py",
        '    model_type = config.get("model_type", "").lower()',
        '    model_type = config.get("model_type", "").lower()\n    if model_type in ("gpt2", "gemma", "baichuan"):\n        return "llama"',
        (f"{PROPERTY_TESTS}/test_hf_compat_round39.py::test_unsupported_architectures_are_detected_distinctly",),
    ),
    Mutation(
        "compat-gate-up-role-map",
        "src/llm/compat/weight_mapping.py",
        '    "model.layers.{layer}.mlp.gate_proj.weight": "transformer_blocks.{layer}.mlp.fc1.weight",\n    "model.layers.{layer}.mlp.gate_proj.bias": "transformer_blocks.{layer}.mlp.fc1.bias",\n    "model.layers.{layer}.mlp.up_proj.weight": "transformer_blocks.{layer}.mlp.gate_proj.weight",\n    "model.layers.{layer}.mlp.up_proj.bias": "transformer_blocks.{layer}.mlp.gate_proj.bias",',
        '    "model.layers.{layer}.mlp.gate_proj.weight": "transformer_blocks.{layer}.mlp.gate_proj.weight",\n    "model.layers.{layer}.mlp.up_proj.weight": "transformer_blocks.{layer}.mlp.fc1.weight",',
        (f"{PROPERTY_TESTS}/test_hf_compat_round39.py::test_hf_gate_up_map_by_role_not_name",),
    ),
    Mutation(
        "compat-attention-bias-map",
        "src/llm/compat/weight_mapping.py",
        '        "qkv_bias": hf_config.get("qkv_bias", hf_config.get("attention_bias", False)),\n        "mlp_bias": hf_config.get("mlp_bias", hf_config.get("attention_bias", False)),\n        "lm_head_bias": hf_config.get("lm_head_bias", hf_config.get("attention_bias", False)),',
        '        "qkv_bias": hf_config.get("qkv_bias", False),\n        "mlp_bias": hf_config.get("mlp_bias", False),\n        "lm_head_bias": hf_config.get("lm_head_bias", False),',
        (f"{PROPERTY_TESTS}/test_hf_compat_round39.py::test_attention_bias_maps_to_bias_flags",),
    ),
    Mutation(
        "compat-tied-embeddings-copy",
        "src/llm/compat/hf_loader.py",
        '    if "lm_head.weight" in missing and "embedding_layer.token_embeddings.weight" in converted_state_dict:',
        "    if False:",
        (f"{PROPERTY_TESTS}/test_hf_compat_round39.py::test_tied_checkpoint_copies_embeddings_into_lm_head",),
    ),
    Mutation(
        "compat-persist-mla-attn-impl",
        "src/llm/compat/hf_publisher.py",
        '    attn_impl = "mla" if type(model.transformer_blocks[0].self_attn).__name__ == "MultiLatentAttention" else "mha"',
        '    attn_impl = "mha"',
        (f"{PROPERTY_TESTS}/test_hf_compat_round39.py::test_mla_roundtrip_preserves_attn_impl",),
    ),
    # --- round 38: PEFT safe weights_only load, nested rope_theta, and
    # persisted use_glu / norm_first / pos_encoding_learned flags ---
    Mutation(
        "peft-load-weights-only",
        "src/llm/core/peft/checkpoint.py",
        '    payload = torch.load(in_path, weights_only=True, map_location="cpu")',
        '    payload = torch.load(in_path, weights_only=False, map_location="cpu")',
        (f"{PROPERTY_TESTS}/test_peft_compat_round38.py::test_load_peft_uses_weights_only_safe_loader",),
    ),
    Mutation(
        "compat-rope-theta-nested",
        "src/llm/compat/weight_mapping.py",
        '    parameters = hf_config.get("rope_parameters")\n    if isinstance(parameters, dict):\n        nested = parameters.get("rope_theta")\n        if nested is not None:\n            return float(nested)\n    flat = hf_config.get("rope_theta")',
        '    flat = hf_config.get("rope_theta")',
        (f"{PROPERTY_TESTS}/test_peft_compat_round38.py::test_rope_theta_reads_nested_rope_parameters",),
    ),
    Mutation(
        "publisher-persist-use-glu",
        "src/llm/compat/hf_publisher.py",
        '    use_glu = bool(getattr(mlp0, "use_glu", True))',
        "    use_glu = True",
        (f"{PROPERTY_TESTS}/test_peft_compat_round38.py::test_save_pretrained_persists_use_glu",),
    ),
    Mutation(
        "publisher-persist-norm-first",
        "src/llm/compat/hf_publisher.py",
        '    norm_first = bool(getattr(model, "norm_first", True))',
        "    norm_first = True",
        (f"{PROPERTY_TESTS}/test_peft_compat_round38.py::test_save_pretrained_persists_norm_first",),
    ),
    Mutation(
        "publisher-persist-learned-pe",
        "src/llm/compat/hf_publisher.py",
        '    pos_encoding_learned = bool(getattr(model.embedding_layer.positional_encoding, "learned", False))',
        "    pos_encoding_learned = False",
        (f"{PROPERTY_TESTS}/test_peft_compat_round38.py::test_save_pretrained_persists_learned_positional_encoding",),
    ),
    Mutation(
        "compat-config-flags",
        "src/llm/compat/weight_mapping.py",
        '        "use_glu": hf_config.get("use_glu", True),',
        '        "use_glu": True,',
        (f"{PROPERTY_TESTS}/test_peft_compat_round38.py::test_config_mapping_honors_persisted_flags",),
    ),
    # --- round 37: speculative context truncation, filtered acceptance,
    # undecodable tail mask, batch truncation order and lm_eval string stops ---
    Mutation(
        "speculative-context-truncation",
        "src/llm/generation/speculative.py",
        "    if max_seq_len is not None and len(prompt_ids) + max_new_tokens > max_seq_len:\n        keep = max(1, max_seq_len - max_new_tokens)\n        prompt_ids = prompt_ids[-keep:]",
        "    if False:\n        keep = max(1, max_seq_len - max_new_tokens)\n        prompt_ids = prompt_ids[-keep:]",
        (f"{PROPERTY_TESTS}/test_gen_parity_masks_round37.py::test_speculative_truncates_long_prompt_like_eager",),
    ),
    Mutation(
        "speculative-filtered-acceptance",
        "src/llm/generation/speculative.py",
        "        target_probs = sampling_probs(target_relevant, temperature=temperature, top_k=top_k, top_p=top_p)",
        "        target_probs = sampling_probs(target_relevant, temperature=temperature)",
        (f"{PROPERTY_TESTS}/test_gen_parity_masks_round37.py::test_speculative_acceptance_uses_filtered_distribution",),
    ),
    Mutation(
        "sampling-undecodable-tail-mask",
        "src/llm/generation/sampling.py",
        '    if logits.dim() == 1:\n        logits[tokenizer_vocab_size:] = -float("inf")\n    else:\n        logits[:, tokenizer_vocab_size:] = -float("inf")',
        "    pass",
        (f"{PROPERTY_TESTS}/test_gen_parity_masks_round37.py::test_mask_undecodable_logits_pins_tail_to_neg_inf",),
    ),
    Mutation(
        "eager-batch-truncate-before-pad",
        "src/llm/generation/eager.py",
        "    if truncate_len > 0:\n        max_prompt_len = max(len(ids) for ids in encoded_prompts)\n        if max_prompt_len + max_new_tokens > max_seq_len:\n            encoded_prompts = [ids[-truncate_len:] if len(ids) > truncate_len else ids for ids in encoded_prompts]",
        "    if False:\n        max_prompt_len = max(len(ids) for ids in encoded_prompts)",
        (f"{PROPERTY_TESTS}/test_gen_parity_masks_round37.py::test_batch_generate_truncates_before_penalties",),
    ),
    Mutation(
        "lm-eval-string-until-stop",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "        decoded = self.tokenizer.decode(generated)\n        return any(isinstance(stop, str) and stop and decoded.endswith(stop) for stop in until)",
        "        return False",
        (f"{PROPERTY_TESTS}/test_gen_parity_masks_round37.py::test_lm_eval_generate_until_stops_on_string_until",),
    ),
    # --- round 36: speculative residual, EOS halt, draft budget, empty prompt
    # and per-row sampling top-k ---
    Mutation(
        "speculative-rejection-residual",
        "src/llm/generation/speculative.py",
        "            residual = (target_probs[reject_pos] - draft_probs[reject_pos]).clamp(min=0.0)\n            if residual.sum() <= 0:",
        "            residual = torch.softmax(\n                target_penalized[reject_pos] - draft_penalized[reject_pos], dim=-1\n            )\n            if residual.sum() <= 0:",
        (
            f"{PROPERTY_TESTS}/test_speculative_generation_round36.py::test_speculative_rejection_correction_matches_residual",
        ),
    ),
    Mutation(
        "speculative-eos-before-decode",
        "src/llm/generation/speculative.py",
        "            tok = draft_tokens[i]\n            if eos_ids and tok in eos_ids:\n                for chunk in _flush_held(buffer):\n                    yield chunk\n                return",
        "            tok = draft_tokens[i]\n            if False:\n                for chunk in _flush_held(buffer):\n                    yield chunk\n                return",
        (f"{PROPERTY_TESTS}/test_speculative_generation_round36.py::test_speculative_eos_text_excluded_from_output",),
    ),
    Mutation(
        "speculative-draft-budget-cap",
        "src/llm/generation/speculative.py",
        "        for _ in range(min(gamma, remaining)):",
        "        for _ in range(gamma):",
        (
            f"{PROPERTY_TESTS}/test_speculative_generation_round36.py::test_speculative_draft_budget_stays_within_context",
        ),
    ),
    Mutation(
        "speculative-empty-prompt-guard",
        "src/llm/generation/speculative.py",
        '    prompt_ids = tokenizer.encode(prompt)\n    if not prompt_ids:\n        # Mirror the eager backend\'s empty-prompt fix:\n        # an empty prompt decodes to zero tokens, and the very first scoring\n        # slice ``target_logits[0, context_len - 1 : ...]`` with ``[-1:]`` on\n        # a 0-length row raises an opaque IndexError. Reject it explicitly.\n        raise ValueError("prompt must decode to at least one token (got an empty token sequence)")',
        "    prompt_ids = tokenizer.encode(prompt)",
        (
            f"{PROPERTY_TESTS}/test_speculative_generation_round36.py::test_speculative_rejects_empty_prompt_with_value_error",
        ),
    ),
    Mutation(
        "sampling-top-k-per-row",
        "src/llm/generation/sampling.py",
        "        values, _ = torch.topk(next_logits, min(top_k, vocab_size), dim=-1)\n        # `next_logits` is a fresh ``logits / temperature`` tensor (never a\n        # view of the caller's input), so masking it in place is safe — the\n        # clone here was redundant and cost a full-vocab allocation per call.\n        # ``values[..., -1:]`` is the per-row top-k threshold: ``[:, -1]``\n        # would pick only the LAST row's threshold and blow the broadcast.\n        next_logits[next_logits < values[..., -1:]] = -torch.inf",
        "        values, _ = torch.topk(next_logits, min(top_k, vocab_size), dim=-1)\n        next_logits[next_logits < values[:, -1]] = -torch.inf",
        (f"{PROPERTY_TESTS}/test_speculative_generation_round36.py::test_sampling_probs_top_k_is_per_row",),
    ),
    # --- round 35: LM next-token shift, non-finite loss guards, empty
    # validation, epoch LR and PPO custom-loop max_steps ---
    Mutation(
        "lm-next-token-shift",
        "src/llm/training/tasks/lm_task.py",
        '        shift_logits = logits[..., :-1, :].contiguous()\n        shift_labels = targets[..., 1:].contiguous()\n        if shift_labels.numel() == 0:\n            raise ValueError("sequence length must be > 1 for next-token language modeling")\n\n        loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))',
        '        shift_logits = logits\n        shift_labels = targets\n        if shift_labels.numel() == 0:\n            raise ValueError("sequence length must be > 1 for next-token language modeling")\n\n        loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))',
        (f"{PROPERTY_TESTS}/test_training_loss_engine_round35.py::test_lm_loss_uses_next_token_shift",),
    ),
    Mutation(
        "lm-nonfinite-loss-guard",
        "src/llm/training/tasks/lm_task.py",
        "        if not torch.isfinite(loss):",
        "        if not torch.isnan(loss):",
        (f"{PROPERTY_TESTS}/test_training_loss_engine_round35.py::test_lm_task_guards_every_nonfinite_loss",),
    ),
    Mutation(
        "distill-nonfinite-loss-guard",
        "src/llm/training/tasks/distill_task.py",
        "        if not torch.isfinite(loss):",
        "        if not torch.isnan(loss):",
        (f"{PROPERTY_TESTS}/test_training_loss_engine_round35.py::test_distill_task_guards_every_nonfinite_loss",),
    ),
    Mutation(
        "engine-empty-validation-skip",
        "src/llm/training/core/engine.py",
        '        num_batches = len(self.val_dataloader)\n        if num_batches == 0:\n            # An empty validation split is not an error — skip validation\n            # instead of dividing by zero below.\n            self.logger.warning("Validation dataloader is empty. Skipping validation.")\n            self._run_callbacks("on_validation_end", epoch=epoch, logs={"val_loss": None})\n            return None',
        "        num_batches = len(self.val_dataloader)",
        (
            f"{PROPERTY_TESTS}/test_training_loss_engine_round35.py::test_engine_empty_validation_skips_with_end_callback",
        ),
    ),
    Mutation(
        "engine-epoch-lr-after-scheduler",
        "src/llm/training/core/engine.py",
        "                    else:\n                        self.scheduler.step()\n\n                DistributedManager.barrier()",
        "                    else:\n                        self.scheduler.step()\n                    epoch_lr = self.scheduler.get_last_lr()[0]\n\n                DistributedManager.barrier()",
        (f"{PROPERTY_TESTS}/test_training_loss_engine_round35.py::test_epoch_lr_matches_lr_training_used",),
    ),
    Mutation(
        "ppo-custom-loop-max-steps",
        "src/llm/training/tasks/ppo_task.py",
        '                if max_steps > 0 and engine.global_step >= max_steps:\n                    if engine.rank == 0:\n                        engine.logger.info(f"Reached max_steps={max_steps}; stopping PPO training.")\n                    break',
        '                if False:\n                    if engine.rank == 0:\n                        engine.logger.info(f"Reached max_steps={max_steps}; stopping PPO training.")\n                    break',
        (f"{PROPERTY_TESTS}/test_training_loss_engine_round35.py::test_ppo_custom_loop_honors_max_steps",),
    ),
    # --- round 34: checkpoint retention, RoPE tensor start_pos, lm_eval
    # stop stripping and LMTask global padding ---
    Mutation(
        "checkpoint-retention-disk-scan",
        "src/llm/checkpoint/manager.py",
        "        keep = self.config.keep_last_n\n        by_epoch = _discover_epoch_snapshots(Path(self.config.checkpoint_dir))",
        "        keep = self.config.keep_last_n\n        by_epoch = {i + 1: Path(self.config.checkpoint_dir) for i in range(len(self.checkpoints_saved))}",
        (f"{PROPERTY_TESTS}/test_checkpoint_rope_eval_round34.py::test_checkpoint_keep_last_n_prunes_across_resume",),
    ),
    Mutation(
        "mha-rope-tensor-start-pos",
        "src/llm/core/attn/mha.py",
        "        if start_pos is None:\n            return None\n        if isinstance(start_pos, Tensor):",
        "        if start_pos is None:\n            return None\n        if start_pos == 0:\n            return None\n        if isinstance(start_pos, Tensor):",
        (f"{PROPERTY_TESTS}/test_checkpoint_rope_eval_round34.py::test_mha_rope_positions_accepts_tensor_start_pos",),
    ),
    Mutation(
        "lm-eval-token-id-stop-suffix",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "                return generated[: -len(stop_ids)]",
        "                return generated",
        (f"{PROPERTY_TESTS}/test_checkpoint_rope_eval_round34.py::test_lm_eval_strips_token_id_stop_suffix",),
    ),
    Mutation(
        "lm-eval-string-stop-strip",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "            results.append(self._strip_stop_strings(self.tokenizer.decode(generated), stops))",
        "            results.append(self.tokenizer.decode(generated))",
        (
            f"{PROPERTY_TESTS}/test_checkpoint_rope_eval_round34.py::test_lm_eval_strips_string_stop_and_eos_automatically",
        ),
    ),
    Mutation(
        "lm-task-global-max-padding",
        "src/llm/evaluation/eval_tasks/lm_task.py",
        "            lengths = [len(x) for x in batch]\n            max_len = global_max_len",
        "            lengths = [len(x) for x in batch]\n            max_len = max(lengths)",
        (f"{PROPERTY_TESTS}/test_checkpoint_rope_eval_round34.py::test_lm_task_predict_pads_to_global_max_length",),
    ),
    # --- round 33: PPO raw returns, EOS stop, context budget, raw log probs
    # and target_kl early stopping ---
    Mutation(
        "ppo-returns-raw-before-normalization",
        "src/llm/training/rlhf/rollout_buffer.py",
        "                sample.returns = advantages.clone() + values",
        "                sample.returns = None  # mutated: defer returns until after normalization",
        (f"{PROPERTY_TESTS}/test_rlhf_ppo_round33.py::test_ppo_returns_stay_raw_when_advantages_are_normalized",),
    ),
    Mutation(
        "ppo-rollout-eos-token-id",
        "src/llm/training/rlhf/ppo_trainer.py",
        '        eos_id = getattr(self.tokenizer, "eos_token_id", None)',
        '        eos_id = getattr(self.tokenizer, "eos_id", None)',
        (f"{PROPERTY_TESTS}/test_rlhf_ppo_round33.py::test_ppo_rollout_stops_at_eos_and_marks_not_truncated",),
    ),
    Mutation(
        "ppo-rollout-context-budget",
        "src/llm/training/rlhf/ppo_trainer.py",
        '                    capacity = int(model_max_seq_len) - int(prompt_ids.numel())\n                    if capacity <= 0:\n                        raise ValueError(\n                            f"prompt of {prompt_ids.numel()} tokens already reaches the "\n                            f"model\'s max_seq_len={model_max_seq_len}; there is no room "\n                            f"to generate a response. Shorten the prompt or raise "\n                            f"max_seq_len."\n                        )\n                    budget = min(budget, capacity)',
        '                    capacity = int(model_max_seq_len) - int(prompt_ids.numel())\n                    if capacity <= 0:\n                        raise ValueError("no room")\n                    budget = budget',
        (f"{PROPERTY_TESTS}/test_rlhf_ppo_round33.py::test_ppo_rollout_budget_capped_to_model_context",),
    ),
    Mutation(
        "ppo-raw-old-log-probs",
        "src/llm/training/rlhf/ppo_trainer.py",
        "                    log_prob = functional.log_softmax(next_token_logits, dim=-1)[next_token]",
        "                    log_prob = functional.log_softmax(next_token_logits / self.config.temperature, dim=-1)[next_token]",
        (f"{PROPERTY_TESTS}/test_rlhf_ppo_round33.py::test_ppo_old_log_probs_are_raw_policy_log_probs",),
    ),
    Mutation(
        "ppo-target-kl-all-epochs",
        "src/llm/training/rlhf/ppo_trainer.py",
        "        kl_breached = False\n        for _epoch in range(self.config.ppo_epochs):\n            if kl_breached:\n                break\n            for batch in self.buffer.get_batches(",
        "        kl_breached = False\n        for _epoch in range(self.config.ppo_epochs):\n            for batch in self.buffer.get_batches(",
        (f"{PROPERTY_TESTS}/test_rlhf_ppo_round33.py::test_ppo_target_kl_breach_stops_all_epochs",),
    ),
    # --- round 32: HFTokenizer vocab width, MLA norm ownership, synthetic
    # data num_samples guards, GPTQ calibration batches and lm_eval windows ---
    Mutation(
        "hf-tokenizer-vocab-size",
        "src/llm/tokenization/tokenizer.py",
        "        return len(self._tokenizer)",
        "        return self._tokenizer.vocab_size",
        (
            f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_hf_tokenizer_vocab_size_counts_added_tokens",
        ),
    ),
    Mutation(
        "mla-include-norm-residual",
        "src/llm/core/attn/mla.py",
        "        self.norm = nn.LayerNorm(hidden_size, eps=eps, **factory_kwargs) if include_norm_residual else None",
        "        self.norm = nn.LayerNorm(hidden_size, eps=eps, **factory_kwargs)",
        (f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_mla_plain_sublayer_never_owns_a_norm",),
    ),
    Mutation(
        "model-config-mla-rope-reject",
        "src/llm/models/config.py",
        '        if self.use_rope and self.attn_impl not in ("mha", "flash_attn"):',
        "        if False:",
        (
            f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_model_config_rejects_rope_for_mla_but_accepts_mha",
        ),
    ),
    Mutation(
        "synthetic-num-samples-guard",
        "src/llm/data/modules/synthetic.py",
        "        if num_samples < 1:",
        "        if False:",
        (
            f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_synthetic_and_rejection_data_modules_reject_nonpositive_num_samples",
        ),
    ),
    Mutation(
        "rejection-num-samples-guard",
        "src/llm/data/modules/rejection_sample.py",
        "        if batch < 1:",
        "        if False:",
        (
            f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_synthetic_and_rejection_data_modules_reject_nonpositive_num_samples",
        ),
    ),
    Mutation(
        "gptq-calibration-all-batches",
        "src/llm/quantization/gptq.py",
        "            for batch in calib_batches:\n                _ = model(batch.to(param_device))",
        "            for batch in calib_batches[:1]:\n                _ = model(batch.to(param_device))",
        (f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_gptq_calibration_forwards_every_batch",),
    ),
    Mutation(
        "lm-eval-overlong-continuation",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "            full = (ctx_ids + cont_ids)[-max_len:]\n            # ``full`` keeps the LAST ``max_len`` tokens, so when a request\n            # exceeds the window we may drop context, continuation, or both.\n            # ``ctx_len`` = how many of ``full``'s tokens are context; the\n            # continuation tokens actually present in the window are\n            # ``full[ctx_len:]`` (NOT the full ``cont_ids`` — those can\n            # extend past the window).\n            ctx_len = max(0, len(full) - len(cont_ids))\n\n            # Tokens are scored shift-by-one: the token at window position\n            # ``p`` is predicted by logit row ``p - 1``, which exists only\n            # for ``p >= 1``. The first scorable token is at position\n            # ``max(ctx_len, 1)`` of ``full``:\n            #   - ``ctx_len >= 1``: all continuation tokens are scorable,\n            #     their predictors are rows ``ctx_len - 1 ... len(full) - 2``;\n            #   - ``ctx_len == 0`` (continuation alone fills/exceeds the\n            #     window): ``full[0]`` is the first continuation token whose\n            #     predictor (at ``full[-1]``) was truncated away, so the\n            #     first continuation token is unscorable and we start at\n            #     ``full[1]`` (predictors rows ``0 ... len(full) - 2``).\n            first_scorable = max(ctx_len, 1)\n            scorable = full[first_scorable:]\n            if not scorable:\n                # No scorable continuation token in the window (a single-token\n                # window with no predicting logit).\n                results.append((0.0, False))\n                continue\n\n            start_row = first_scorable - 1\n            input_tensor = torch.tensor([full], dtype=torch.long, device=self.device)\n            model_out = self.model(input_tensor, use_cache=False)\n            logits = model_out[0] if isinstance(model_out, tuple) else model_out\n            relevant = logits[0, start_row : start_row + len(scorable), :]\n            log_probs = torch.log_softmax(relevant, dim=-1)\n            # Row ``start_row + i`` predicts ``full[first_scorable + i]``.\n            cont_tensor = torch.tensor(scorable, device=self.device, dtype=torch.long)\n            row_index = torch.arange(len(scorable), device=self.device)\n            target_log_probs = log_probs[row_index, cont_tensor]\n            sum_logprob = float(target_log_probs.sum().item())\n\n            # Greedy match: argmax at each continuation position\n            # equals the continuation token.\n            greedy_tokens = relevant.argmax(dim=-1)\n            is_greedy = bool(torch.equal(greedy_tokens, cont_tensor))",
        "            full = (ctx_ids + cont_ids)[-max_len:]\n            ctx_len = max(0, len(full) - len(cont_ids))\n            cont_len = len(cont_ids)\n\n            input_tensor = torch.tensor([full], dtype=torch.long, device=self.device)\n            model_out = self.model(input_tensor, use_cache=False)\n            logits = model_out[0] if isinstance(model_out, tuple) else model_out\n            # Log-probs at each continuation position: logits at\n            # ``ctx_len - 1 + i`` predicts ``full[ctx_len + i]``.\n            relevant = logits[0, max(0, ctx_len - 1) : ctx_len - 1 + cont_len, :]\n            log_probs = torch.log_softmax(relevant, dim=-1)\n            cont_tensor = torch.tensor(full[ctx_len:], device=self.device, dtype=torch.long)\n            target_log_probs = log_probs[torch.arange(cont_len, device=self.device), cont_tensor]\n            sum_logprob = float(target_log_probs.sum().item())\n\n            # Greedy match: argmax at each continuation position\n            # equals the continuation token.\n            greedy_tokens = relevant.argmax(dim=-1)\n            is_greedy = bool(torch.equal(greedy_tokens, cont_tensor))",
        (
            f"{PROPERTY_TESTS}/test_tokenizer_mla_data_eval_round32.py::test_lm_eval_loglikelihood_overlong_continuation_scores_within_window",
        ),
    ),
    # --- round 31: GGUF block interleave, relative offsets, arch key prefix,
    # generation metric empty references and SFT empty-response rows ---
    Mutation(
        "gguf-interleave-blocks",
        "src/llm/export/gguf/writer.py",
        '    data_per_block = data.size // scales.size\n    dtype = np.dtype([("d", "<f2"), ("qs", ("u1", data_per_block))])\n    rec = np.zeros(scales.shape[0], dtype=dtype)\n    rec["d"] = scales.astype(np.float16)\n    rec["qs"] = np.asarray(data, dtype=np.uint8).reshape(scales.shape[0], data_per_block)\n    return rec.tobytes()',
        '    return scales.astype("<f2").tobytes() + np.asarray(data, dtype=np.uint8).tobytes()',
        (
            f"{PROPERTY_TESTS}/test_gguf_metrics_sft_round31.py::test_gguf_q4_payload_interleaves_scale_before_block_data",
            f"{PROPERTY_TESTS}/test_gguf_metrics_sft_round31.py::test_gguf_q8_payload_interleaves_scale_before_block_data",
        ),
    ),
    Mutation(
        "gguf-relative-tensor-offsets",
        "src/llm/export/gguf/writer.py",
        "        offset = 0\n        entries: list[tuple[str, GGMLQuantizationType, tuple[int, ...], bytes, int]] = []\n        for name, ttype, shape, payload in self._tensors:\n            entries.append((name, ttype, shape, payload, offset))\n            offset += align_up(len(payload), self.alignment)",
        "        offset = data_start\n        entries: list[tuple[str, GGMLQuantizationType, tuple[int, ...], bytes, int]] = []\n        for name, ttype, shape, payload in self._tensors:\n            entries.append((name, ttype, shape, payload, offset))\n            offset += align_up(len(payload), self.alignment)",
        (f"{PROPERTY_TESTS}/test_gguf_metrics_sft_round31.py::test_gguf_writer_offsets_are_relative_to_data_section",),
    ),
    Mutation(
        "gguf-key-prefix-from-arch",
        "src/llm/export/gguf/loader.py",
        '    arch = str(metadata.get("general.architecture", "")).lower()\n    if not arch:\n        return ""\n    if f"{arch}.embedding_length" in metadata:\n        return arch\n    if "llama.embedding_length" in metadata:\n        return "llama"\n    return arch',
        '    return "llama"',
        (f"{PROPERTY_TESTS}/test_gguf_metrics_sft_round31.py::test_gguf_key_prefix_comes_from_general_architecture",),
    ),
    Mutation(
        "generation-metrics-empty-references",
        "src/llm/evaluation/metrics/generation.py",
        '        if not predictions or not references:\n            return {"bleu": 0.0}',
        '        if not predictions:\n            return {"bleu": 0.0}',
        (f"{PROPERTY_TESTS}/test_gguf_metrics_sft_round31.py::test_generation_metrics_empty_references_return_zero",),
    ),
    Mutation(
        "sft-empty-response-drop",
        "src/llm/data/datasets/sft.py",
        '                    if not _response_text.strip():\n                        logger.warning(\n                            "Skipping SFT row with an empty response: there is no supervised token to train on."\n                        )\n                        continue\n',
        "",
        (f"{PROPERTY_TESTS}/test_gguf_metrics_sft_round31.py::test_sft_dataset_drops_empty_response_rows",),
    ),
    # --- round 30: GGUF empty tensors, ASR codec bound, DPO overlong prompt,
    # PPO truncated GAE bootstrap and RoPE absolute position growth ---
    Mutation(
        "gguf-writer-empty-tensor-guard",
        "src/llm/export/gguf/writer.py",
        '        if arr.size == 0:\n            # An empty tensor is never a legitimate weight. In the quantized\n            # types it also crashed with a raw ``ZeroDivisionError``\n            # (``data_per_block = data.size // scales.size`` → ``0 // 0``)\n            # deep inside block serialization (GGUF deep-dive finding #3).\n            # Reject it up front so the export fails with a clear message.\n            raise ValueError(f"tensor {name!r}: empty tensors (0 elements) are not supported")\n',
        "",
        (f"{PROPERTY_TESTS}/test_gguf_asr_dpo_gae_rope_round30.py::test_gguf_writer_rejects_empty_tensors",),
    ),
    Mutation(
        "asr-codec-bound-n-mels-minus-one",
        "src/llm/multimodal/data.py",
        "        if self.asr_vocab >= self.audio_mels - 1:",
        "        if False:",
        (
            f"{PROPERTY_TESTS}/test_gguf_asr_dpo_gae_rope_round30.py::test_asr_codec_bound_rejects_vocab_at_or_above_n_mels_minus_one",
        ),
    ),
    Mutation(
        "dpo-overlong-prompt-drop",
        "src/llm/data/datasets/dpo.py",
        '                        prompt_ids = self.tokenizer.encode(item["prompt"])\n                        if len(prompt_ids) >= self.max_seq_len:\n                            logger.warning(\n                                "Skipping DPO item whose prompt alone reaches max_seq_len=%d: "\n                                "the completion is truncated away entirely and the preference "\n                                "signal is empty.",\n                                self.max_seq_len,\n                            )\n                            continue\n',
        '                        prompt_ids = self.tokenizer.encode(item["prompt"])\n',
        (f"{PROPERTY_TESTS}/test_gguf_asr_dpo_gae_rope_round30.py::test_dpo_dataset_drops_overlong_prompt_rows",),
    ),
    Mutation(
        "ppo-truncated-gae-bootstrap",
        "src/llm/training/rlhf/rollout_buffer.py",
        "                terminal = sample.terminal_value if sample.truncated else None\n                advantages = _gae_advantages(\n                    values,\n                    sample.rewards,\n                    terminal_value=terminal,",
        "                terminal = None\n                advantages = _gae_advantages(\n                    values,\n                    sample.rewards,\n                    terminal_value=terminal,",
        (
            f"{PROPERTY_TESTS}/test_gguf_asr_dpo_gae_rope_round30.py::test_ppo_gae_truncated_episode_bootstraps_from_terminal_value",
        ),
    ),
    Mutation(
        "rope-cache-absolute-position-growth",
        "src/llm/core/rope.py",
        "        cover_len = int(position_ids.max().item()) + 1 if position_ids is not None else seq_len\n        self._update_cos_sin_cache(max(cover_len, seq_len), q.device, q.dtype)",
        "        self._update_cos_sin_cache(max(seq_len, self.max_seq_len), q.device, q.dtype)",
        (
            f"{PROPERTY_TESTS}/test_gguf_asr_dpo_gae_rope_round30.py::test_rope_grows_for_absolute_position_ids_beyond_max_seq_len",
        ),
    ),
    # --- round 29: float32 sampling probs, sdpa non-bool masks, empty ASR
    # tokens, SimpleCharacterTokenizer EOS/BOS and BPE unk introspection ---
    Mutation(
        "sampling-probs-float32",
        "src/llm/generation/sampling.py",
        "    next_logits = logits.float() / temperature",
        "    next_logits = logits / temperature",
        (
            f"{PROPERTY_TESTS}/test_sampling_mask_tokenizers_round29.py::test_sampling_probs_widens_half_precision_logits",
        ),
    ),
    Mutation(
        "sdpa-float-mask-complex-path",
        "src/llm/core/attn/sdpa.py",
        "            elif attn_mask.dtype.is_floating_point:\n                # Float additive mask (0 = keep, -inf = mask out, Torch SDPA\n                # convention). It cannot be merged with the boolean\n                # ``full_mask`` via ``|`` — additive and boolean masks are\n                # different spaces. Convert the boolean part to an additive\n                # mask (0 / -inf) and sum them, so the caller's additive mask\n                # is NOT silently dropped on the window / causal+mask path\n                # .\n                bool_part = full_mask\n                # Normalize the float mask's shape to a key-additive layout\n                # ([B, 1, 1, S_k]) so it plays well with the rank-2\n                # causal/window ``full_mask``. reward_task / reward tests\n                # pass a plain ``[B, S]`` float mask.\n                float_mask = attn_mask\n                if float_mask.ndim == 2:\n                    float_mask = float_mask.unsqueeze(1).unsqueeze(1)\n                if bool_part is not None:\n                    additive_base = torch.where(\n                        bool_part,\n                        torch.tensor(float(\"-inf\"), device=query.device, dtype=float_mask.dtype),\n                        torch.zeros((), device=query.device, dtype=float_mask.dtype),\n                    )\n                    full_mask = additive_base + float_mask\n                else:\n                    full_mask = float_mask",
        "            elif attn_mask.dtype.is_floating_point:\n                pass",
        (
            f"{PROPERTY_TESTS}/test_sampling_mask_tokenizers_round29.py::test_sdpa_complex_path_honors_float_additive_mask",
        ),
    ),
    Mutation(
        "sdpa-long-mask-complex-path",
        "src/llm/core/attn/sdpa.py",
        "                mask_out = attn_mask == 0\n                if mask_out.ndim == 2:\n                    mask_out = mask_out.unsqueeze(1).unsqueeze(1)\n                elif mask_out.ndim == 3:\n                    mask_out = mask_out.unsqueeze(1)\n                full_mask = mask_out if full_mask is None else (full_mask | mask_out)",
        "                pass",
        (f"{PROPERTY_TESTS}/test_sampling_mask_tokenizers_round29.py::test_sdpa_complex_path_honors_long_01_mask",),
    ),
    Mutation(
        "asr-empty-tokens-value-error",
        "src/llm/multimodal/asr.py",
        '    if tokens.numel() == 0:\n        # Separate branch: the range message below calls .min()/.max(), which\n        # raise RuntimeError on an empty tensor. The guard fired but the\n        # diagnostic crashed, so the caller saw\n        # "min(): Expected reduction dim to be specified for input.numel() == 0"\n        # (a torch error about reduction dims) instead of the intended\n        # "tokens must be non-empty".\n        raise ValueError("tokens must be non-empty")\n',
        "",
        (
            f"{PROPERTY_TESTS}/test_sampling_mask_tokenizers_round29.py::test_tokens_to_spectrogram_empty_raises_value_error",
        ),
    ),
    Mutation(
        "simple-tokenizer-eos-bos-registration",
        "src/llm/tokenization/simple_tokenizer.py",
        '        self._bos_token_id: int | None = None\n        self._eos_token_id: int | None = None\n        for marker, attr in ((self.eos_char, "_eos_token_id"), (self.bos_char, "_bos_token_id")):\n            if marker in corpus and marker not in self.stoi:\n                special_id = self.vocab_size\n                self.stoi[marker] = special_id\n                self.itos[special_id] = marker\n                self.chars.append(marker)\n                self.vocab_size += 1\n                setattr(self, attr, special_id)',
        "        self._bos_token_id: int | None = None\n        self._eos_token_id: int | None = None",
        (
            f"{PROPERTY_TESTS}/test_sampling_mask_tokenizers_round29.py::test_simple_tokenizer_registers_declared_eos_bos",
        ),
    ),
    Mutation(
        "bpe-unk-token-id-property",
        "src/llm/tokenization/bpe_tokenizer.py",
        "    @property\n    def unk_token_id(self) -> int | None:",
        "    @property\n    def _hidden_unk_token_id(self) -> int | None:",
        (
            f"{PROPERTY_TESTS}/test_sampling_mask_tokenizers_round29.py::test_bpe_unk_token_id_exposes_pad_alias_only_when_pad_missing",
        ),
    ),
    # --- round 28: TransformerBlock shared norm instance, BPE pad fallback,
    # prefix-shifted causal sdpa, rank-4 bool mask merge and absolute window ---
    Mutation(
        "transformer-block-shared-norm-instance",
        "src/llm/core/transformer_block.py",
        '        if isinstance(norm_type, nn.Module):\n            raise TypeError(\n                "norm_type must be a factory callable (e.g. from NORM_REGISTRY), "\n                "not an already-constructed nn.Module. Pass norm_impl=\'rms_norm\' "\n                "or \'layer_norm\' to DecoderModel instead of pre-constructed norm modules."\n            )\n        if not callable(norm_type):\n            raise TypeError(f"norm_type must be a callable factory, got {type(norm_type).__name__}.")\n        self.norm1 = norm_type(hidden_size, eps=norm_eps, **factory_kwargs)\n        self.norm2 = norm_type(hidden_size, eps=norm_eps, **factory_kwargs)',
        "        self.norm1 = norm_type\n        self.norm2 = norm_type",
        (
            f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_transformer_block_factory_norms_never_share_parameters",
            f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_transformer_block_rejects_a_preconstructed_norm_instance",
        ),
    ),
    Mutation(
        "bpe-pad-token-fallback",
        "src/llm/tokenization/bpe_tokenizer.py",
        '        pad_id = self.tokenizer.token_to_id("[PAD]")\n        if pad_id is not None:\n            return pad_id\n        unk_id = self.unk_token_id\n        # falling back to the UNK id aliases pad == unk. Make the\n        # aliasing explicit (see :attr:`unk_token_id`) so consumers masking\n        # pad logits do not silently also suppress OOV/UNK tokens.\n        return unk_id if unk_id is not None else 0',
        '        return self.tokenizer.token_to_id("[PAD]")',
        (
            f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_bpe_pad_token_id_is_never_none_when_pad_missing",
            f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_bpe_pad_token_id_prefers_explicit_pad_then_unk_then_zero",
        ),
    ),
    Mutation(
        "sdpa-prefix-causal-diagonal",
        "src/llm/core/attn/sdpa.py",
        "            full_mask = torch.triu(\n                torch.ones((seq_len_q, seq_len_k), device=device, dtype=torch.bool),\n                diagonal=1 + prefix_len,\n            )",
        "            full_mask = torch.triu(\n                torch.ones((seq_len_q, seq_len_k), device=device, dtype=torch.bool),\n                diagonal=1,\n            )",
        (
            f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_sdpa_causal_prefix_shift_keeps_real_context_visible",
        ),
    ),
    Mutation(
        "sdpa-rank4-mask-lift",
        "src/llm/core/attn/sdpa.py",
        "                bool_mask = attn_mask\n                if bool_mask.ndim == 2:\n                    is_attention_plane = query.dim() == 4 and bool_mask.shape == (\n                        query.size(-2),\n                        key.size(-2),\n                    )\n                    if not is_attention_plane:\n                        bool_mask = bool_mask.unsqueeze(1).unsqueeze(1)\n                full_mask = bool_mask if full_mask is None else (full_mask | bool_mask)",
        "                full_mask = attn_mask if full_mask is None else (full_mask | attn_mask)",
        (f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_sdpa_causal_merges_per_sample_bool_mask",),
    ),
    Mutation(
        "sdpa-window-absolute-query",
        "src/llm/core/attn/sdpa.py",
        "            row_offset = max(0, seq_len_k - seq_len_q)\n            row_idx = (torch.arange(seq_len_q, device=device) + row_offset).unsqueeze(1)",
        "            row_idx = torch.arange(seq_len_q, device=device).unsqueeze(1)",
        (
            f"{PROPERTY_TESTS}/test_attn_mask_rope_bpe_round28.py::test_sdpa_sliding_window_decode_uses_absolute_query_position",
        ),
    ),
    # --- round 27: sampling validation (top_k / top_p / repetition_penalty),
    # GPTQ/AWQ odd 4-bit weight guards and MLA latent causal flag ---
    Mutation(
        "sampling-top-k-positive",
        "src/llm/generation/sampling.py",
        '    if top_k is not None and top_k < 1:\n        raise ValueError(f"top_k must be >= 1 when set, got {top_k!r}")',
        '    if False:\n        raise ValueError(f"top_k must be >= 1 when set, got {top_k!r}")',
        (f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nonpositive_top_k",),
    ),
    Mutation(
        "sampling-repetition-guard-order",
        "src/llm/generation/sampling.py",
        '    if repetition_penalty <= 0:\n        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty!r}")\n    if repetition_penalty == 1.0 or not token_ids:\n        return logits',
        '    if repetition_penalty == 1.0 or not token_ids:\n        return logits\n    if repetition_penalty <= 0:\n        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty!r}")',
        (
            f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_apply_repetition_penalty_rejects_nonpositive_even_with_empty_history",
        ),
    ),
    Mutation(
        "sampling-top-p-positive",
        "src/llm/generation/sampling.py",
        '    if top_p is not None and top_p <= 0:\n        raise ValueError(f"top_p must be > 0 when set (1.0 or None disables nucleus filtering), got {top_p!r}")',
        '    if False:\n        raise ValueError(f"top_p must be > 0 when set (1.0 or None disables nucleus filtering), got {top_p!r}")',
        (f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nonpositive_top_p",),
    ),
    Mutation(
        "sampling-top-p-nan",
        "src/llm/generation/sampling.py",
        '    if top_p is not None and math.isnan(top_p):\n        # NaN is neither <= 0 nor inside (0, 1), so it passed the check below AND\n        # the `0.0 < top_p < 1.0` filter condition -- the nucleus filter was\n        # silently skipped and the draw came from the untruncated distribution.\n        # Measured: top_p=nan leaves all 100 of 100 tokens reachable, identical to\n        # top_p=1.0, so the caller believes nucleus sampling is on when it is not.\n        raise ValueError(f"top_p must be a number, got {top_p!r}")',
        "",
        (f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nan_top_p",),
    ),
    Mutation(
        "gptq-awq-odd-4bit-guard",
        "src/llm/quantization/gptq.py",
        "        if self.config.bits == 4 and (self.out_features * self.in_features) % 2 != 0:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_gptq_and_awq_reject_odd_4bit_weight_counts",),
    ),
    Mutation(
        "awq-odd-4bit-guard",
        "src/llm/quantization/awq.py",
        "    if bits == 4 and (out_f * in_f) % 2 != 0:",
        "    if False:",
        (f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_gptq_and_awq_reject_odd_4bit_weight_counts",),
    ),
    Mutation(
        "mla-latent-causal-ignored",
        "src/llm/core/attn/mla.py",
        "            dropout_p=self.dropout_p if self.training else 0.0,\n            is_causal=False,\n            scale=self.scale,",
        "            dropout_p=self.dropout_p if self.training else 0.0,\n            is_causal=is_causal,\n            scale=self.scale,",
        (f"{PROPERTY_TESTS}/test_sampling_mla_quant_round27.py::test_mla_latent_attention_ignores_is_causal_flag",),
    ),
    # --- round 26: PPO prompt_len, MLA half precision, paged causal overlay,
    # GradScaler skipped steps and max_steps hard cap ---
    Mutation(
        "ppo-prompt-len-excludes-padding",
        "src/llm/training/rlhf/ppo_trainer.py",
        "                prompt_len = int(attention_mask[i].sum().long()) - resp_len\n                positions = prompt_len - 1 + torch.arange(resp_len, device=all_values.device)",
        "                prompt_len = (1 - response_mask[i]).sum().long()\n                positions = prompt_len - 1 + torch.arange(resp_len, device=all_values.device)",
        (f"{PROPERTY_TESTS}/test_mla_paged_ppo_engine_round26.py::test_ppo_prompt_len_excludes_trailing_padding",),
    ),
    Mutation(
        "mla-latent-weights-dtype",
        "src/llm/core/attn/mla.py",
        "            torch.ones(batch_size, 1, self.num_latents, device=latent_output.device, dtype=latent_output.dtype)",
        "            torch.ones(batch_size, 1, self.num_latents, device=latent_output.device)",
        (f"{PROPERTY_TESTS}/test_mla_paged_ppo_engine_round26.py::test_mla_forward_supports_half_precision",),
    ),
    Mutation(
        "paged-causal-only-prefill-rows",
        "src/llm/core/paged_attention/attention.py",
        "        if query_lens is not None:\n            causal = causal & (query_lens.to(q.device).reshape(-1, 1, 1, 1) > 1)\n        attention_mask = attention_mask | causal",
        "        attention_mask = attention_mask | causal",
        (
            f"{PROPERTY_TESTS}/test_mla_paged_ppo_engine_round26.py::test_paged_attention_decode_row_is_not_causally_clamped",
        ),
    ),
    Mutation(
        "gradscaler-skip-does-not-step",
        "src/llm/training/core/engine.py",
        '                if not step_skipped:\n                    # Fire ``on_optimizer_step`` BEFORE zero_grad so\n                    # gradient-reading observers (AdaLoRA EMA tracker) get\n                    # the real gradients, not the post-zero zeros.\n                    self._run_callbacks("on_optimizer_step", epoch=epoch, batch_idx=batch_idx)\n                self.optimizer.zero_grad(set_to_none=True)\n                if not step_skipped:\n                    self.global_step += 1',
        '                self._run_callbacks("on_optimizer_step", epoch=epoch, batch_idx=batch_idx)\n                self.optimizer.zero_grad(set_to_none=True)\n                self.global_step += 1',
        (
            f"{PROPERTY_TESTS}/test_mla_paged_ppo_engine_round26.py::test_gradscaler_skipped_step_does_not_advance_engine_step",
        ),
    ),
    Mutation(
        "engine-max-steps-hard-cap",
        "src/llm/training/core/engine.py",
        "            if max_steps > 0 and self.global_step >= max_steps:",
        "            if False:",
        (f"{PROPERTY_TESTS}/test_mla_paged_ppo_engine_round26.py::test_engine_max_steps_is_a_hard_cap",),
    ),
    # --- round 25: PPO masked loss/KL, FP8 dead-branch guard, PTQ dtype
    # safety, rolling loglikelihood final token and earliest stop strip ---
    Mutation(
        "ppo-policy-loss-masked-mean",
        "src/llm/training/rlhf/ppo_trainer.py",
        "        policy_loss = (torch.max(policy_loss_1, policy_loss_2) * response_window_mask).sum() / (\n            response_window_mask.sum().clamp(min=1)\n        )",
        "        policy_loss = torch.max(policy_loss_1, policy_loss_2).mean()",
        (f"{PROPERTY_TESTS}/test_ppo_quant_eval_round25.py::test_ppo_loss_is_normalized_over_real_response_tokens",),
    ),
    Mutation(
        "ppo-approx-kl-masked-mean",
        "src/llm/training/rlhf/ppo_trainer.py",
        "            real_tokens = response_window_mask.sum().clamp(min=1)\n            approx_kl = ((ratio - 1) - ratio.log()).mul(response_window_mask).sum() / real_tokens\n            ratio_mean = (ratio * response_window_mask).sum() / real_tokens",
        "            approx_kl = ((ratio - 1) - ratio.log()).mean()\n            ratio_mean = ratio.mean()",
        (f"{PROPERTY_TESTS}/test_ppo_quant_eval_round25.py::test_ppo_approx_kl_is_a_masked_mean",),
    ),
    Mutation(
        "fp8-static-dead-branch-guard",
        "src/llm/quantization/fp8.py",
        '        if eff.activation == "static" and name in static_names and name not in fired:',
        "        if False:",
        (f"{PROPERTY_TESTS}/test_ppo_quant_eval_round25.py::test_fp8_static_calibration_refuses_a_dead_branch",),
    ),
    Mutation(
        "ptq-quantized-linear-dtype-safe",
        "src/llm/quantization/ptq.py",
        "        out = nn.functional.linear(\n            x.to(torch.float32),\n            weight,\n            self.bias.to(torch.float32) if self.bias is not None else self.bias,\n        )\n        return out.to(dtype)",
        "        out = nn.functional.linear(x, weight, self.bias)\n        return out",
        (f"{PROPERTY_TESTS}/test_ppo_quant_eval_round25.py::test_quantized_linear_forward_is_dtype_safe_after_cast",),
    ),
    Mutation(
        "lm-eval-rolling-final-token",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "                if end >= len(ids):\n                    break",
        "                if end >= len(ids) - 1:\n                    break",
        (f"{PROPERTY_TESTS}/test_ppo_quant_eval_round25.py::test_rolling_loglikelihood_scores_the_final_token",),
    ),
    Mutation(
        "lm-eval-strip-earliest-stop",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "        indices = [text.find(s) for s in stops if isinstance(s, str) and s]\n        occurrences = [i for i in indices if i != -1]\n        if not occurrences:\n            return text\n        return text[: min(occurrences)]",
        "        for stop in stops:\n            if isinstance(stop, str) and stop:\n                idx = text.find(stop)\n                if idx != -1:\n                    return text[:idx]\n        return text",
        (f"{PROPERTY_TESTS}/test_ppo_quant_eval_round25.py::test_strip_stop_strings_cuts_at_the_earliest_occurrence",),
    ),
    # --- round 24: GPTQ/AWQ group-size and sym=False configs, PPO reward
    # normalization, accumulation tail rescale and GPTQ per-row group scales ---
    Mutation(
        "gptq-group-size-divides",
        "src/llm/quantization/gptq.py",
        "        gs = min(self.config.group_size, self.in_features)\n        if self.config.group_size != -1 and self.in_features % gs != 0:",
        "        gs = min(self.config.group_size, self.in_features)\n        if False:",
        (
            f"{PROPERTY_TESTS}/test_gptq_ppo_accum_round24.py::test_gptq_rejects_a_group_size_that_does_not_divide_in_features",
        ),
    ),
    Mutation(
        "gptq-config-sym-false-construction",
        "src/llm/quantization/gptq.py",
        '        if not self.sym:\n            raise NotImplementedError(\n                "Asymmetric GPTQ (sym=False) is not implemented: the quantizer and the "\n                "quantized layer only support symmetric group quantization. Use sym=True."\n            )',
        '        if False:\n            raise NotImplementedError("Asymmetric GPTQ")',
        (
            f"{PROPERTY_TESTS}/test_gptq_ppo_accum_round24.py::test_gptq_and_awq_configs_reject_asymmetric_at_construction",
        ),
    ),
    Mutation(
        "awq-group-size-divides",
        "src/llm/quantization/awq.py",
        "        gs = min(self.config.group_size, self.in_features)\n        if self.config.group_size != -1 and self.in_features % gs != 0:",
        "        gs = min(self.config.group_size, self.in_features)\n        if False:",
        (
            f"{PROPERTY_TESTS}/test_gptq_ppo_accum_round24.py::test_awq_rejects_a_group_size_that_does_not_divide_in_features",
        ),
    ),
    Mutation(
        "ppo-reward-normalization-population-std",
        "src/llm/training/rlhf/ppo_trainer.py",
        "            normalized = (stacked - stacked.mean()) / stacked.std(unbiased=False).clamp(min=1e-6)",
        "            normalized = (stacked - stacked.mean()) / stacked.std().clamp(min=1e-6)",
        (
            f"{PROPERTY_TESTS}/test_gptq_ppo_accum_round24.py::test_ppo_reward_normalization_is_finite_for_a_single_reward",
        ),
    ),
    Mutation(
        "accum-tail-window-rescale",
        "src/llm/training/core/engine.py",
        "                if accum_counter != accum_steps:\n                    # Partial final window (epoch tail): every loss was scaled\n                    # by 1/accum_steps, so this step only accumulated\n                    # `accum_counter/accum_steps` of a global batch. Re-scale\n                    # the gradient to full-batch-average magnitude so the\n                    # effective learning rate does not silently drop on\n                    # partial windows.\n                    _scale = accum_steps / accum_counter\n                    for _param in self.model.parameters():\n                        if _param.grad is not None:\n                            _param.grad.mul_(_scale)",
        "                if False:\n                    _scale = accum_steps / accum_counter\n                    for _param in self.model.parameters():\n                        if _param.grad is not None:\n                            _param.grad.mul_(_scale)",
        (f"{PROPERTY_TESTS}/test_gptq_ppo_accum_round24.py::test_partial_tail_gradient_is_rescaled_to_full_window",),
    ),
    Mutation(
        "gptq-group-scale-per-row",
        "src/llm/quantization/gptq.py",
        "                        cached_scale = (w_group.abs().max(dim=1)[0] / qmax).clamp(min=1e-8)  # [out_f]",
        "                        cached_scale = (w_group.abs().max() / qmax).clamp(min=1e-8)",
        (f"{PROPERTY_TESTS}/test_gptq_ppo_accum_round24.py::test_gptq_group_quantization_uses_per_row_scales",),
    ),
    # --- round 23: PPO objective/loop bounds, simple-PTQ bits and GPTQ
    # asymmetric forward / act-order scales ---
    Mutation(
        "ppo-clip-epsilon-positive",
        "src/llm/training/core/config.py",
        "    clip_epsilon: float = Field(\n        0.2,\n        gt=0,\n        allow_inf_nan=False,",
        "    clip_epsilon: float = Field(\n        0.2,",
        (f"{PROPERTY_TESTS}/test_ppo_weights_ptq_gptq_round23.py::test_ppo_clip_epsilon_must_be_positive_and_finite",),
    ),
    Mutation(
        "ppo-objective-weights-nonnegative",
        "src/llm/training/core/config.py",
        "    kl_coef: float = Field(\n        0.1,\n        ge=0,\n        allow_inf_nan=False,",
        "    kl_coef: float = Field(\n        0.1,",
        (
            f"{PROPERTY_TESTS}/test_ppo_weights_ptq_gptq_round23.py::test_ppo_objective_weights_must_be_non_negative_and_finite",
        ),
    ),
    Mutation(
        "ppo-target-kl-positive",
        "src/llm/training/core/config.py",
        "    target_kl: float | None = Field(\n        None,\n        gt=0,\n        allow_inf_nan=False,",
        "    target_kl: float | None = Field(\n        None,",
        (f"{PROPERTY_TESTS}/test_ppo_weights_ptq_gptq_round23.py::test_ppo_target_kl_must_be_positive_and_finite",),
    ),
    Mutation(
        "ptq-bits8-only",
        "src/llm/quantization/ptq.py",
        '        if config.bits != 8:\n            # The simple-PTQ layer stores weights in an int8 buffer. A\n            # ``bits=4`` config quantized to a 4-bit *range* but persisted\n            # them as full int8 values — no packing, no memory saving, while\n            # still advertising a 4-bit model. Real 4-bit\n            # packing lives in the GPTQ/AWQ layers; fail fast instead of\n            # silently storing 8-bit weights behind a 4-bit claim.\n            raise NotImplementedError(\n                f"Simple-PTQ only supports bits=8 (got bits={config.bits}). "\n                "4-bit simple-PTQ would store the 4-bit grid as int8 with no "\n                "memory saving; use the GPTQ or AWQ path "\n                "(llm.quantization.gptq / llm.quantization.awq) for packed 4-bit."\n            )',
        '        if False:\n            raise NotImplementedError("Simple-PTQ only supports bits=8")',
        (f"{PROPERTY_TESTS}/test_ppo_weights_ptq_gptq_round23.py::test_simple_ptq_rejects_a_non_8_bit_config",),
    ),
    Mutation(
        "gptq-forward-rejects-asymmetric",
        "src/llm/quantization/_gptq_layer.py",
        '        if not self.sym:\n            raise NotImplementedError("Asymmetric GPTQ forward is not yet implemented. Construct with sym=True.")',
        '        if False:\n            raise NotImplementedError("Asymmetric GPTQ forward is not yet implemented. Construct with sym=True.")',
        (f"{PROPERTY_TESTS}/test_ppo_weights_ptq_gptq_round23.py::test_gptq_layer_forward_rejects_asymmetric",),
    ),
    Mutation(
        "gptq-act-order-scales-aligned",
        "src/llm/quantization/gptq.py",
        "                scales = scales[:, invperm // gs]  # [out_f, in_f] per-column",
        "                pass",
        (f"{PROPERTY_TESTS}/test_ppo_weights_ptq_gptq_round23.py::test_gptq_act_order_scales_reconstruct_weights",),
    ),
    # --- round 22: ALiBi slopes, causal prefill derivation, PPO GAE bounds and
    # empty eval corpus ---
    Mutation(
        "alibi-extra-head-slopes",
        "src/llm/core/alibi.py",
        "        extra_powers = torch.arange(1, 2 * num_remaining, 2)",
        "        extra_powers = torch.arange(1, num_remaining + 1)",
        (
            f"{PROPERTY_TESTS}/test_alibi_attn_ppo_eval_round22.py::test_alibi_non_power_of_two_slopes_match_the_reference",
        ),
    ),
    Mutation(
        "mha-prefill-has-past-derived",
        "src/llm/core/attn/mha.py",
        "                has_past = bool((start_pos.min() > 0).item()) if isinstance(start_pos, Tensor) else int(start_pos) > 0\n                k, v = kv_cache.update_at_indices(batch_indices, k, v, start_pos)",
        "                has_past = True\n                k, v = kv_cache.update_at_indices(batch_indices, k, v, start_pos)",
        (f"{PROPERTY_TESTS}/test_alibi_attn_ppo_eval_round22.py::test_batch_indices_prefill_is_causal",),
    ),
    Mutation(
        "flash-prefill-has-past-derived",
        "src/llm/core/attn/flash_attn.py",
        "                k, v = kv_cache.update_at_indices(batch_indices, k, v, start_pos)\n                has_past = bool((start_pos.min() > 0).item()) if isinstance(start_pos, Tensor) else int(start_pos) > 0",
        "                k, v = kv_cache.update_at_indices(batch_indices, k, v, start_pos)\n                has_past = True",
        (
            f"{PROPERTY_TESTS}/test_alibi_attn_ppo_eval_round22.py::test_attention_backends_derive_has_past_from_start_pos",
        ),
    ),
    Mutation(
        "ppo-gae-bounds",
        "src/llm/training/core/config.py",
        "    gae_lambda: float = Field(\n        0.95,\n        ge=0,\n        le=1,\n        allow_inf_nan=False,",
        "    gae_lambda: float = Field(\n        0.95,",
        (f"{PROPERTY_TESTS}/test_alibi_attn_ppo_eval_round22.py::test_ppo_gamma_and_gae_lambda_are_bounded",),
    ),
    Mutation(
        "lm-task-empty-predict",
        "src/llm/evaluation/eval_tasks/lm_task.py",
        "        if not results:\n            # Empty eval set (e.g. an empty corpus file): return an\n            # empty 3-D prediction instead of crashing on\n            # ``torch.cat([])``. The metric layer already reports ``inf``\n            # for a zero-size batch (perplexity is undefined), so an\n            # appropriately-shaped empty tensor keeps the whole\n            # evaluation pipeline (run() + evaluate()) alive.\n            return torch.empty(0, 0, 0)",
        "        if False:\n            return torch.empty(0, 0, 0)",
        (
            f"{PROPERTY_TESTS}/test_alibi_attn_ppo_eval_round22.py::test_lm_task_empty_corpus_predicts_empty_and_reports_inf",
        ),
    ),
    # --- round 21: dedup survivor skip/scope, PromptDataset non-dict rows, SFT
    # empty responses and LMTask context clamping ---
    Mutation(
        "dedup-inmemory-skip-survivors",
        "src/llm/data/sources.py",
        "            seen.add(digest)\n            if skipped < skip:\n                skipped += 1\n                continue\n            yield text",
        "            seen.add(digest)\n            yield text",
        (f"{PROPERTY_TESTS}/test_dedup_datasets_eval_round21.py::test_dedup_in_memory_skip_counts_survivors",),
    ),
    Mutation(
        "dedup-seen-scope-per-pass",
        "src/llm/data/sources.py",
        "        seen = set(self._persisted)\n        skipped = 0\n        for text in self.inner.iter_texts():",
        "        seen = self._persisted\n        skipped = 0\n        for text in self.inner.iter_texts():",
        (f"{PROPERTY_TESTS}/test_dedup_datasets_eval_round21.py::test_dedup_seen_set_is_scoped_per_pass",),
    ),
    Mutation(
        "prompt-dataset-skip-non-dict",
        "src/llm/data/datasets/prompt.py",
        '                    if not isinstance(item, dict):\n                        # A scalar JSON row (bare string/number) would reach\n                        # ``item.get`` and die with a raw AttributeError\n                        # mid-setup. Skip it with context.\n                        logger.warning("Skipping prompt row that is not a JSON object: %r", item)\n                        skipped += 1\n                        continue',
        "                    if False:\n                        continue",
        (f"{PROPERTY_TESTS}/test_dedup_datasets_eval_round21.py::test_prompt_dataset_skips_non_dict_scalar_rows",),
    ),
    Mutation(
        "sft-drop-empty-response-at-load",
        "src/llm/data/datasets/sft.py",
        '                    if not _response_text.strip():\n                        logger.warning(\n                            "Skipping SFT row with an empty response: there is no supervised token to train on."\n                        )\n                        continue',
        "                    if False:\n                        continue",
        (f"{PROPERTY_TESTS}/test_dedup_datasets_eval_round21.py::test_sft_empty_response_rows_are_dropped_at_load",),
    ),
    Mutation(
        "lm-task-predict-context-clamp",
        "src/llm/evaluation/eval_tasks/lm_task.py",
        '        model_capacity = getattr(model, "max_seq_len", None)\n        if model_capacity is not None:\n            global_max_len = min(global_max_len, int(model_capacity))\n            # Truncate sequences longer than the model can attend to (rather\n            # than letting them overrun the table): the tail beyond capacity\n            # simply cannot be scored by this model.\n            inputs = [x[:global_max_len] for x in inputs]',
        '        model_capacity = getattr(model, "max_seq_len", None)\n        if False:\n            global_max_len = min(global_max_len, int(model_capacity))',
        (f"{PROPERTY_TESTS}/test_dedup_datasets_eval_round21.py::test_lm_task_predict_clamps_to_model_capacity",),
    ),
    # --- round 20: missing config path, TextDataset padding labels, newline
    # fallback, perplexity empty split and empty-source warning ---
    Mutation(
        "config-from-yaml-missing-raises",
        "src/llm/training/core/config.py",
        """        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"config file not found: {path!s}. Check the --config-path value "
                "(`uv run llm train --help`) — a missing path cannot silently "
                "fall back to defaults."
            )""",
        """        path = Path(path)
        if not path.exists():
            return cls()""",
        (f"{PROPERTY_TESTS}/test_config_data_eval_round20.py::test_config_from_yaml_missing_path_raises",),
    ),
    Mutation(
        "text-dataset-padding-label-mask",
        "src/llm/data/datasets/text.py",
        "        if num_padding_tokens > 0:\n            labels_tensor[len(token_ids) :] = -100",
        "        if False:\n            labels_tensor[len(token_ids) :] = -100",
        (f"{PROPERTY_TESTS}/test_config_data_eval_round20.py::test_text_dataset_pads_labels_with_minus_100",),
    ),
    Mutation(
        "text-dataset-fallback-newlines",
        "src/llm/data/datasets/text.py",
        '            try:\n                newline_ids = self.tokenizer.encode("\\n")\n            except _UNDECODABLE_ERRORS:\n                newline_ids = []',
        "            newline_ids = []",
        (f"{PROPERTY_TESTS}/test_config_data_eval_round20.py::test_undecodable_fallback_keeps_newline_tokens",),
    ),
    Mutation(
        "perplexity-empty-list-inf",
        "src/llm/evaluation/metrics/perplexity.py",
        '        if not isinstance(predictions, torch.Tensor):\n            if isinstance(predictions, list) and not predictions:\n                # Empty eval split: ``LMTask.predict`` returns a zero-size\n                # tensor, but a task whose ``predict`` returns raw rows (or a\n                # caller passing ``[]``) reaches here with a plain list.\n                # Perplexity is undefined, so report the documented ``inf`` —\n                # the same answer the zero-size tensor path gives.\n                return {"perplexity": float("inf")}\n            raise TypeError(',
        '        if not isinstance(predictions, torch.Tensor):\n            if False:\n                return {"perplexity": float("inf")}\n            raise TypeError(',
        (
            f"{PROPERTY_TESTS}/test_config_data_eval_round20.py::test_perplexity_empty_list_returns_inf_and_non_tensor_raises",
        ),
    ),
    Mutation(
        "empty-local-source-warns",
        "src/llm/data/sources.py",
        '            logger.warning(\n                "Text source %s yielded 0 non-blank lines: the dataset will produce no "\n                "rows and training/evaluation over it does nothing. Check the "\n                "data.dataset_path value and whether the corpus downloaded correctly.",\n                self.file_path,\n            )',
        "            pass",
        (f"{PROPERTY_TESTS}/test_config_data_eval_round20.py::test_local_source_warns_only_when_no_non_blank_lines",),
    ),
    # --- round 19: SmoothQuant fp16 scale floor, PTQ empty-model refusal,
    # KV-cache capability message, data_source registry and empty-corpus warning ---
    Mutation(
        "smoothquant-act-scale-fp16-floor",
        "src/llm/quantization/smooth.py",
        "    return max(scale, _ACT_SCALE_FLOOR)",
        "    return max(scale, 1e-8)",
        (f"{PROPERTY_TESTS}/test_config_quant_data_round19.py::test_smoothquant_dead_layer_scale_survives_fp16",),
    ),
    Mutation(
        "ptq-empty-model-refusal",
        "src/llm/quantization/ptq.py",
        '    if not replacements:\n        # Every sibling method (gptq / awq / smooth / fp8) refuses a model with\n        # no ``nn.Linear``; this one logged "Quantized 0 linear layers" and\n        # returned an unquantized COPY, so a caller who forgot a Linear (or\n        # passed an already-quantized model) got a silent no-op that only\n        # showed up as an unchanged file size. Same message as the siblings.\n        raise ValueError("model has no nn.Linear modules; nothing to quantize.")',
        '    if False:\n        raise ValueError("model has no nn.Linear modules; nothing to quantize.")',
        (f"{PROPERTY_TESTS}/test_config_quant_data_round19.py::test_simple_ptq_rejects_a_model_without_linear",),
    ),
    Mutation(
        "kv-cache-error-derived-list",
        "src/llm/models/config.py",
        """            kv_capable = sorted(name for name, supports in ATTENTION_KV_CACHE_CAPABILITY.items() if supports)
            raise ValueError(
                f"attn_impl='{self.attn_impl}' does not support KV cache "
                f"(capability=False). Set model.use_kv_cache=False or switch "
                f"to an attention impl that supports KV cache "
                f"(currently: {', '.join(kv_capable)})."
            )""",
        """            raise ValueError(
                f"attn_impl='{self.attn_impl}' does not support KV cache "
                f"(capability=False). Set model.use_kv_cache=False or switch "
                f"to an attention impl that supports KV cache (currently: mha)."
            )""",
        (f"{PROPERTY_TESTS}/test_config_quant_data_round19.py::test_kv_cache_error_lists_every_capable_impl",),
    ),
    Mutation(
        "data-source-registry-validator",
        "src/llm/training/core/config.py",
        '        if value in {"local", "hf", "dedup_local", "dedup_hf"}:\n            return value\n        from llm.data.sources import SOURCE_REGISTRY, ensure_sources_registered\n\n        ensure_sources_registered()\n        if value not in SOURCE_REGISTRY:\n            raise ValueError(f"unknown data_source {value!r}; known sources: {SOURCE_REGISTRY.names()}")\n        return value',
        '        if value not in {"local", "hf", "dedup_local", "dedup_hf"}:\n            raise ValueError(f"unknown data_source {value!r}; known sources: []")\n        return value',
        (f"{PROPERTY_TESTS}/test_config_quant_data_round19.py::test_data_source_accepts_a_registered_plugin_name",),
    ),
    Mutation(
        "empty-corpus-warns",
        "src/llm/data/datasets/text.py",
        '            logger.warning(\n                "Text file %s is empty: the dataset will contain 0 sequences, so "\n                "training/evaluation over it does nothing. Check the --dataset-path "\n                "value and whether the corpus downloaded correctly.",\n                self.file_path,\n            )\n',
        "",
        (f"{PROPERTY_TESTS}/test_config_quant_data_round19.py::test_empty_corpus_warns_and_yields_no_sequences",),
    ),
    # --- round 18: sampling temperature, out-of-vocab penalties, streaming
    # overlap and PPO learning-rate / sampling knobs ---
    Mutation(
        "sampling-temperature-nonpositive",
        "src/llm/generation/sampling.py",
        '    if temperature <= 0:\n        raise ValueError(f"temperature must be > 0, got {temperature!r}")\n',
        '    if False:\n        raise ValueError(f"temperature must be > 0, got {temperature!r}")\n',
        (f"{PROPERTY_TESTS}/test_sampling_streaming_ppo_round18.py::test_negative_sampling_temperature_is_refused",),
    ),
    Mutation(
        "repetition-penalty-valid-ids",
        "src/llm/generation/sampling.py",
        "    valid_ids = [tid for tid in token_ids if 0 <= tid < vocab_size]\n    if not valid_ids:\n        return logits",
        "    valid_ids = list(token_ids)\n    if not valid_ids:\n        return logits",
        (f"{PROPERTY_TESTS}/test_sampling_streaming_ppo_round18.py::test_repetition_penalty_drops_out_of_vocab_ids",),
    ),
    Mutation(
        "streaming-overlap-nonnegative",
        "src/llm/data/datasets/streaming.py",
        '        if overlap < 0:\n            # silently treating a negative ``overlap`` as "no\n            # overlap" hides a config bug; TextDataset already rejects it.\n            raise ValueError("overlap must be a non-negative integer")',
        '        if False:\n            raise ValueError("overlap must be a non-negative integer")',
        (f"{PROPERTY_TESTS}/test_sampling_streaming_ppo_round18.py::test_streaming_dataset_rejects_negative_overlap",),
    ),
    Mutation(
        "ppo-policy-lr-positive",
        "src/llm/training/core/config.py",
        "    policy_lr: float | None = Field(\n        None,\n        gt=0,\n        allow_inf_nan=False,",
        "    policy_lr: float | None = Field(\n        None,",
        (
            f"{PROPERTY_TESTS}/test_sampling_streaming_ppo_round18.py::test_ppo_learning_rates_must_be_positive_and_finite",
        ),
    ),
    Mutation(
        "ppo-temperature-bounds",
        "src/llm/training/core/config.py",
        "    temperature: float = Field(\n        1.0,\n        ge=0,\n        allow_inf_nan=False,",
        "    temperature: float = Field(\n        1.0,",
        (
            f"{PROPERTY_TESTS}/test_sampling_streaming_ppo_round18.py::test_ppo_temperature_must_be_finite_and_non_negative",
        ),
    ),
    # --- round 17: PPO batch size, LoRA disable, FP8 static scale, calibration
    # hooks and HF streaming skip ---
    Mutation(
        "ppo-mini-batch-size-positive",
        "src/llm/training/core/config.py",
        "        if self.mini_batch_size <= 0:",
        "        if False:",
        (f"{PROPERTY_TESTS}/test_lora_cal_dedup_round17.py::test_ppo_mini_batch_size_must_be_positive",),
    ),
    Mutation(
        "disable-lora-idempotent",
        "src/llm/core/lora.py",
        '        if module._merged_scaling is not None:\n            continue  # merged: the adapter is already inert, keep the snapshot\n        if getattr(module, "_original_scaling", None) is not None:\n            continue  # already disabled: keep the first snapshot\n        module._original_scaling = module.scaling\n',
        "        module._original_scaling = module.scaling\n",
        (f"{PROPERTY_TESTS}/test_lora_cal_dedup_round17.py::test_disable_lora_twice_keeps_the_first_snapshot",),
    ),
    Mutation(
        "fp8-static-scale-running-max",
        "src/llm/quantization/fp8.py",
        '                if name not in seeded:\n                    # First batch SEEDS the capture; later batches take a\n                    # RUNNING MAX. An ``numel() == 1`` sentinel cannot tell\n                    # "unset" from a 0-dim scalar (both have numel() == 1), so\n                    # the old branch re-seeded on EVERY batch and the scale\n                    # silently came from the LAST calibration batch —\n                    # larger activations later saturated the fp8 range\n                    # .\n                    captured[name] = amax\n                    seeded.add(name)\n                else:\n                    captured[name] = torch.maximum(captured[name], amax)',
        "                captured[name] = amax",
        (f"{PROPERTY_TESTS}/test_lora_cal_dedup_round17.py::test_fp8_static_scale_is_the_running_max_across_batches",),
    ),
    Mutation(
        "calibration-hooks-idempotent",
        "src/llm/quantization/calibration.py",
        "        if self.hooks:\n            self.remove_hooks()",
        "        if False:\n            self.remove_hooks()",
        (f"{PROPERTY_TESTS}/test_lora_cal_dedup_round17.py::test_calibration_register_hooks_is_idempotent",),
    ),
    Mutation(
        "hf-stream-skip-survivors",
        "src/llm/data/sources.py",
        "            if skipped < skip:\n                skipped += 1\n                continue\n            yield text.strip()",
        "            yield text.strip()",
        (f"{PROPERTY_TESTS}/test_lora_cal_dedup_round17.py::test_hf_stream_skip_counts_survivors",),
    ),
    # --- round 16: gradient_clip_val bound, magnitude prune ties, perplexity
    # -100 mask, context budget and speculative empty prompt ---
    Mutation(
        "gradient-clip-val-bound",
        "src/llm/training/core/config.py",
        "    gradient_clip_val: float = Field(\n        1.0,\n        ge=0,",
        "    gradient_clip_val: float = Field(\n        1.0,",
        (f"{PROPERTY_TESTS}/test_prune_eval_gen_round16.py::test_gradient_clip_val_never_accepts_a_negative",),
    ),
    Mutation(
        "magnitude-prune-ties",
        "src/llm/quantization/prune.py",
        "    _, indices = torch.topk(flat, keep)\n    mask = torch.zeros_like(flat)\n    mask[indices] = 1.0\n    return mask.view_as(weight).to(weight.dtype)",
        "    threshold = torch.topk(flat, keep).values[-1]\n    return (weight.abs() >= threshold).to(weight.dtype)",
        (f"{PROPERTY_TESTS}/test_prune_eval_gen_round16.py::test_magnitude_mask_keeps_exactly_the_top_k_count",),
    ),
    Mutation(
        "lm-task-ignore-minus-100",
        "src/llm/evaluation/eval_tasks/lm_task.py",
        "        self.metrics = [PerplexityMetric(ignore_index=-100)]",
        '        self.metrics = [PerplexityMetric(ignore_index=getattr(self.tokenizer, "pad_token_id", None))]',
        (
            f"{PROPERTY_TESTS}/test_prune_eval_gen_round16.py::test_lm_task_perplexity_ignores_the_dataset_minus_100_mask",
        ),
    ),
    Mutation(
        "context-budget-rejected",
        "src/llm/generation/eager.py",
        "    if max_seq_len is not None and max_new_tokens >= max_seq_len:",
        "    if False:",
        (
            f"{PROPERTY_TESTS}/test_prune_eval_gen_round16.py::test_stream_generate_rejects_a_budget_at_or_over_the_context",
        ),
    ),
    Mutation(
        "speculative-empty-prompt",
        "src/llm/generation/speculative.py",
        '    if not prompt_ids:\n        # Mirror the eager backend\'s empty-prompt fix:\n        # an empty prompt decodes to zero tokens, and the very first scoring\n        # slice ``target_logits[0, context_len - 1 : ...]`` with ``[-1:]`` on\n        # a 0-length row raises an opaque IndexError. Reject it explicitly.\n        raise ValueError("prompt must decode to at least one token (got an empty token sequence)")',
        '    if False:\n        raise ValueError("prompt must decode to at least one token (got an empty token sequence)")',
        (f"{PROPERTY_TESTS}/test_prune_eval_gen_round16.py::test_speculative_generate_rejects_an_empty_prompt",),
    ),
    # --- round 15: prefix-tuning layout, PTQ scale checks, SmoothQuant dtype,
    # scalar until and weight_decay bounds ---
    Mutation(
        "prefix-tuning-kv-layout",
        "src/llm/core/prefix_tuning.py",
        "        pk = pk.reshape(self.prefix_len, self.num_kv_heads, self.head_dim).permute(1, 0, 2).unsqueeze(0)\n        pv = pv.reshape(self.prefix_len, self.num_kv_heads, self.head_dim).permute(1, 0, 2).unsqueeze(0)",
        "        pk = pk.view(1, self.num_kv_heads, self.prefix_len, self.head_dim)\n        pv = pv.view(1, self.num_kv_heads, self.prefix_len, self.head_dim)",
        (f"{PROPERTY_TESTS}/test_core_quant_eval_round15.py::test_prefix_tuning_expand_maps_every_position_head_dim",),
    ),
    Mutation(
        "per-channel-scalar-scale",
        "src/llm/quantization/ptq.py",
        '            elif isinstance(scale, (int, float)):\n                # A caller-supplied scalar scale has no per-channel meaning —\n                # as a 0-dim tensor it broadcasts to every row, silently making\n                # the dequantization PER-TENSOR while the layer still declares\n                # per-channel (every row shares one scale, inflating the\n                # quantization-error profile for no structural benefit). Fail\n                # fast instead of silently mis-scaling.\n                raise ValueError(\n                    "per_channel=True requires a per-row scale tensor (or None to compute "\n                    f"it), got a scalar {scale!r}. Pass a scale with one value per output "\n                    "channel, or set config.per_channel=False."\n                )\n',
        "",
        (f"{PROPERTY_TESTS}/test_core_quant_eval_round15.py::test_per_channel_quantization_rejects_a_scalar_scale",),
    ),
    Mutation(
        "smoothquant-bias-fp32",
        "src/llm/quantization/smooth.py",
        "    bias_fp32 = bias.to(dtype=torch.float32) if bias is not None else None",
        "    bias_fp32 = bias",
        (
            f"{PROPERTY_TESTS}/test_core_quant_eval_round15.py::test_smoothquant_alpha_error_accepts_a_low_precision_bias",
        ),
    ),
    Mutation(
        "scalar-string-until",
        "src/llm/evaluation/harness/lm_eval_lm.py",
        "            if isinstance(until, str):\n                until = [until]\n            elif until is None:\n                until = []\n            stops = list(until)",
        "            stops = list(until) if until is not None else []",
        (f"{PROPERTY_TESTS}/test_core_quant_eval_round15.py::test_a_scalar_string_until_is_not_split_per_character",),
    ),
    Mutation(
        "weight-decay-finite",
        "src/llm/training/core/config.py",
        "    weight_decay: float = Field(\n        0.01,\n        ge=0,\n        allow_inf_nan=False,",
        "    weight_decay: float = Field(\n        0.01,",
        (
            f"{PROPERTY_TESTS}/test_core_quant_eval_round15.py::test_training_weight_decay_must_be_finite_and_non_negative",
        ),
    ),
    # --- round 14: MoE routing, prefix cache, AWQ grouping and early stopping ---
    Mutation(
        "routing-fractions-width-guard",
        "src/llm/core/moe/load_balance.py",
        '    if gate_logits.shape[1] != num_experts:\n        raise ValueError(f"gate_logits experts ({gate_logits.shape[1]}) != num_experts ({num_experts})")\n    prob = torch.softmax(gate_logits, dim=-1)\n    idx = prob.argmax(dim=-1)',
        "    prob = torch.softmax(gate_logits, dim=-1)\n    idx = prob.argmax(dim=-1)",
        (
            f"{PROPERTY_TESTS}/test_moe_paged_quant_round14.py::test_routing_fractions_refuses_a_width_that_disagrees_with_the_logits",
        ),
    ),
    Mutation(
        "prefix-cache-overwrite-eviction",
        "src/llm/core/paged_attention/paged_kv_cache.py",
        "        if prefix_hash not in self.cache and len(self.cache) >= self.max_prefixes:",
        "        if len(self.cache) >= self.max_prefixes:",
        (f"{PROPERTY_TESTS}/test_moe_paged_quant_round14.py::test_an_overwrite_at_capacity_evicts_no_unrelated_entry",),
    ),
    Mutation(
        "add-prefix-snapshot-blocks",
        "src/llm/core/paged_attention/paged_kv_cache.py",
        "        block_ids = list(block_ids)\n",
        "",
        (f"{PROPERTY_TESTS}/test_moe_paged_quant_round14.py::test_add_prefix_snapshots_the_callers_block_table",),
    ),
    Mutation(
        "awq-ragged-group-tail",
        "src/llm/quantization/awq.py",
        "    dequant = torch.zeros_like(w)\n    for s in range(0, in_f, effective_group_size):\n        e = min(s + effective_group_size, in_f)",
        "    dequant = torch.zeros_like(w)\n    for s in range(0, in_f - (in_f % effective_group_size), effective_group_size):\n        e = s + effective_group_size",
        (
            f"{PROPERTY_TESTS}/test_moe_paged_quant_round14.py::test_group_quantize_dequant_quantizes_every_column_of_a_ragged_row",
        ),
    ),
    Mutation(
        "early-stopping-mode-idempotent",
        "src/llm/training/core/callbacks.py",
        '        if self.mode == "min" or (self.mode == "auto" and "loss" in self.monitor):\n            self.monitor_op = operator.lt\n            self.min_delta = -self._min_delta\n            return\n        self.monitor_op = operator.gt\n        self.min_delta = self._min_delta',
        '        if self.mode == "min" or (self.mode == "auto" and "loss" in self.monitor):\n            self.monitor_op = operator.lt\n            self.min_delta *= -1\n            return\n        self.monitor_op = operator.gt',
        (
            f"{PROPERTY_TESTS}/test_moe_paged_quant_round14.py::test_resolving_the_early_stopping_mode_twice_is_idempotent",
        ),
    ),
)


@dataclass(frozen=True)
class Guard:
    name: str
    source: str
    fixed: str
    broken: str
    test: str


def _load_guards() -> dict[str, Guard]:
    """Load the guard table without importing ``scripts`` as a package."""
    path = REPO_ROOT / "scripts" / "verify_guards.py"
    module = types.ModuleType("_verify_guards")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)  # noqa: S102 - repo-local dev tool
    guards = module.GUARDS  # type: ignore[attr-defined]
    return {guard.name: Guard(guard.name, guard.source, guard.fixed, guard.broken, guard.test) for guard in guards}


def _dirty_src_files() -> set[str]:
    """Repo-relative paths under ``src/`` with uncommitted changes.

    Other agents may be working in the shared tree, so a dirty file is not a
    reason to abort the whole run: it is a reason to SKIP the guards that touch
    it. Restoring a mutation we did not make would discard someone else's work.
    """
    completed = subprocess.run(  # noqa: S603 - fixed argv
        [shutil.which("git") or "git", "status", "--porcelain", "--", "src/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    dirty: set[str] = set()
    for line in completed.stdout.splitlines():
        if line.strip():
            dirty.add(line[3:].strip())
    return dirty


def _run(nodes: tuple[str, ...]) -> int:
    completed = subprocess.run(  # noqa: S603 - fixed argv, repo-relative paths
        [sys.executable, "-m", "pytest", *nodes, "-q", "--tb=no", "-p", "no:cacheprovider"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return completed.returncode


def _verify(guard: Guard, nodes: tuple[str, ...]) -> str:
    path = REPO_ROOT / guard.source
    original = path.read_text(encoding="utf-8")
    if guard.fixed not in original:
        return "STALE (anchor no longer present)"
    # ``verify_guards.py`` replaces the FIRST occurrence; mirror that exactly and
    # note when the anchor is not unique, rather than refusing to check it.
    occurrences = original.count(guard.fixed)
    note = f" (first of {occurrences} anchors)" if occurrences > 1 else ""

    mutated = original.replace(guard.fixed, guard.broken, 1)
    try:
        path.write_text(mutated, encoding="utf-8")
        verdict = "RED (property test fires)" if _run(nodes) != 0 else "GREEN (property test is blind)"
        return verdict + note
    finally:
        path.write_text(original, encoding="utf-8")
        if path.read_text(encoding="utf-8") != original:  # pragma: no cover - catastrophic guard
            raise SystemExit(f"FATAL: could not restore {guard.source}; restore it from git before continuing")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Guards to run (substring match).")
    parser.add_argument("--list", action="store_true", help="List the guard -> property-test mapping.")
    args = parser.parse_args()

    guards = _load_guards()
    custom = {mutation.name: mutation for mutation in CUSTOM_MUTATIONS}
    selected = [name for name in (*MAPPING, *custom) if not args.only or any(token in name for token in args.only)]
    if args.list:
        for name in selected:
            tests = MAPPING[name] if name in MAPPING else custom[name].tests
            print(f"{name:36} -> {', '.join(tests)}")
        print(
            f"\n{sum(1 for name in selected if name in MAPPING)} guard mappings, "
            f"{sum(1 for name in selected if name in custom)} custom mutations "
            f"(of {len(guards)} guards, {len(custom)} custom)"
        )
        return 0
    if not selected:
        print(f"no mutation matched {args.only!r}", file=sys.stderr)
        return 2
    baseline_dirty = _dirty_src_files()

    def _entry(name: str) -> Guard:
        if name in MAPPING:
            return guards[name]
        mutation = custom[name]
        return Guard(mutation.name, mutation.source, mutation.fixed, mutation.broken, "")

    skipped = sorted({name for name in selected if _entry(name).source in baseline_dirty})
    runnable = [name for name in selected if name not in skipped]
    if not runnable:
        print("every selected mutation's source has uncommitted changes; nothing to run", file=sys.stderr)
        return 2

    width = max(len(name) for name in selected)
    print(f"{'mutation':{width}}  verdict")
    print("-" * (width + 40))
    blind: list[str] = []
    for name in selected:
        if name in skipped:
            print(f"{name:{width}}  SKIPPED (source has uncommitted changes)")
            continue
        nodes = MAPPING[name] if name in MAPPING else custom[name].tests
        verdict = _verify(_entry(name), nodes)
        print(f"{name:{width}}  {verdict}")
        if not verdict.startswith("RED"):
            blind.append(name)

    print()
    unexpected = _dirty_src_files() - baseline_dirty
    if unexpected:
        print(
            f"FATAL: these src files became dirty during the run (a mutation was not restored): {sorted(unexpected)}",
            file=sys.stderr,
        )
        return 2
    if blind:
        print(f"{len(blind)} property test(s) stayed green under their mutation: {blind}", file=sys.stderr)
        return 1
    message = f"all {len(runnable)} mutations are detected by the property tests"
    if skipped:
        message += f" ({len(skipped)} skipped: source has uncommitted changes)"
    print(message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
