"""Recompute the fixed-bug inventory from git, CHANGELOG and the guard table.

``tests/property/bug_registry.py`` is generated data. This module is the
generator and the audit trail: every count in ``docs/verification/fixed-bugs.md``
can be regenerated from the repository with

    uv run python tests/property/inventory.py --stats

or regenerated as a file with

    uv run python tests/property/inventory.py --write

Sources and dedup rules (all mechanical):

* **guards** — ``scripts/verify_guards.py``. Each guard is one defect with a
  recorded mutation. A guard is linked to the fix commit that introduced its
  ``fixed`` line (``git log -S``), and that commit is then removed from the
  commit-only bucket so the defect is counted once.
* **commits** — every commit whose subject starts with ``fix``. Commits that do
  not touch ``src/`` are excluded as non-code (tooling, CI, docs, dependency
  bumps) and counted in the report.
* **changelog** — bullets under the ``### Fixed`` headings. Duplicate titles
  across releases are collapsed; each entry is linked to a commit when its
  title shares at least two distinctive tokens with the commit subject/body,
  otherwise it stays a changelog-only record.

Residual ambiguity is reported, not hidden: commit records are one record per
fix commit (a defect fixed twice appears twice), and a changelog entry that
cannot be linked mechanically stays its own record.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import types
from collections import Counter
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROPERTY_STATUS = "property-testable"
EXAMPLE_STATUS = "example-guard"
NON_CODE_STATUS = "non-code"
UNCLASSIFIED_STATUS = "unclassified"

#: Root cause and impact for guards whose fix commit predates the guard's anchor
#: line (a later feature/refactor introduced the text), so no fix commit can be
#: linked mechanically. The wording is summarised from the guard name, the
#: source it reverts, and (for the older six) the CHANGELOG narrative.
_GUARD_FALLBACK: dict[str, tuple[str, str]] = {
    "fp8-clamp": (
        "`_quantize_activations` cast `x / scale` straight to the FP8 dtype without clamping.",
        "With a STATIC activation scale, E5M2 (IEEE, so it has infinities) overflowed: measured 8099 inf and 93 NaN of 131072 on a 64-wide tensor calibrated at 3.10 and evaluated at 4.66.",
    ),
    "cpu-compile": (
        "Serving short-circuited ``torch.compile`` on CPU instead of compiling.",
        "CPU serving silently skipped compilation, so the documented compile win did not exist there.",
    ),
    "multimodal-shifted-loss": (
        "The multimodal loss compared ``logits[t]`` with ``labels[t]`` instead of ``labels[t + 1]``.",
        "The model could drive the loss to ~0 by copying its input and scored at random on next-token evaluation.",
    ),
    "distill-shifted-pair": (
        "The distillation step used an unshifted logits/labels pair.",
        "The student was trained to copy the current token instead of predicting the next one.",
    ),
    "zero-subset-optimizer": (
        "ZeRO Stage-1 built its optimizer over the wrong parameter set.",
        "The rank's owned shard was never updated while the run looked healthy.",
    ),
    "moe-noncontiguous-reshape": (
        "MoE expert dispatch reshaped a routing tensor that need not be contiguous.",
        "A non-contiguous routing tensor raised or produced wrong expert slices; root cause summarised from the guard, the fix is not committed yet.",
    ),
    "prefix-cache-pins-blocks": (
        "The prefix cache did not pin the blocks it referenced.",
        "Pinned prefix blocks could be recycled and the cache silently reused for different content; root cause summarised from the guard.",
    ),
    "batch-stop-decodes-whole-characters": (
        "`batch_generate` with any `stop` configured decoded generated tokens one at a time (`tokenizer.decode([tid])`), so a multi-byte character split across tokens became U+FFFD in the returned text and could never match its stop string.",
        "A stop-hit reply lost the matching multi-byte text, and even a stop miss corrupted split UTF-8 characters; the no-stop path decoded the whole sequence correctly.",
    ),
    "stage-prefix-atomic-validation": (
        "Stage-prefix admission validated its blocks after mutating allocator state.",
        "A rejected request could leave the allocator half-applied; root cause summarised from the guard.",
    ),
}

#: Defects converted from ``example-guard`` / ``unclassified`` to a property test
#: in round 2. The record is generated from git/CHANGELOG, but the status and the
#: representative test node are curated here (the checker verifies the node
#: exists, so a rename fails the gate).
MANUAL_PROPERTY_COVERAGE: dict[str, str] = {
    "C-bb7ba6f6": "tests/property/test_compat_mapping.py::test_norm_impl_is_inferred_from_the_rms_marker",
    "C-09cbb966": "tests/property/test_eos_and_stop_sequences.py::test_pad_and_eos_sharing_an_id_keeps_eos_emittable",
    "C-fbc91869": "tests/property/test_evaluation_properties.py::test_accuracy_is_the_fraction_of_exact_matches",
    "C-a4fe03b6": "tests/property/test_evaluation_properties.py::test_every_tensor_becomes_json_safe_whatever_its_shape",
    "C-bc9844d2": "tests/property/test_evaluation_properties.py::test_rouge_reports_zero_for_every_requested_dimension_on_empty_input",
    "C-fef94c8e": "tests/property/test_data_presets.py::test_preset_keeps_the_callers_source_flavour",
    "C-f1fc41ff": "tests/property/test_distributed_config.py::test_gpus_per_node_is_a_worker_count_not_a_hardware_demand",
    "C-f8d8c5ba": "tests/property/test_distributed_config.py::test_a_size_knob_warns_exactly_under_the_strategies_that_ignore_it",
    "C-cdf8bf7a": "tests/property/test_runtime_registry.py::test_public_reads_see_the_builtins_from_a_cold_registry",
    "C-e96ee532": "tests/property/test_quantized_model_size.py::test_every_quantized_layer_flavour_is_counted",
    "C-344c0eaa": "tests/property/test_quantized_model_size.py::test_four_bit_layers_report_true_weights_not_packed_bytes",
    "C-040c04be": "tests/property/test_eos_and_stop_sequences.py::test_stop_sequences_never_keep_an_empty_string",
    "C-5d748c32": "tests/property/test_prefix_token_hash.py::test_ids_past_the_byte_range_hash_without_crashing",
    # Round 3
    "C-10ce123f": "tests/property/test_compat_architecture.py::test_hidden_act_is_mapped_to_the_mlp_activation",
    "C-15b26343": "tests/property/test_compat_architecture.py::test_unsupported_qwen_variants_are_not_silently_mapped",
    "C-dc991088": "tests/property/test_compat_architecture.py::test_unsupported_sentinels_refuse_a_weight_mapping",
    "C-1dedf87b": "tests/property/test_config_validation_round3.py::test_lr_accepts_both_spellings",
    "C-8bb275e0": "tests/property/test_config_validation_round3.py::test_data_max_seq_len_must_be_positive",
    "C-8ec730b7": "tests/property/test_config_validation_round3.py::test_a_non_finite_or_non_positive_rope_theta_is_refused",
    "C-ae887e3f": "tests/property/test_config_validation_round3.py::test_num_kv_heads_is_validated_once_for_every_backend",
    "C-7c89bb2f": "tests/property/test_serving_scheduler_round3.py::test_schedule_returns_a_snapshot_not_the_internal_list",
    "C-a6ceddcd": "tests/property/test_tokenizer_and_gguf_round3.py::test_an_empty_explicit_corpus_stays_empty",
    "C-189b94cf": "tests/property/test_tokenizer_and_gguf_round3.py::test_writer_alignment_must_match_the_spec",
    "C-60c8dcb2": "tests/property/test_export_and_serving_schemas_round3.py::test_every_generation_endpoint_accepts_presence_penalty",
    "C-0778cff2": "tests/property/test_export_and_serving_schemas_round3.py::test_the_export_wrapper_forces_use_cache_false_and_unwraps",
    "C-0e0a5160": "tests/property/test_cli_registration_round3.py::test_every_documented_root_command_answers_help",
    # Round 4
    "C-251444a1": "tests/property/test_config_guards_round4.py::test_log_interval_and_prefetch_factor_must_be_positive",
    "C-e7721553": "tests/property/test_config_guards_round4.py::test_ppo_response_budget_must_be_positive",
    "C-f4c795e8": "tests/property/test_config_guards_round4.py::test_kl_coef_warns_only_without_a_reference_model",
    "C-3b799085": "tests/property/test_config_guards_round4.py::test_hf_only_knobs_warn_on_a_non_hf_source",
    "C-6e2d9e17": "tests/property/test_config_guards_round4.py::test_every_hashlib_algorithm_name_is_accepted",
    "C-6b4a82c4": "tests/property/test_config_guards_round4.py::test_optimization_suboptions_warn_when_their_switch_is_off",
    "C-80e902ed": "tests/property/test_config_guards_round4.py::test_peft_suboptions_warn_when_their_switch_is_off",
    "C-9984b3b9": "tests/property/test_config_guards_round4.py::test_a_data_window_longer_than_the_model_context_is_refused",
    "C-94ba8786": "tests/property/test_schemas_and_fingerprint_round4.py::test_the_new_spelling_wins_and_is_never_dropped",
    "C-15ce11af": "tests/property/test_schemas_and_fingerprint_round4.py::test_the_descriptor_is_stable_and_address_free",
    "C-4cbeaab5": "tests/property/test_core_and_alias_round4.py::test_a_provided_norm_instance_is_moved_to_the_model_dtype",
    "C-7288407c": "tests/property/test_core_and_alias_round4.py::test_a_backend_that_manages_its_own_cache_may_return_none",
    "C-6a9325e4": "tests/property/test_core_and_alias_round4.py::test_the_legacy_learning_rate_spelling_survives_config_validation",
    # Round 5
    "C-844ac63c": "tests/property/test_config_and_core_guards_round5.py::test_sparse_attention_parameters_are_validated_at_config_time",
    "C-1792148f": "tests/property/test_config_and_core_guards_round5.py::test_rope_rejects_odd_head_dimensions",
    "C-360e6ef6": "tests/property/test_config_and_core_guards_round5.py::test_sequence_carries_the_penalty_and_stop_fields",
    "C-1e89fb28": "tests/property/test_config_and_core_guards_round5.py::test_an_empty_train_sampler_fails_loudly",
    "C-5fe7cf3a": "tests/property/test_config_and_core_guards_round5.py::test_ddp_fsdp_on_cpu_warns_when_ranks_are_lost",
    "C-3ef533e0": "tests/property/test_config_and_core_guards_round5.py::test_evaluation_callback_refuses_a_zero_interval",
    "C-1efa9503": "tests/property/test_config_and_core_guards_round5.py::test_export_input_shape_is_clamped_to_the_model_context",
    "C-dee5e939": "tests/property/test_serving_chat_and_tokenizer_round5.py::test_an_explicit_empty_chat_prefix_is_honoured",
    "C-d9f3faef": "tests/property/test_serving_chat_and_tokenizer_round5.py::test_the_printable_corpus_tokenizer_can_stop_generation",
    "C-af9409c5": "tests/property/test_flags_mla_import_round5.py::test_every_model_defining_flag_reaches_the_decoder_kwargs",
    "C-fe20581e": "tests/property/test_flags_mla_import_round5.py::test_mla_latent_projections_compress_and_restore_the_hidden_size",
    "C-5b419944": "tests/property/test_flags_mla_import_round5.py::test_kv_cache_is_importable_at_runtime_from_the_decoder_module",
    # Round 6
    "C-2f4c15dc": "tests/property/test_config_and_peft_round6.py::test_a_sparse_scheme_requires_a_backend_that_honours_the_mask",
    "C-eebb4bc9": "tests/property/test_config_and_peft_round6.py::test_a_tokenizer_larger_than_the_model_vocabulary_is_refused",
    "C-8f04402e": "tests/property/test_config_and_peft_round6.py::test_apply_peft_refuses_a_model_where_the_method_adapts_nothing",
    "C-a59efa3a": "tests/property/test_config_and_peft_round6.py::test_rope_positions_handle_an_int_or_scalar_tensor_start",
    "C-73709db1": "tests/property/test_config_and_peft_round6.py::test_orthonormalization_works_in_low_precision",
    "C-74243aa2": "tests/property/test_config_and_peft_round6.py::test_orth_reg_loss_penalises_the_raw_parameters",
    "C-86481345": "tests/property/test_generation_round6.py::test_eager_stream_halts_on_eos_and_excludes_the_junk_after_it",
    "C-3a0b70f1": "tests/property/test_generation_round6.py::test_a_zero_token_budget_with_a_stop_sequence_returns_the_prompt",
    "C-0c32a1a6": "tests/property/test_generation_round6.py::test_generation_bounds_cover_the_engine_window",
    "C-9c4ac772": "tests/property/test_factory_and_import_round6.py::test_factory_shapes_kwargs_to_the_registered_builder",
    "C-819c34ad": "tests/property/test_factory_and_import_round6.py::test_the_training_engine_imports_without_tensorboard_installed",
    # Round 7
    "C-496663d3": "tests/property/test_rlhf_config_round7.py::test_advantage_normalization_stays_finite_for_a_single_element",
    "C-11790747": "tests/property/test_rlhf_config_round7.py::test_plateau_schedule_warns_without_validation",
    "C-5267f4f9": "tests/property/test_rlhf_config_round7.py::test_kl_masks_the_states_that_predict_response_tokens",
    "C-4a7d628c": "tests/property/test_rlhf_config_round7.py::test_a_qat_resume_records_the_quantizer_signature",
    "C-eca728ce": "tests/property/test_core_quant_round7.py::test_rms_norm_does_not_collapse_large_half_precision_inputs",
    "C-6e5d2583": "tests/property/test_core_quant_round7.py::test_reward_model_refuses_a_fully_masked_row",
    "C-ef7537ce": "tests/property/test_core_quant_round7.py::test_quantizers_refuse_non_finite_weights",
    "C-a2b99c55": "tests/property/test_core_quant_round7.py::test_group_size_is_validated_against_the_effective_clamped_group",
    "C-9fe6e479": "tests/property/test_core_quant_round7.py::test_a_quantized_forward_returns_the_input_dtype",
    "C-9a00c90c": "tests/property/test_core_quant_round7.py::test_a_float_additive_mask_matches_its_boolean_equivalent",
    "C-b05bf008": "tests/property/test_plugin_kwargs_round7.py::test_a_narrow_mlp_plugin_builds_a_block",
    # Round 8
    "C-39888150": "tests/property/test_pe_and_shard_round8.py::test_a_zero_worker_count_cannot_form_a_shard_key",
    "C-3ee67968": "tests/property/test_config_validation_round8.py::test_serving_numeric_knobs_are_bounded",
    "C-6a8fdd54": "tests/property/test_config_validation_round8.py::test_mla_refuses_kv_heads_it_cannot_implement",
    "C-dacf458f": "tests/property/test_config_validation_round8.py::test_registry_backed_model_config_keys_are_validated",
    "C-3725d593": "tests/property/test_config_validation_round8.py::test_more_than_four_stop_sequences_are_refused",
    "C-07e41590": "tests/property/test_config_validation_round8.py::test_unknown_yaml_keys_are_rejected_with_context",
    "C-2b4822ab": "tests/property/test_pe_and_shard_round8.py::test_sinusoidal_pe_handles_odd_hidden_sizes",
    "C-0fb5b35e": "tests/property/test_pe_and_shard_round8.py::test_the_sine_table_is_not_persisted",
    "C-0af25dce": "tests/property/test_perplexity_round8.py::test_ignore_index_masks_padded_targets",
    "C-30410188": "tests/property/test_perplexity_round8.py::test_an_all_ignored_batch_reports_inf_not_nan",
    "C-4d692267": "tests/property/test_gguf_quant_round8.py::test_the_reciprocal_handles_negative_scales",
    # Round 11
    "C-04f3efb3": "tests/property/test_metrics_peft_round11.py::test_a_non_finite_ratio_is_refused",
    "C-96cc2c89": "tests/property/test_metrics_peft_round11.py::test_generation_metrics_require_aligned_lists",
    "C-ac7e414e": "tests/property/test_metrics_peft_round11.py::test_merging_lora_preserves_the_forward_output",
    "C-da34cf61": "tests/property/test_metrics_peft_round11.py::test_merging_twice_then_unmerging_restores_the_original_base",
    "C-f6f39920": "tests/property/test_metrics_peft_round11.py::test_blank_target_patterns_are_rejected",
    "C-17fe9af5": "tests/property/test_core_misc_round11.py::test_a_non_positive_intermediate_size_is_refused",
    "C-fe9311eb": "tests/property/test_core_misc_round11.py::test_ntk_scaling_changes_the_inverse_frequencies",
    "C-242cc9a6": "tests/property/test_core_misc_round11.py::test_synthetic_data_ignores_the_global_rng",
    "C-ecab9aa8": "tests/property/test_core_misc_round11.py::test_an_unregistered_marker_falls_through_to_the_contextual_error",
    "C-bcf36d58": "tests/property/test_core_misc_round11.py::test_a_left_padded_batch_tells_the_model_which_columns_are_padding",
    # Round 12
    "C-0c78d96f": "tests/property/test_metrics_guards_round12.py::test_bleu_scores_the_whole_corpus_not_just_the_first_sentence",
    "C-9099aa72": "tests/property/test_metrics_guards_round12.py::test_empty_bleu_inputs_report_zero_instead_of_crashing",
    "C-22c12377": "tests/property/test_config_export_round12.py::test_dedup_knobs_warn_only_without_a_dedup_source",
    "C-d39064a6": "tests/property/test_config_export_round12.py::test_rope_theta_warns_when_explicitly_set_without_rope",
    "C-1a1fc697": "tests/property/test_config_export_round12.py::test_the_export_vocab_is_the_models_embedding_rows",
    "C-0653db5a": "tests/property/test_config_export_round12.py::test_the_export_records_the_models_live_norm_epsilon",
    "C-2585e9d7": "tests/property/test_metrics_guards_round12.py::test_perplexity_scores_the_shared_prediction_horizon",
    "C-a42a3789": "tests/property/test_config_export_round12.py::test_the_gguf_payload_refuses_non_finite_weights",
    "C-4ea80800": "tests/property/test_tokenizer_round12.py::test_the_normalizer_lowercases_only_when_asked",
    "C-7136fb6a": "tests/property/test_tokenizer_round12.py::test_pad_id_keeps_a_literal_zero_pad_token",
    # Round 13
    "C-848cb2fb": "tests/property/test_config_guards_round13.py::test_a_warmup_longer_than_the_run_warns",
    "C-12c993b2": "tests/property/test_config_guards_round13.py::test_switch_suboptions_warn_only_when_the_switch_is_off",
    "C-25299a30": "tests/property/test_config_guards_round13.py::test_a_parallel_size_under_an_ignoring_strategy_warns",
    "C-3a1325ba": "tests/property/test_config_guards_round13.py::test_an_empty_f1_batch_reports_zero",
    "C-82cf5d31": "tests/property/test_quant_hf_config_round13.py::test_a_constant_positive_block_keeps_its_value",
    "C-cc202f47": "tests/property/test_quant_hf_config_round13.py::test_the_q3_k_roundtrip_is_accurate_per_group",
    "C-27b7e8fb": "tests/property/test_quant_hf_config_round13.py::test_the_hf_config_persists_the_norm_impl",
    "C-caadede8": "tests/property/test_quant_hf_config_round13.py::test_the_hf_config_persists_the_sliding_window",
    "C-19ca2ee8": "tests/property/test_quant_hf_config_round13.py::test_the_hf_config_persists_every_bias_flag",
    "C-fdc60049": "tests/property/test_quant_hf_config_round13.py::test_the_published_dtype_falls_back_to_the_embedding_for_a_quantized_head",
    # Round 14
    "C-bbb3a27a": "tests/property/test_moe_paged_quant_round14.py::test_routing_fractions_refuses_a_width_that_disagrees_with_the_logits",
    "C-d6c4e734": "tests/property/test_moe_paged_quant_round14.py::test_an_overwrite_at_capacity_evicts_no_unrelated_entry",
    "C-f75ad62e": "tests/property/test_moe_paged_quant_round14.py::test_add_prefix_snapshots_the_callers_block_table",
    "C-de58f023": "tests/property/test_moe_paged_quant_round14.py::test_group_quantize_dequant_quantizes_every_column_of_a_ragged_row",
    "C-c14a56c0": "tests/property/test_moe_paged_quant_round14.py::test_resolving_the_early_stopping_mode_twice_is_idempotent",
    # Round 15
    "C-06d78951": "tests/property/test_core_quant_eval_round15.py::test_prefix_tuning_expand_maps_every_position_head_dim",
    "C-02b00617": "tests/property/test_core_quant_eval_round15.py::test_per_channel_quantization_rejects_a_scalar_scale",
    "C-027b35e4": "tests/property/test_core_quant_eval_round15.py::test_smoothquant_alpha_error_accepts_a_low_precision_bias",
    "C-0c8f93d8": "tests/property/test_core_quant_eval_round15.py::test_a_scalar_string_until_is_not_split_per_character",
    "C-024fda0f": "tests/property/test_core_quant_eval_round15.py::test_training_weight_decay_must_be_finite_and_non_negative",
    # Round 16
    "C-2e769b2f": "tests/property/test_prune_eval_gen_round16.py::test_gradient_clip_val_never_accepts_a_negative",
    "C-43c918f1": "tests/property/test_prune_eval_gen_round16.py::test_magnitude_mask_keeps_exactly_the_top_k_count",
    "C-3622b688": "tests/property/test_prune_eval_gen_round16.py::test_lm_task_perplexity_ignores_the_dataset_minus_100_mask",
    "C-423c229e": "tests/property/test_prune_eval_gen_round16.py::test_stream_generate_rejects_a_budget_at_or_over_the_context",
    "C-453f075d": "tests/property/test_prune_eval_gen_round16.py::test_speculative_generate_rejects_an_empty_prompt",
    # Round 17
    "C-6099d5bd": "tests/property/test_lora_cal_dedup_round17.py::test_ppo_mini_batch_size_must_be_positive",
    "C-5a649b7d": "tests/property/test_lora_cal_dedup_round17.py::test_disable_lora_twice_keeps_the_first_snapshot",
    "C-6b799af3": "tests/property/test_lora_cal_dedup_round17.py::test_fp8_static_scale_is_the_running_max_across_batches",
    "C-6bbc35d3": "tests/property/test_lora_cal_dedup_round17.py::test_calibration_register_hooks_is_idempotent",
    "C-6e2ded5d": "tests/property/test_lora_cal_dedup_round17.py::test_hf_stream_skip_counts_survivors",
    # Round 18
    "C-8cf2e3e2": "tests/property/test_sampling_streaming_ppo_round18.py::test_negative_sampling_temperature_is_refused",
    "C-c0c0bc3a": "tests/property/test_sampling_streaming_ppo_round18.py::test_repetition_penalty_drops_out_of_vocab_ids",
    "C-cca6e8a4": "tests/property/test_sampling_streaming_ppo_round18.py::test_streaming_dataset_rejects_negative_overlap",
    "C-8a3c7eb6": "tests/property/test_sampling_streaming_ppo_round18.py::test_ppo_learning_rates_must_be_positive_and_finite",
    "C-af7efe6f": "tests/property/test_sampling_streaming_ppo_round18.py::test_ppo_temperature_must_be_finite_and_non_negative",
    # Round 19
    "C-3c5f7a77": "tests/property/test_config_quant_data_round19.py::test_smoothquant_dead_layer_scale_survives_fp16",
    "C-ad17acbb": "tests/property/test_config_quant_data_round19.py::test_simple_ptq_rejects_a_model_without_linear",
    "C-6575a180": "tests/property/test_config_quant_data_round19.py::test_kv_cache_error_lists_every_capable_impl",
    "C-9484e540": "tests/property/test_config_quant_data_round19.py::test_data_source_accepts_a_registered_plugin_name",
    "C-0d37634f": "tests/property/test_config_quant_data_round19.py::test_empty_corpus_warns_and_yields_no_sequences",
    # Round 20
    "C-6148a90f": "tests/property/test_config_data_eval_round20.py::test_config_from_yaml_missing_path_raises",
    "C-6b55d906": "tests/property/test_config_data_eval_round20.py::test_text_dataset_pads_labels_with_minus_100",
    "C-2a2fffb9": "tests/property/test_config_data_eval_round20.py::test_undecodable_fallback_keeps_newline_tokens",
    "C-9caa7a4d": "tests/property/test_config_data_eval_round20.py::test_perplexity_empty_list_returns_inf_and_non_tensor_raises",
    "C-1631170e": "tests/property/test_config_data_eval_round20.py::test_local_source_warns_only_when_no_non_blank_lines",
    # Round 21
    "C-83dfc2e4": "tests/property/test_dedup_datasets_eval_round21.py::test_dedup_in_memory_skip_counts_survivors",
    "C-d9619456": "tests/property/test_dedup_datasets_eval_round21.py::test_dedup_seen_set_is_scoped_per_pass",
    "C-85879423": "tests/property/test_dedup_datasets_eval_round21.py::test_prompt_dataset_skips_non_dict_scalar_rows",
    "C-ff421a6c": "tests/property/test_dedup_datasets_eval_round21.py::test_sft_empty_response_rows_are_dropped_at_load",
    "C-c855e0e9": "tests/property/test_dedup_datasets_eval_round21.py::test_lm_task_predict_clamps_to_model_capacity",
    # Round 22
    "C-f299e5b5": "tests/property/test_alibi_attn_ppo_eval_round22.py::test_alibi_non_power_of_two_slopes_match_the_reference",
    "C-f8c8a9c3": "tests/property/test_alibi_attn_ppo_eval_round22.py::test_batch_indices_prefill_is_causal",
    "C-3356de59": "tests/property/test_alibi_attn_ppo_eval_round22.py::test_attention_backends_derive_has_past_from_start_pos",
    "C-0458e4d1": "tests/property/test_alibi_attn_ppo_eval_round22.py::test_ppo_gamma_and_gae_lambda_are_bounded",
    "C-219fa823": "tests/property/test_alibi_attn_ppo_eval_round22.py::test_lm_task_empty_corpus_predicts_empty_and_reports_inf",
    # Round 23
    "C-23322dbd": "tests/property/test_ppo_weights_ptq_gptq_round23.py::test_ppo_clip_epsilon_must_be_positive_and_finite",
    "C-297589ee": "tests/property/test_ppo_weights_ptq_gptq_round23.py::test_ppo_target_kl_must_be_positive_and_finite",
    "C-32de31f3": "tests/property/test_ppo_weights_ptq_gptq_round23.py::test_simple_ptq_rejects_a_non_8_bit_config",
    "C-1c1da0ef": "tests/property/test_ppo_weights_ptq_gptq_round23.py::test_gptq_layer_forward_rejects_asymmetric",
    "C-f1c35508": "tests/property/test_ppo_weights_ptq_gptq_round23.py::test_gptq_act_order_scales_reconstruct_weights",
    # Round 24
    "C-9155ec9e": "tests/property/test_gptq_ppo_accum_round24.py::test_gptq_rejects_a_group_size_that_does_not_divide_in_features",
    "C-97f70cdc": "tests/property/test_gptq_ppo_accum_round24.py::test_gptq_and_awq_configs_reject_asymmetric_at_construction",
    "C-9f015fbd": "tests/property/test_gptq_ppo_accum_round24.py::test_ppo_reward_normalization_is_finite_for_a_single_reward",
    "C-4e978cee": "tests/property/test_gptq_ppo_accum_round24.py::test_partial_tail_gradient_is_rescaled_to_full_window",
    "C-f833405c": "tests/property/test_gptq_ppo_accum_round24.py::test_gptq_group_quantization_uses_per_row_scales",
    # Round 25
    "C-659db64c": "tests/property/test_ppo_quant_eval_round25.py::test_ppo_loss_is_normalized_over_real_response_tokens",
    "C-62ac8cd6": "tests/property/test_ppo_quant_eval_round25.py::test_ppo_approx_kl_is_a_masked_mean",
    "C-b0e1da89": "tests/property/test_ppo_quant_eval_round25.py::test_fp8_static_calibration_refuses_a_dead_branch",
    "C-c54d4923": "tests/property/test_ppo_quant_eval_round25.py::test_quantized_linear_forward_is_dtype_safe_after_cast",
    "C-5145c97d": "tests/property/test_ppo_quant_eval_round25.py::test_rolling_loglikelihood_scores_the_final_token",
    # Round 26
    "C-17849f7c": "tests/property/test_mla_paged_ppo_engine_round26.py::test_ppo_prompt_len_excludes_trailing_padding",
    "C-5b3a8613": "tests/property/test_mla_paged_ppo_engine_round26.py::test_mla_forward_supports_half_precision",
    "C-994d6320": "tests/property/test_mla_paged_ppo_engine_round26.py::test_paged_attention_decode_row_is_not_causally_clamped",
    "C-e1b80bb4": "tests/property/test_mla_paged_ppo_engine_round26.py::test_gradscaler_skipped_step_does_not_advance_engine_step",
    "C-e885abaf": "tests/property/test_mla_paged_ppo_engine_round26.py::test_engine_max_steps_is_a_hard_cap",
    # Round 27
    "C-dd477212": "tests/property/test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nonpositive_top_k",
    "C-fcb7fc25": "tests/property/test_sampling_mla_quant_round27.py::test_apply_repetition_penalty_rejects_nonpositive_even_with_empty_history",
    "C-ea019442": "tests/property/test_sampling_mla_quant_round27.py::test_sampling_probs_rejects_nan_top_p",
    "C-2da659df": "tests/property/test_sampling_mla_quant_round27.py::test_gptq_and_awq_reject_odd_4bit_weight_counts",
    "C-74107e2b": "tests/property/test_sampling_mla_quant_round27.py::test_mla_latent_attention_ignores_is_causal_flag",
    # Round 28
    "C-0637981c": "tests/property/test_attn_mask_rope_bpe_round28.py::test_transformer_block_rejects_a_preconstructed_norm_instance",
    "C-1636e25f": "tests/property/test_attn_mask_rope_bpe_round28.py::test_bpe_pad_token_id_is_never_none_when_pad_missing",
    "C-2abb7989": "tests/property/test_attn_mask_rope_bpe_round28.py::test_sdpa_causal_prefix_shift_keeps_real_context_visible",
    "C-a0276434": "tests/property/test_attn_mask_rope_bpe_round28.py::test_sdpa_causal_merges_per_sample_bool_mask",
    "C-8fa213ce": "tests/property/test_attn_mask_rope_bpe_round28.py::test_sdpa_sliding_window_decode_uses_absolute_query_position",
    # Round 29
    "C-5ba0acfb": "tests/property/test_sampling_mask_tokenizers_round29.py::test_sampling_probs_widens_half_precision_logits",
    "C-4e1dbaa6": "tests/property/test_sampling_mask_tokenizers_round29.py::test_sdpa_complex_path_honors_float_additive_mask",
    "C-4f77c3d2": "tests/property/test_sampling_mask_tokenizers_round29.py::test_tokens_to_spectrogram_empty_raises_value_error",
    "C-42cfb242": "tests/property/test_sampling_mask_tokenizers_round29.py::test_simple_tokenizer_registers_declared_eos_bos",
    "C-f4c6e285": "tests/property/test_sampling_mask_tokenizers_round29.py::test_bpe_unk_token_id_exposes_pad_alias_only_when_pad_missing",
    # Round 30
    "C-477f3d2f": "tests/property/test_gguf_asr_dpo_gae_rope_round30.py::test_gguf_writer_rejects_empty_tensors",
    "C-27522b4c": "tests/property/test_gguf_asr_dpo_gae_rope_round30.py::test_asr_codec_bound_rejects_vocab_at_or_above_n_mels_minus_one",
    "C-20433930": "tests/property/test_gguf_asr_dpo_gae_rope_round30.py::test_dpo_dataset_drops_overlong_prompt_rows",
    "C-8b07c295": "tests/property/test_gguf_asr_dpo_gae_rope_round30.py::test_ppo_gae_truncated_episode_bootstraps_from_terminal_value",
    "C-78a433d5": "tests/property/test_gguf_asr_dpo_gae_rope_round30.py::test_rope_grows_for_absolute_position_ids_beyond_max_seq_len",
    # Round 31
    "C-553177c6": "tests/property/test_gguf_metrics_sft_round31.py::test_gguf_q4_payload_interleaves_scale_before_block_data",
    "C-d827e7f4": "tests/property/test_gguf_metrics_sft_round31.py::test_gguf_writer_offsets_are_relative_to_data_section",
    "C-835cbbd5": "tests/property/test_gguf_metrics_sft_round31.py::test_gguf_key_prefix_comes_from_general_architecture",
    "C-636e3b76": "tests/property/test_gguf_metrics_sft_round31.py::test_generation_metrics_empty_references_return_zero",
    "C-8cc0bc2e": "tests/property/test_gguf_metrics_sft_round31.py::test_sft_dataset_drops_empty_response_rows",
    # Round 32
    "C-b6dc8bab": "tests/property/test_tokenizer_mla_data_eval_round32.py::test_hf_tokenizer_vocab_size_counts_added_tokens",
    "C-74464acb": "tests/property/test_tokenizer_mla_data_eval_round32.py::test_mla_plain_sublayer_never_owns_a_norm",
    "C-74beb1cf": "tests/property/test_tokenizer_mla_data_eval_round32.py::test_synthetic_and_rejection_data_modules_reject_nonpositive_num_samples",
    "C-655fc466": "tests/property/test_tokenizer_mla_data_eval_round32.py::test_gptq_calibration_forwards_every_batch",
    "C-ae913eec": "tests/property/test_tokenizer_mla_data_eval_round32.py::test_lm_eval_loglikelihood_overlong_continuation_scores_within_window",
    # Round 33
    "C-1727b8eb": "tests/property/test_rlhf_ppo_round33.py::test_ppo_returns_stay_raw_when_advantages_are_normalized",
    "C-9e986320": "tests/property/test_rlhf_ppo_round33.py::test_ppo_rollout_stops_at_eos_and_marks_not_truncated",
    "C-7f1942c3": "tests/property/test_rlhf_ppo_round33.py::test_ppo_rollout_budget_capped_to_model_context",
    "C-c5c1d424": "tests/property/test_rlhf_ppo_round33.py::test_ppo_old_log_probs_are_raw_policy_log_probs",
    "C-f5b102bc": "tests/property/test_rlhf_ppo_round33.py::test_ppo_target_kl_breach_stops_all_epochs",
    # Round 34
    "C-66151324": "tests/property/test_checkpoint_rope_eval_round34.py::test_checkpoint_keep_last_n_prunes_across_resume",
    "C-f39a4066": "tests/property/test_checkpoint_rope_eval_round34.py::test_mha_rope_positions_accepts_tensor_start_pos",
    "C-e95f4fdf": "tests/property/test_checkpoint_rope_eval_round34.py::test_lm_eval_strips_token_id_stop_suffix",
    "C-f5c0a49a": "tests/property/test_checkpoint_rope_eval_round34.py::test_lm_eval_strips_string_stop_and_eos_automatically",
    "C-7af33d72": "tests/property/test_checkpoint_rope_eval_round34.py::test_lm_task_predict_pads_to_global_max_length",
    # Round 35
    "C-e4df5660": "tests/property/test_training_loss_engine_round35.py::test_lm_loss_uses_next_token_shift",
    "C-8b504ac8": "tests/property/test_training_loss_engine_round35.py::test_lm_task_guards_every_nonfinite_loss",
    "C-13887243": "tests/property/test_training_loss_engine_round35.py::test_engine_empty_validation_skips_with_end_callback",
    "C-33fdff5e": "tests/property/test_training_loss_engine_round35.py::test_epoch_lr_matches_lr_training_used",
    "C-a72c2ff1": "tests/property/test_training_loss_engine_round35.py::test_ppo_custom_loop_honors_max_steps",
    # Round 36
    "C-9c3b0195": "tests/property/test_speculative_generation_round36.py::test_speculative_rejection_correction_matches_residual",
    "C-a4e8989b": "tests/property/test_speculative_generation_round36.py::test_speculative_eos_text_excluded_from_output",
    "C-f125ba16": "tests/property/test_speculative_generation_round36.py::test_speculative_draft_budget_stays_within_context",
    "C-21a3cd81": "tests/property/test_speculative_generation_round36.py::test_speculative_rejects_empty_prompt_with_value_error",
    "C-430a8b72": "tests/property/test_speculative_generation_round36.py::test_sampling_probs_top_k_is_per_row",
    # Round 37
    "C-04572e77": "tests/property/test_gen_parity_masks_round37.py::test_speculative_truncates_long_prompt_like_eager",
    "C-22183f75": "tests/property/test_gen_parity_masks_round37.py::test_speculative_acceptance_uses_filtered_distribution",
    "C-9be98d9b": "tests/property/test_gen_parity_masks_round37.py::test_mask_undecodable_logits_pins_tail_to_neg_inf",
    "C-aad2a56a": "tests/property/test_gen_parity_masks_round37.py::test_batch_generate_truncates_before_penalties",
    "C-7bba7f44": "tests/property/test_gen_parity_masks_round37.py::test_lm_eval_generate_until_stops_on_string_until",
    # Round 38
    "C-990537e8": "tests/property/test_peft_compat_round38.py::test_load_peft_uses_weights_only_safe_loader",
    "C-abb4ab54": "tests/property/test_peft_compat_round38.py::test_rope_theta_reads_nested_rope_parameters",
    "C-0808884d": "tests/property/test_peft_compat_round38.py::test_save_pretrained_persists_use_glu",
    "C-55866cc8": "tests/property/test_peft_compat_round38.py::test_save_pretrained_persists_norm_first",
    "C-d300d464": "tests/property/test_peft_compat_round38.py::test_save_pretrained_persists_learned_positional_encoding",
    # Round 39
    "C-7b54e183": "tests/property/test_hf_compat_round39.py::test_unsupported_architectures_are_detected_distinctly",
    "C-fb4e84c3": "tests/property/test_hf_compat_round39.py::test_from_pretrained_rejects_mixtral_and_unknown",
    "C-9926a23e": "tests/property/test_hf_compat_round39.py::test_hf_gate_up_map_by_role_not_name",
    "C-5de1f6c4": "tests/property/test_hf_compat_round39.py::test_tied_checkpoint_copies_embeddings_into_lm_head",
    "C-fda8cfb2": "tests/property/test_hf_compat_round39.py::test_mla_roundtrip_preserves_attn_impl",
    # Round 40
    "C-e727640c": "tests/property/test_data_eval_metrics_round40.py::test_sft_truncation_keeps_supervised_response_tail",
    "C-be573ec3": "tests/property/test_data_eval_metrics_round40.py::test_sft_drops_response_over_window",
    "C-cbdd384c": "tests/property/test_data_eval_metrics_round40.py::test_penalty_helpers_reject_nonfinite_values",
    "C-9a7a0c45": "tests/property/test_data_eval_metrics_round40.py::test_perplexity_accepts_1d_and_rejects_ragged_references",
    "C-a286e44a": "tests/property/test_data_eval_metrics_round40.py::test_resolve_metrics_rejects_unknown_names",
    # Round 41
    "C-352217a0": "tests/property/test_registry_loader_eval_round41.py::test_registry_loader_rejects_non_callable_entry_points",
    "C-a8355841": "tests/property/test_registry_loader_eval_round41.py::test_registry_loader_overwrite_replaces_existing",
    "C-d7dabcb3": "tests/property/test_registry_loader_eval_round41.py::test_registry_loader_warns_on_builtin_collision",
    "C-a4094a66": "tests/property/test_registry_loader_eval_round41.py::test_lm_task_rejects_nonpositive_batch_size",
    "C-bc9301bd": "tests/property/test_registry_loader_eval_round41.py::test_from_pretrained_rejects_unexpected_extra_keys",
    # Round 42
    "C-464594e6": "tests/property/test_publish_multimodal_f1_round42.py::test_save_pretrained_refuses_unmapped_weights",
    "C-85c0a386": "tests/property/test_publish_multimodal_f1_round42.py::test_multimodal_validation_split_is_disjoint_from_train",
    "C-38e58f26": "tests/property/test_publish_multimodal_f1_round42.py::test_multimodal_val_dataloader_serves_validation_split",
    "C-20071f2f": "tests/property/test_publish_multimodal_f1_round42.py::test_multimodal_embed_dim_reaches_fusion_projection",
    "C-8255be5e": "tests/property/test_publish_multimodal_f1_round42.py::test_f1_metric_names_eval_extra_when_sklearn_missing",
    # Round 43
    "C-d1edc63f": "tests/property/test_runtime_checkpoint_data_round43.py::test_plugin_loader_isolates_broken_plugins",
    "C-df46eabd": "tests/property/test_runtime_checkpoint_data_round43.py::test_builtins_bootstrap_cold_start_race_is_safe",
    "C-c52ef51e": "tests/property/test_runtime_checkpoint_data_round43.py::test_init_dvc_degrades_when_dvc_unavailable",
    "C-469fcf5d": "tests/property/test_runtime_checkpoint_data_round43.py::test_resume_rejects_mismatched_model_config",
    "C-9d894624": "tests/property/test_runtime_checkpoint_data_round43.py::test_resume_structural_mismatch_raises_not_scratch",
    # Round 44
    "C-0c2f8362": "tests/property/test_training_telemetry_flash_round44.py::test_evaluation_callback_gates_on_global_step",
    "C-c30975f2": "tests/property/test_training_telemetry_flash_round44.py::test_batch_telemetry_x_index_is_batches_seen",
    "C-80e7d830": "tests/property/test_training_telemetry_flash_round44.py::test_interior_micro_steps_have_no_gradient_norm",
    "C-0cf5d456": "tests/property/test_training_telemetry_flash_round44.py::test_flash_attention_unavailable_raises_import_error",
    "C-97b976ac": "tests/property/test_training_telemetry_flash_round44.py::test_lm_task_warns_on_nan_loss",
    # Round 45
    "C-4ef96d64": "tests/property/test_auth_flash_stream_peft_round45.py::test_api_key_check_uses_constant_time_comparison",
    "C-768e06d2": "tests/property/test_auth_flash_stream_peft_round45.py::test_credentials_match_accepts_non_ascii",
    "C-f7ada338": "tests/property/test_auth_flash_stream_peft_round45.py::test_flash_attention_accepts_block_kwargs",
    "C-dd66718c": "tests/property/test_auth_flash_stream_peft_round45.py::test_streaming_window_tail_is_not_discarded",
    "C-6e1383b3": "tests/property/test_auth_flash_stream_peft_round45.py::test_load_peft_shape_mismatch_names_param_and_shapes",
    "C-f8631071": "tests/property/test_auth_flash_stream_peft_round45.py::test_evaluation_callback_persists_last_eval_step",
    # Round 46
    "C-35db34f0": "tests/property/test_engine_serving_peft_round46.py::test_tensorboard_logger_degrades_when_tensorboard_missing",
    "C-14206a44": "tests/property/test_engine_serving_peft_round46.py::test_add_request_rejects_over_context_generation",
    "C-1ecbd3a3": "tests/property/test_engine_serving_peft_round46.py::test_folded_prefix_tuning_yields_no_parameters",
    "C-a4646ac3": "tests/property/test_engine_serving_peft_round46.py::test_mla_attention_scale_is_inverse_sqrt_head_dim",
    "C-b02e0cba": "tests/property/test_engine_serving_peft_round46.py::test_lora_merge_while_disabled_is_noop_and_round_trips",
    # Round 47
    "C-16cacf76": "tests/property/test_distill_peft_quant_eval_round47.py::test_distill_build_model_does_not_leak_global_rng",
    "C-173e8afa": "tests/property/test_distill_peft_quant_eval_round47.py::test_prefix_tuning_parameters_follow_base_device_and_dtype",
    "C-1e448a68": "tests/property/test_distill_peft_quant_eval_round47.py::test_gptq_quantized_layer_accepts_half_input",
    "C-f42daedb": "tests/property/test_distill_peft_quant_eval_round47.py::test_logit_bias_accepts_int_and_str_keys",
    "C-851fbf0b": "tests/property/test_distill_peft_quant_eval_round47.py::test_rolling_loglikelihood_scores_whole_document",
    # Round 48
    "C-04b47976": "tests/property/test_serving_paged_kv_device_round48.py::test_forward_failure_marks_sequence_finished",
    "C-07975cb9": "tests/property/test_serving_paged_kv_device_round48.py::test_paged_kv_update_scopes_each_layer",
    "C-1c8f633d": "tests/property/test_serving_paged_kv_device_round48.py::test_paged_kv_free_invalidates_prefix_entries",
    "C-397933fd": "tests/property/test_serving_paged_kv_device_round48.py::test_default_device_resolves_to_host",
    "C-2bbae338": "tests/property/test_serving_paged_kv_device_round48.py::test_ddp_enables_unused_parameters_for_moe",
    # Round 49
    "C-0a28fe82": "tests/property/test_sampling_tokenizer_data_round49.py::test_top_p_at_or_above_one_is_a_noop_filter",
    "C-86d797c7": "tests/property/test_sampling_tokenizer_data_round49.py::test_serving_config_hf_requires_tokenizer_path",
    "C-34cabf22": "tests/property/test_sampling_tokenizer_data_round49.py::test_streaming_dedup_without_persisted_state_warns",
    "C-7c3e24c9": "tests/property/test_sampling_tokenizer_data_round49.py::test_slot_prefix_cache_get_promotes_to_mru",
    "C-7ff8a32a": "tests/property/test_sampling_tokenizer_data_round49.py::test_safe_globals_partial_walk_is_retryable",
    # Round 50
    "C-806754b4": "tests/property/test_serving_peft_rejection_round50.py::test_batched_engine_excludes_eos_text",
    "C-f068e923": "tests/property/test_serving_peft_rejection_round50.py::test_generate_route_strips_prompt_echo_from_response",
    "C-cffdc7c5": "tests/property/test_serving_peft_rejection_round50.py::test_stream_generator_counts_decoded_tokens_per_chunk",
    "C-06d2de89": "tests/property/test_serving_peft_rejection_round50.py::test_model_state_dict_normalises_peft_wrappers",
    "C-b675acfe": "tests/property/test_serving_peft_rejection_round50.py::test_rejection_sample_rejects_empty_keep_set",
    # Round 51
    "C-c400b6a9": "tests/property/test_hash_tokcount_marker_stop_round51.py::test_prefix_hash_accepts_large_token_ids",
    "C-0baffa87": "tests/property/test_hash_tokcount_marker_stop_round51.py::test_batch_generate_token_count_is_tokenizer_tokens",
    "C-6e085275": "tests/property/test_hash_tokcount_marker_stop_round51.py::test_token_count_counts_special_marker_as_one",
    "C-d8181047": "tests/property/test_hash_tokcount_marker_stop_round51.py::test_batch_generate_stop_path_assembles_multibyte_text",
    "C-77fd3342": "tests/property/test_hash_tokcount_marker_stop_round51.py::test_slot_allocator_exhaustion_raises_no_free_slots",
    # Round 52
    "C-6072cd89": "tests/property/test_paged_prefix_zero_envelope_round52.py::test_paged_engine_disables_dense_prefix_shortcut",
    "C-124273cd": "tests/property/test_paged_prefix_zero_envelope_round52.py::test_paged_path_does_not_populate_dense_prefix_cache",
    "C-0c28fa2c": "tests/property/test_paged_prefix_zero_envelope_round52.py::test_zero_stage_is_recorded_and_cross_stage_load_rejected",
    "C-0e2a5a64": "tests/property/test_paged_prefix_zero_envelope_round52.py::test_unknown_path_returns_envelope_with_request_id",
    "C-6a856751": "tests/property/test_paged_prefix_zero_envelope_round52.py::test_compile_if_requested_compiles_on_cpu",
    # Round 53
    "C-49dec555": "tests/property/test_cli_middleware_loader_round53.py::test_serve_cli_rejects_missing_config_path",
    "C-06d58ca1": "tests/property/test_cli_middleware_loader_round53.py::test_serve_cli_hands_config_to_the_app",
    "C-8d958143": "tests/property/test_cli_middleware_loader_round53.py::test_413_sends_complete_envelope_response",
    "C-0d838934": "tests/property/test_cli_middleware_loader_round53.py::test_load_training_checkpoint_detects_bare_module_blob",
    "C-5fc41675": "tests/property/test_cli_middleware_loader_round53.py::test_load_training_checkpoint_strips_orig_mod_prefix",
    # Round 54
    "C-9274c39f": "tests/property/test_f1_engine_error_atomic_round54.py::test_f1_metric_matches_sklearn",
    "C-5d78ba60": "tests/property/test_f1_engine_error_atomic_round54.py::test_generation_bounds_reads_backend_engine_window",
    "C-7a08029f": "tests/property/test_f1_engine_error_atomic_round54.py::test_stream_generator_error_hides_exception_class_and_counts_partial_tokens",
    "C-5a556d5c": "tests/property/test_f1_engine_error_atomic_round54.py::test_atomic_save_leaves_loadable_output_and_no_tmp",
    # Round 55
    "C-3833765e": "tests/property/test_corpus_chat_jsonl_locks_round55.py::test_iter_training_batches_cycles_exhausted_streaming_corpus",
    "C-29ab1369": "tests/property/test_corpus_chat_jsonl_locks_round55.py::test_chat_stream_does_not_drop_prompt_prefix_token",
    "C-37984e81": "tests/property/test_corpus_chat_jsonl_locks_round55.py::test_sft_dataset_warns_when_every_row_skipped",
    "C-f8231df7": "tests/property/test_corpus_chat_jsonl_locks_round55.py::test_scheduler_get_sequence_takes_internal_lock",
    "C-c7ab648a": "tests/property/test_corpus_chat_jsonl_locks_round55.py::test_kv_slot_release_invalidates_prefix_cache",
    # Round 56
    "C-0809fd03": "tests/property/test_errors_dedup_peft_export_fsdp_round56.py::test_validation_error_envelope_is_json_serializable",
    "C-33225185": "tests/property/test_errors_dedup_peft_export_fsdp_round56.py::test_peft_sidecar_write_is_rank_zero_only",
    "C-562befed": "tests/property/test_errors_dedup_peft_export_fsdp_round56.py::test_dedup_nonzero_rank_does_not_persist_hashes",
    "C-4aba3077": "tests/property/test_errors_dedup_peft_export_fsdp_round56.py::test_torchscript_export_preseed_rope_cache",
    "C-0c39ab6f": "tests/property/test_errors_dedup_peft_export_fsdp_round56.py::test_engine_forwards_fsdp_knobs_to_wrapper",
    # Round 57
    "C-157ecdf6": "tests/property/test_kvcache_mla_gguf_earlystop_round57.py::test_kv_cache_decode_writes_only_each_slots_own_position",
    "C-1d6d7bfe": "tests/property/test_kvcache_mla_gguf_earlystop_round57.py::test_mla_latent_attention_uses_real_last_query_row",
    "C-10ddd93e": "tests/property/test_kvcache_mla_gguf_earlystop_round57.py::test_gguf_writer_fsyncs_before_rename",
    "C-20b4fbfd": "tests/property/test_kvcache_mla_gguf_earlystop_round57.py::test_k_quant_positive_block_roundtrips",
    "C-09aacd08": "tests/property/test_kvcache_mla_gguf_earlystop_round57.py::test_early_stopping_persists_patience_across_resume",
    # Round 58
    "C-1855aa38": "tests/property/test_serving_onnx_thread_round58.py::test_scheduler_full_queue_raises_typed_queue_full_error",
    "C-195d8644": "tests/property/test_serving_onnx_thread_round58.py::test_context_window_rejects_engineless_over_budget",
    "C-2c03a44d": "tests/property/test_serving_onnx_thread_round58.py::test_step_is_serialized_under_concurrent_calls",
    "C-0c524b38": "tests/property/test_serving_onnx_thread_round58.py::test_onnx_half_export_loads_in_onnxruntime",
    # Round 59
    "C-e6380c1e": "tests/property/test_paged_cache_generation_dedup_round59.py::test_paged_attention_forward_handles_empty_or_oob_blocks",
    "C-e1fcbfb3": "tests/property/test_paged_cache_generation_dedup_round59.py::test_eager_backend_forwards_use_cache",
    "C-f08bb93f": "tests/property/test_paged_cache_generation_dedup_round59.py::test_dedup_reset_cross_run_seen_recycles_corpus",
    "C-aacacad6": "tests/property/test_paged_cache_generation_dedup_round59.py::test_free_hitting_sequence_preserves_owner_prefix",
    "C-cf885ccb": "tests/property/test_paged_cache_generation_dedup_round59.py::test_engine_greedy_matches_eager_reference",
    # Round 60
    "C-31fa9b1b": "tests/property/test_dist_config_models_rlhf_tok_stream_round60.py::test_distributed_config_rejects_node_rank_past_num_nodes",
    "C-4864b4e8": "tests/property/test_dist_config_models_rlhf_tok_stream_round60.py::test_models_endpoint_emits_created_field",
    "C-5f6257ec": "tests/property/test_dist_config_models_rlhf_tok_stream_round60.py::test_lr_scheduler_callback_tolerates_missing_optimizer",
    "C-54f7fb98": "tests/property/test_dist_config_models_rlhf_tok_stream_round60.py::test_tokenizer_loader_refuses_malicious_pickle",
    "C-21054e51": "tests/property/test_dist_config_models_rlhf_tok_stream_round60.py::test_streaming_module_rejects_world_size_mismatch",
}


@dataclass(frozen=True)
class Commit:
    sha: str
    subject: str
    body: str
    files: tuple[str, ...]

    @property
    def is_fix(self) -> bool:
        return self.subject.lower().startswith("fix")

    @property
    def touches_src(self) -> bool:
        return any(path.startswith("src/") for path in self.files)

    @property
    def test_files(self) -> tuple[str, ...]:
        return tuple(path for path in self.files if path.startswith("tests/") and path.endswith(".py"))

    @property
    def module(self) -> str:
        match = re.match(r"^fix\(([^)]*)\):", self.subject)
        if match:
            return match.group(1)
        for path in self.files:
            parts = path.split("/")
            if len(parts) > 2 and parts[0] == "src":
                return parts[2]
        return "unattributed"

    @property
    def root_cause(self) -> str:
        bullets = _bullets(self.body)
        if bullets:
            return _one_sentence(bullets[0])
        return _one_sentence(re.sub(r"^fix(\([^)]*\))?:\s*", "", self.subject))

    @property
    def impact(self) -> str:
        bullets = _bullets(self.body)
        if len(bullets) > 1:
            return _one_sentence(bullets[1])
        return "No impact statement in the commit body."


@dataclass(frozen=True)
class Guard:
    name: str
    source: str
    fixed: str
    broken: str
    test: str


@dataclass
class Row:
    id: str
    sources: list[str]
    module: str
    root_cause: str
    impact: str
    status: str
    test: str | None = None
    reason: str | None = None


def _run(argv: list[str], *, timeout: int = 300) -> str:
    completed = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)  # noqa: S603 - fixed argv, repo-local git
    return completed.stdout


def _bullets(body: str) -> list[str]:
    """Markdown bullet paragraphs from a commit body, joined per bullet."""
    bullets: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            if current:
                bullets.append(" ".join(current))
            current = [stripped[2:]]
        elif not stripped:
            if current:
                bullets.append(" ".join(current))
                current = []
        elif current:
            current.append(stripped)
    if current:
        bullets.append(" ".join(current))
    return [bullet.strip() for bullet in bullets if bullet.strip()]


def _guard_sentences(guard: Guard, commit: Commit, *, shared_commit: bool) -> tuple[str, str]:
    """Root cause / impact for a guard, from the bullet that describes it.

    Some fix commits bundle several unrelated defects (``bd17c7fd`` fixes four).
    Taking the first two bullets for every guard mapped to such a commit gives
    all of them the wrong description, so the bullet whose words overlap the
    guard name wins, and its remaining sentences become the impact.
    """
    bullets = _bullets(commit.body)
    if not bullets:
        return commit.root_cause, commit.impact
    if not shared_commit:
        return commit.root_cause, commit.impact
    wanted = _tokens(guard.name.replace("-", " "))
    scored = sorted(
        ((len(wanted & _tokens(bullet)), index, bullet) for index, bullet in enumerate(bullets)),
        key=lambda item: (-item[0], item[1]),
    )
    matched = scored[0]
    if matched[0] == 0:
        return _GUARD_FALLBACK.get(guard.name, (commit.root_cause, commit.impact))
    root = _one_sentence(matched[2])
    remainder = matched[2][len(root) :].strip()
    impact = _one_sentence(remainder) if remainder else f"Reverting the fix turns {guard.test} red."
    return root, impact


def _one_sentence(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    match = re.search(r"(?<=[.!?])\s", collapsed)
    sentence = collapsed[: match.start() + 1] if match else collapsed
    return sentence[:limit].strip()


def load_guards() -> list[Guard]:
    path = REPO_ROOT / "scripts" / "verify_guards.py"
    module = types.ModuleType("_verify_guards")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)  # noqa: S102
    return [Guard(item.name, item.source, item.fixed, item.broken, item.test) for item in module.GUARDS]


def load_commits() -> list[Commit]:
    raw = _run(["git", "log", "--format=%x01%H%x1f%s%x1f%b", "--name-only", "--no-renames"])
    commits: list[Commit] = []
    for block in raw.split("\x01"):
        if not block.strip():
            continue
        header, _, rest = block.partition("\x1f")
        sha = header.strip()
        subject, _, remainder = rest.partition("\x1f")
        body, _, names = remainder.partition("\n")
        # Format is %H, %s, then %b followed by the name list; split the name list
        # off by taking the lines that exist in the working tree's relative form.
        name_lines = [line.strip() for line in names.splitlines() if line.strip() and not line.startswith(" ")]
        body_text = body or ""
        commits.append(Commit(sha=sha, subject=subject.strip(), body=body_text, files=tuple(name_lines)))
    return commits


def _commit_files(sha: str) -> tuple[str, ...]:
    names = _run(["git", "show", "--name-only", "--format=", "--no-renames", sha, "--"])
    return tuple(line.strip() for line in names.splitlines() if line.strip())


def _commit_body(sha: str) -> str:
    return _run(["git", "show", "--format=%b", "--no-patch", sha])


def attach_files_and_bodies(commits: list[Commit]) -> list[Commit]:
    """Fill in files/body per commit (one ``git show`` pair per commit)."""
    filled: list[Commit] = []
    for commit in commits:
        subject = commit.subject
        files = _commit_files(commit.sha)
        body = _commit_body(commit.sha)
        filled.append(Commit(sha=commit.sha, subject=subject, body=body, files=files))
    return filled


def fix_commits() -> list[Commit]:
    """All fix commits, with files and bodies attached."""
    raw = _run(["git", "log", "--format=%x01%H%x1f%s"])
    commits: list[Commit] = []
    for block in raw.split("\x01"):
        if not block.strip():
            continue
        sha, _, subject = block.strip().partition("\x1f")
        commits.append(Commit(sha=sha.strip(), subject=subject.strip(), body="", files=()))
    fixes = [commit for commit in commits if commit.is_fix]
    return attach_files_and_bodies(fixes)


def _anchor_variants(text: str) -> list[str]:
    """Literal anchors for ``git log -S``, tolerant of ruff's spacing churn.

    A long fixed line is often reformatted after the fix (e.g. ``x[:n]`` becomes
    ``x[: n]``), so a single literal loses the fix commit. Adding the two
    spacing variants recovers it without a slow regex history walk.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    anchor = max(lines, key=len)
    variants = {anchor, anchor.replace(" :", ":"), anchor.replace(":", " :")}
    return sorted(variants, key=len, reverse=True)


def _introduced_or_removed(diff: str, fixed_variants: list[str], broken_variants: list[str]) -> bool:
    added = [line[1:] for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
    removed = [line[1:] for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")]
    squash = lambda line: re.sub(r"\s+", "", line)  # noqa: E731
    fixed_set = [squash(anchor) for anchor in fixed_variants]
    broken_set = [squash(anchor) for anchor in broken_variants]
    return any(needle in squash(line) for line in added for needle in fixed_set) or any(
        needle in squash(line) for line in removed for needle in broken_set
    )


def guard_commit(guard: Guard) -> str | None:
    """The commit that introduced the fix (preferring an explicit ``fix`` commit).

    Candidates come from the fixed text and from the text the fix removed, so a
    guard whose fixed line itself was unchanged by the fix (``case "glu":`` was
    added by the feature and the fix replaced the ``return nn.GLU`` below it)
    still maps to the fix.
    """
    fixed_variants = _anchor_variants(guard.fixed)
    broken_variants = _anchor_variants(guard.broken)
    candidates: list[str] = []
    for anchor in [*fixed_variants, *broken_variants]:
        for argv in (
            ["git", "log", f"-S{anchor}", "--format=%H", "--", guard.source],
            ["git", "log", f"-S{anchor}", "--format=%H"],
        ):
            candidates.extend(_run(argv).split())
            if candidates:
                break
    seen: set[str] = set()
    ordered: list[str] = []
    for sha in candidates:
        if sha not in seen:
            seen.add(sha)
            ordered.append(sha)
    fix_candidates = [sha for sha in ordered if _subject(sha).lower().startswith("fix")]
    for sha in (*fix_candidates, *ordered):
        diff = _run(["git", "show", "--format=", "--unified=0", sha, "--", guard.source])
        if _introduced_or_removed(diff, fixed_variants, broken_variants):
            return sha[:8]
    return None


_SUBJECT_CACHE: dict[str, str] = {}


def _subject(sha: str) -> str:
    if sha not in _SUBJECT_CACHE:
        _SUBJECT_CACHE[sha] = _run(["git", "show", "--format=%s", "--no-patch", sha]).strip()
    return _SUBJECT_CACHE[sha]


def load_changelog_fixed_entries() -> list[tuple[str, str]]:
    """``(section, title)`` for every bullet under a ``### Fixed`` heading."""
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entries: list[tuple[str, str]] = []
    version = "Unreleased"
    in_fixed = False
    for line in text.splitlines():
        version_match = re.match(r"^## \[?([^\]]+?)\]?", line)
        if version_match:
            version = version_match.group(1)
            continue
        heading = re.match(r"^### (.+)$", line)
        if heading:
            in_fixed = heading.group(1).strip().lower() == "fixed"
            continue
        if not in_fixed:
            continue
        bullet = re.match(r"^\s*- (.*)$", line)
        if not bullet:
            continue
        title = bullet.group(1).strip()
        if title.endswith(":"):
            continue  # a bold group header such as "**Core Bugs**:"
        title = re.sub(r"^\*\*(.+?)\*\*", r"\1", title)
        entries.append((version, title))
    return entries


_NON_CODE_KEYWORDS = (
    "todo",
    "comment",
    "link",
    "fragment",
    "readme",
    "docs",
    "docstring",
    "type checking",
    "type-check",
    "typo",
    "formatting",
    "lint",
    "makefile",
    "ci",
    "workflow",
    "dependency",
    "deps",
    "code structure",
    "quality & stability",
    "test regressions",
)

_STOPWORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "when",
        "after",
        "over",
        "only",
        "also",
        "must",
        "does",
        "not",
        "but",
        "are",
        "was",
        "were",
        "its",
        "their",
        "than",
        "then",
        "now",
        "cannot",
        "could",
        "would",
        "should",
        "have",
        "has",
        "had",
        "been",
        "being",
        "same",
        "one",
        "two",
        "all",
        "any",
        "case",
        "issue",
    ]
)


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9_-]{2,}", text.lower())
    return {word for word in words if word not in _STOPWORDS and len(word) >= 4}


def link_changelog_to_guard(title: str, guard_names: list[str]) -> str | None:
    """Match a changelog entry to a guard by the distinctive tokens of its name.

    Used only when no fix commit could be linked: a guard and a narrative entry
    describe the same defect, and counting both would double it. Two shared
    kebab tokens are required so a generic word cannot pair unrelated records.
    """
    wanted = _tokens(title)
    best: tuple[int, str] | None = None
    for name in guard_names:
        name_tokens = {token for token in name.split("-") if len(token) >= 4}
        shared = len(wanted & name_tokens)
        if shared >= 2 and (best is None or shared > best[0]):
            best = (shared, name)
    if best:
        return best[1]
    # A multi-defect narrative ("three cache/sampling input contracts ...") does
    # not share two tokens with any single guard, but one long distinctive token
    # still ties it to the guard family it describes. Fold the source there
    # rather than creating a duplicate record for work already guard-verified.
    for name in guard_names:
        if wanted & {token for token in name.split("-") if len(token) >= 7}:
            return name
    return None


#: Words that carry no linkage evidence on their own: two entries sharing only
#: these are not the same defect.
_GENERIC_TOKENS = frozenset(
    {
        "attention",
        "masking",
        "generation",
        "training",
        "distributed",
        "memory",
        "management",
        "support",
        "environment",
        "environments",
        "incremental",
        "positional",
        "encoding",
        "device",
        "robustness",
        "comparisons",
        "codebase",
        "issues",
        "quality",
        "stability",
        "component",
        "registry",
        "imports",
        "package",
        "resolution",
        "regression",
        "edge",
        "cases",
        "warnings",
        "tests",
        "resolved",
    }
)


def _distinctive_tokens(text: str) -> set[str]:
    return {token for token in _tokens(text) if token not in _GENERIC_TOKENS}


def link_changelog_entry(title: str, fixes: list[Commit], *, minimum: int) -> str | None:
    """Match an entry to a commit by shared distinctive tokens.

    Released-version titles are terse ("PAD token generation issue"), so two
    shared words are weak evidence; the caller raises the floor to three there.
    Unreleased narratives are long and match reliably at two.
    """
    wanted = _distinctive_tokens(title)
    if len(wanted) < minimum:
        return None
    best: tuple[int, str] | None = None
    for commit in fixes:
        shared = len(wanted & _distinctive_tokens(f"{commit.subject} {commit.body}"))
        if shared >= minimum and (best is None or shared > best[0]):
            best = (shared, commit.sha)
    return best[1] if best else None


_NON_CODE = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(word) for word in _NON_CODE_KEYWORDS) + r")(?![a-z0-9])")


def _is_non_code_changelog(title: str) -> bool:
    """Word-boundary match: bare substrings misfile (``ci`` matches ``physical``)."""
    return _NON_CODE.search(title.lower()) is not None


def load_test_mapping() -> dict[str, tuple[str, ...]]:
    from tests.property.mutation_harness import MAPPING

    return MAPPING


def build_rows() -> tuple[list[Row], dict[str, int]]:
    guards = load_guards()
    commits = fix_commits()
    mapping = load_test_mapping()
    stats: dict[str, int] = {}

    fixes = [commit for commit in commits if commit.touches_src]
    non_code = [commit for commit in commits if not commit.touches_src]
    stats["fix_commits_total"] = len(commits)
    stats["fix_commits_code"] = len(fixes)
    stats["fix_commits_non_code"] = len(non_code)

    guard_links: dict[str, str | None] = {guard.name: guard_commit(guard) for guard in guards}
    link_counts = Counter(sha for sha in guard_links.values() if sha)
    rows: list[Row] = []
    mapped_commits = set(link_counts)
    for guard in guards:
        sha = guard_links[guard.name]
        commit = next((item for item in commits if item.sha.startswith(sha)), None) if sha else None
        linked_to_fix = commit is not None and commit.is_fix
        sources = [f"guard:{guard.name}"]
        if linked_to_fix:
            sources.append(f"commit:{sha}")
        root_cause, impact = _GUARD_FALLBACK.get(
            guard.name,
            (
                f"Mutation-verified defect in {guard.source} (guard ``{guard.name}``).",
                f"Reverting the fix turns {guard.test} red.",
            ),
        )
        guard_root, guard_impact = (
            _guard_sentences(guard, commit, shared_commit=link_counts[sha] > 1)
            if linked_to_fix
            else (root_cause, impact)
        )
        curated = guard.name in _GUARD_FALLBACK
        row = Row(
            id=f"G-{guard.name}",
            sources=sources,
            module=commit.module if linked_to_fix else guard.source.split("/")[2],
            root_cause=root_cause if curated else guard_root if linked_to_fix else root_cause,
            impact=impact if curated else guard_impact if linked_to_fix else impact,
            status=PROPERTY_STATUS if guard.name in mapping else EXAMPLE_STATUS,
            test=mapping[guard.name][0] if guard.name in mapping else guard.test,
            reason=None
            if guard.name in mapping
            else "behavioural regression test exists; the defect is not exposed through a cheap pure property",
        )
        if not linked_to_fix:
            row.reason = "guard only: the fix commit could not be linked (its anchor line predates the fix or the fix is uncommitted)"
        rows.append(row)

    stats["guards"] = len(guards)
    stats["guards_with_fix_commit"] = sum(
        1 for name, sha in guard_links.items() if sha is not None and _subject(sha).lower().startswith("fix")
    )
    stats["guards_property_tested"] = sum(1 for guard in guards if guard.name in mapping)

    # --- CHANGELOG: dedup titles, link to commits, add unmatched code entries ---
    seen_titles: dict[str, str] = {}
    changelog_code: list[tuple[str, str]] = []
    changelog_non_code = 0
    for version, title in load_changelog_fixed_entries():
        normalized = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
        if normalized in seen_titles:
            continue
        seen_titles[normalized] = version
        if _is_non_code_changelog(title):
            changelog_non_code += 1
            continue
        changelog_code.append((version, title))
    stats["changelog_fixed_bullets"] = len(seen_titles)
    stats["changelog_non_code"] = changelog_non_code
    stats["changelog_code"] = len(changelog_code)
    stats["changelog_linked"] = 0

    commit_rows: dict[str, Row] = {}
    for commit in fixes:
        if commit.sha[:8] in mapped_commits:
            continue
        test_file = commit.test_files[0] if len(commit.test_files) == 1 else None
        status = EXAMPLE_STATUS if commit.test_files else UNCLASSIFIED_STATUS
        reason = (
            "regression test shipped in the same commit"
            if commit.test_files
            else "fix commit shipped without a test in this tree"
        )
        record_id = f"C-{commit.sha[:8]}"
        if record_id in MANUAL_PROPERTY_COVERAGE:
            status = PROPERTY_STATUS
            test_file = MANUAL_PROPERTY_COVERAGE[record_id]
            reason = None
        commit_rows[commit.sha] = Row(
            id=record_id,
            sources=[f"commit:{commit.sha[:8]}"],
            module=commit.module,
            root_cause=commit.root_cause,
            impact=commit.impact,
            status=status,
            test=test_file,
            reason=reason,
        )

    guard_names = [guard.name for guard in guards]
    for version, title in changelog_code:
        source = f"changelog:{version}/{title[:80]}"
        sha = link_changelog_entry(title, fixes, minimum=2 if version == "Unreleased" else 3)
        if sha:
            stats["changelog_linked"] += 1
            if sha in commit_rows:
                commit_rows[sha].sources.append(source)
            else:
                for row in rows:
                    if any(existing == f"commit:{sha[:8]}" for existing in row.sources):
                        row.sources.append(source)
                        break
            continue
        guard_name = link_changelog_to_guard(title, guard_names)
        if guard_name:
            stats["changelog_linked"] += 1
            for row in rows:
                if row.id == f"G-{guard_name}":
                    row.sources.append(source)
                    break
            continue
        changelog_id = f"CH-{re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')[:64]}"
        rows.append(
            Row(
                id=changelog_id,
                sources=[f"changelog:{version}/{title[:120]}"],
                module="unattributed",
                root_cause=_one_sentence(title),
                impact=f"Reported as fixed in CHANGELOG {version}; no fix commit could be linked mechanically.",
                status=UNCLASSIFIED_STATUS,
                reason="released-version entry with no mechanically linkable fix commit",
            )
        )

    rows.extend(sorted(commit_rows.values(), key=lambda row: row.id))
    stats["commit_only_records"] = len(commit_rows)
    stats["changelog_only_records"] = sum(1 for row in rows if row.id.startswith("CH-"))

    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row.status] = status_counts.get(row.status, 0) + 1
    stats.update({f"status_{key}": value for key, value in status_counts.items()})
    stats["records_total"] = len(rows)

    # Non-code fix commits, broken down by the kind of work they touch.
    breakdown: dict[str, int] = {}
    for commit in non_code:
        kinds = set()
        for path in commit.files:
            if path.startswith("tests/") or path == "conftest.py":
                kinds.add("tests")
            elif path.startswith("docs/") or path.endswith(".md"):
                kinds.add("docs")
            elif path.startswith(".github/") or path.startswith(".pre-commit") or path == "Justfile":
                kinds.add("ci/tooling")
            elif path in {"pyproject.toml", "uv.lock"} or path.startswith("configs/") or path == "Dockerfile":
                kinds.add("packaging/config")
            else:
                kinds.add("other")
        for kind in kinds or {"other"}:
            breakdown[kind] = breakdown.get(kind, 0) + 1
    stats.update({f"noncode_{key}": value for key, value in sorted(breakdown.items())})
    return rows, stats


def render(rows: list[Row], stats: dict[str, int]) -> str:
    """Render the registry.

    Records are stored as JSON lines inside one raw string, not as Python
    literals: a 500-character literal row would be exploded into a dozen lines
    by ``ruff format``, and regenerating the file would then leave the tree
    unformatted. A formatter never reflows string contents, so this encoding is
    stable under ``ruff format`` while staying one record per line.
    """
    header = f'''"""Machine-readable inventory of every defect this repository has fixed.

GENERATED DATA — do not edit by hand. Regenerate with::

    uv run python tests/property/inventory.py --write

Sources are ``git log``, ``CHANGELOG.md`` and ``scripts/verify_guards.py``; the
mapping rules and their residuals are documented in
``tests/property/inventory.py`` and ``docs/verification/fixed-bugs.md``.

At the generating commit the inventory holds **{stats["records_total"]} records**:
{stats.get("status_property-testable", 0)} property-testable,
{stats.get("status_example-guard", 0)} example-guard,
{stats.get("status_unclassified", 0)} unclassified,
{stats.get("status_non-code", 0)} non-code. ``scripts/check_bug_property_registry.py``
validates this file: every property-testable record must name a real test
function, and every guard in ``scripts/verify_guards.py`` must be represented.

Statuses: ``property-testable`` (a hypothesis property in ``tests/property/``
covers it), ``example-guard`` (an example/behavioural regression test exists;
the defect is not exposed through a cheap pure property),
``unclassified`` (no test located), ``non-code`` (excluded work, kept only if a
record needs the status for accounting).
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Bug:
    """One defect record."""

    id: str
    sources: tuple[str, ...]
    module: str
    root_cause: str
    impact: str
    status: str
    test: str | None = None
    reason: str | None = None


#: One JSON record per line: ``[id, sources, module, root_cause, impact,
#: status, test, reason]``. A raw string keeps ``\\n``/quotes in commit bodies
#: intact; ``json.loads`` is strict, so a malformed row fails at import.
_JSON_LINES = r"""
'''
    lines = [header]
    for row in rows:
        record = [
            row.id,
            list(row.sources),
            row.module,
            row.root_cause,
            row.impact,
            row.status,
            row.test,
            row.reason,
        ]
        lines.append(json.dumps(record, ensure_ascii=True))
    lines.append('"""')
    lines.append("")
    lines.append("")
    lines.append(
        "_ROWS: tuple[tuple[object, ...], ...] = tuple(tuple(json.loads(line)) for line in _JSON_LINES.strip().splitlines())"
    )
    lines.append("")
    lines.append("BUGS: tuple[Bug, ...] = tuple(Bug(row[0], tuple(row[1]), *row[2:]) for row in _ROWS)")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rewrite tests/property/bug_registry.py.")
    parser.add_argument("--stats", action="store_true", help="Print the counts used by the report.")
    args = parser.parse_args()

    rows, stats = build_rows()
    target = REPO_ROOT / "tests" / "property" / "bug_registry.py"
    if args.write:
        target.write_text(render(rows, stats), encoding="utf-8")
        print(f"wrote {target.relative_to(REPO_ROOT)}")
    if args.stats or not args.write:
        for key in sorted(stats):
            print(f"{key:32} {stats[key]}")
        uncovered = [row for row in rows if row.status != PROPERTY_STATUS]
        print(f"{'uncovered_records':32} {len(uncovered)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
