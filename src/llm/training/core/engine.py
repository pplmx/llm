import sys
import time
from contextlib import AbstractContextManager, suppress
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from llm.data.base import BaseDataModule
from llm.runtime.checkpoint import collect_extra_state, load_extra_state
from llm.training.core.callbacks import Callback
from llm.training.core.config import Config
from llm.training.core.device_select import MIN_FREE_VRAM_BYTES, _cuda_usable_impl, select_cuda_index
from llm.training.core.distributed import broadcast_parameters
from llm.training.core.utils import CheckpointManager, DistributedManager, Logger, PerformanceMonitor
from llm.training.distributed import (
    allreduce_3d_dp_grads,
    allreduce_dp_grads,
    allreduce_pp_dp_grads,
    allreduce_zero_grads,
    clip_grad_norm_tp,
    is_fsdp,
    is_pp,
    is_pp3d,
    is_tp,
    model_for_checkpoint_io,
    pp_dp_layout,
    tp_dp_layout,
    wrap_model_for_training,
)
from llm.training.distributed.zero import ZeroOptimizer, ZeroStage2Optimizer
from llm.training.tasks.base_task import TrainingTask
from llm.utils.common import count_parameters

# Backward-compatible alias (previously defined here).
_MIN_FREE_VRAM_BYTES = MIN_FREE_VRAM_BYTES


def _cuda_usable(device_idx: int = 0) -> bool:
    """True only if a CUDA device is available *and* has allocatable VRAM.

    ``torch.cuda.is_available()`` can return True in containers that report
    CUDA devices but have 0 usable VRAM (CUDA OOM on first allocation).  Even
    a non-zero free-byte count can be misleading: the CUDA driver reserves
    context memory, so a device reporting only a few hundred MiB free will OOM
    on the first real tensor allocation.  This helper rejects such devices by
    requiring at least ``MIN_FREE_VRAM_BYTES`` of free VRAM on the specific
    device index that the caller intends to use.
    """
    return _cuda_usable_impl(device_idx, min_free_bytes=MIN_FREE_VRAM_BYTES)


class TrainingEngine:
    def __init__(
        self,
        config: Config,
        task: TrainingTask,
        rank: int,
        world_size: int,
        data_module: BaseDataModule,
        callbacks: list[Callback] | None = None,
        local_rank: int | None = None,
    ):
        # ``rank`` is the GLOBAL rank (identity, rank-0 gating, data sharding,
        # checkpoint ownership); the CUDA device index is the per-node LOCAL
        # rank when a multi-node launcher supplies it,
        # otherwise ``rank`` (single-node == local).
        self.config = config
        self.task = task
        self.rank = rank
        self.world_size = world_size

        if torch.cuda.is_available() and torch.cuda.device_count() > 0 and self.world_size > 0:
            # world_size > 0 is a proxy for intending to use GPUs if available.
            cuda_idx = self._resolve_cuda_index(local_rank)
            if cuda_idx is not None and _cuda_usable(cuda_idx):
                self.device = torch.device(f"cuda:{cuda_idx}")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        self.data_module = data_module

        self.logger = Logger(rank, config.logging)
        self.performance_monitor = PerformanceMonitor(rank, self.device)
        self.checkpoint_manager = CheckpointManager(config.checkpoint, rank, self.logger)
        self.callbacks = callbacks or []
        for callback in self.callbacks:
            callback.set_engine(cast(TrainingEngine, self))

        self._setup_components()

    def _resolve_cuda_index(self, local_rank: int | None) -> int | None:
        """CUDA index this rank must use, or ``None`` for the historical fallback.

        Once a process group exists the launcher has ALREADY bound each rank to
        its card (``DistributedManager.setup`` calls ``torch.cuda.set_device``
        before ``init_process_group``, because NCCL attaches the group to the
        current device). Re-deriving the card here from a fresh free-VRAM
        snapshot silently moved a rank off the device its process group was
        built on: measured on 4 free A100s, rank 0 bound ``cuda:0`` and then ran
        on ``cuda:3``. It also re-introduced the collision the coherent mapping
        exists to prevent, because each rank re-samples the inventory.

        So: honour the current device whenever a group is live. The free-VRAM
        preference still applies to the callers that legitimately own the
        choice — a single-process run, and tests that build an engine without a
        group.
        """
        if dist.is_available() and dist.is_initialized():
            return torch.cuda.current_device()
        local_idx = local_rank if local_rank is not None else self.rank
        cuda_idx = select_cuda_index(local_idx)
        if cuda_idx is None:
            return local_idx % torch.cuda.device_count()
        return cuda_idx

    def _register_task_callbacks(self) -> None:
        """Append and wire any task-supplied callbacks.

        Called after ``_setup_components`` so :meth:`build_model` has
        already applied feature gates (e.g. AdaLoRA layers) that the
        callbacks may need to introspect. We append *after* the
        constructor-passed callbacks so task callbacks run last in the
        ordered callback list.
        """
        for callback in self.task.build_callbacks():
            callback.set_engine(cast(TrainingEngine, self))
            self.callbacks.append(callback)
        self.training_start_time = time.time()
        self.should_stop_training = False
        self.global_step = 0
        # Monotonic count of micro-batches PROCESSED, distinct from
        # ``global_step`` (optimizer steps). With gradient accumulation the two
        # diverge by the accumulation factor, and keying per-batch telemetry on
        # ``global_step`` makes several batches share one x value — measured
        # with accum=2 over 5 batches: (batch_idx, global_step) came out
        # (0,0) (1,1) (2,1) (3,2) (4,3), i.e. only 4 distinct x values for 5
        # points, so one Batch/Loss sample silently overwrote another.
        self.batches_seen = 0

    def get_checkpoint_state(self) -> dict[str, Any] | None:
        """Persist the global optimizer-step counter across a resume.

        Without this, every resume restarts ``global_step`` at 0: a
        ``max_steps`` budget re-arms and trains a fresh full run on top of
        the completed steps, the AdaLoRA prune cadence restarts (and one
        round later can crash a resumed run when the reduced-effective-rank
        layers can't un-prune back up to ``init_rank``), and
        TensorBoard/LRScheduler x-indices duplicate across the resume
        boundary (deep-dive).
        """
        state: dict[str, Any] = {
            "engine.global_step": self.global_step,
            # ``batches_seen`` is the x index for every ``Batch/*`` scalar
            # (``callbacks.py``), and it advances per MICRO-batch. Not
            # persisting it made a resumed run restart the batch curve at 0, so
            # the pre-resume points were overwritten in TensorBoard — the chart
            # unusable for exactly the long runs resume exists for. Measured:
            # run 1 wrote x = 1..5, then a resumed run re-wrote x = 1..5 over
            # them. ``global_step``, the periodic-eval counter and the
            # early-stopping counter are all persisted; this one was missed.
            "engine.batches_seen": getattr(self, "batches_seen", 0),
        }
        # QAT wraps every target Linear in ``FakeQuantLinear`` whose ``bits``
        # live on the MODULE, not in the state dict — so a resume with a
        # different ``qat_bits`` loads cleanly and then computes something else
        # (measured: max |delta| 0.13 on the same weights at 4-bit vs 8-bit).
        # Record the signature so the mismatch is caught instead of silently
        # changing the model between runs.
        training_cfg = self.config.training
        if getattr(training_cfg, "use_qat", False):
            state["engine.qat_signature"] = {
                "bits": training_cfg.qat_bits,
                "quant_activation": training_cfg.qat_quant_activation,
                "target_modules": list(training_cfg.qat_target_modules or []),
            }
        # Same reasoning for PEFT: ``alpha`` / ``dropout`` / ``target_modules``
        # live on the wrapped layers or in the config, never in the state dict,
        # while ``lora_A``/``lora_B`` DO round-trip. Resuming with a different
        # alpha therefore loads cleanly and changes the model, since the
        # adapter's contribution is scaled by ``alpha / rank``.
        #
        # The resulting delta is NOT a fixed number, which is why none is
        # quoted: it scales with the trained adapter's magnitude. A freshly
        # created LoRA has ``lora_B`` zero-initialised, so alpha has no effect
        # at all (measured 0.0). A trained adapter does change the output, but
        # the size depends on the weights: on a vocab=64 hidden=32 2-layer
        # model with random 0.02-scaled factors, alpha 16 vs 64 differs by
        # 0.18-0.26 across seeds. The invariant that matters is only that
        # ``alpha`` is absent from the state dict, not any particular delta.
        peft_method = getattr(training_cfg, "peft_method", None)
        if peft_method:
            state["engine.peft_signature"] = {
                "method": peft_method,
                "kwargs": dict(getattr(training_cfg, "peft_kwargs", None) or {}),
            }
        # RNG state. ``DistributedManager.setup`` seeds ``42 + global_rank`` on
        # EVERY process start, so a resumed run restarted the random stream from
        # the beginning: the DataLoader shuffle replayed the SAME batches and
        # dropout re-drew the same masks. Measured -- with the seed reset, two
        # ``randperm(8)`` draws after a restart were identical to the first
        # run's, i.e. the resumed epochs re-trained on the orders already seen.
        # Persisting the RNG states makes the resumed draw continue where it
        # stopped instead of replaying.
        #
        # The CPU generator is always saved; the CUDA one only when a device is
        # present, because ``torch.cuda.get_rng_state`` raises on a CPU-only
        # build. Each is cloned and moved to the CPU so the tensor is
        # serializable and not a live view of the generator's internal state.
        rng_state: dict[str, Any] = {"cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            with suppress(RuntimeError):
                # Device present but unusable in this process: the CPU state is
                # still worth saving, so a partial record beats none.
                rng_state["cuda"] = torch.cuda.get_rng_state_all()
        state["engine.rng_state"] = rng_state
        return state

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        """Restore ``global_step`` from a checkpoint's merged extra_state.

        Called by ``load_extra_state`` during ``_setup_components`` — after
        ``_register_task_callbacks`` resets the counter to 0 — so the
        restored value wins and ``max_steps`` / AdaLoRA / logging cadences
        resume where they left off.
        """
        if not state:
            return
        restored = state.get("engine.global_step")
        if restored is not None:
            self.global_step = int(restored)

        # Continue the batch curve where it stopped. A checkpoint written before
        # this key existed keeps 0 — the old behaviour, not an error.
        restored_batches = state.get("engine.batches_seen")
        if restored_batches is not None:
            self.batches_seen = int(restored_batches)

        # Continue the saved random stream instead of replaying it. A checkpoint
        # written before this key existed simply has none, and the run keeps the
        # freshly-seeded stream — the old behaviour, not an error.
        saved_rng = state.get("engine.rng_state")
        if saved_rng is not None:
            cpu_state = saved_rng.get("cpu")
            if cpu_state is not None:
                torch.set_rng_state(cpu_state)
            cuda_states = saved_rng.get("cuda")
            if cuda_states is not None and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state_all(cuda_states)
                except RuntimeError:  # pragma: no cover - device count changed
                    self.logger.warning(
                        "Checkpoint holds CUDA RNG state for a different device count; "
                        "the resumed run continues from a freshly-seeded CUDA stream."
                    )

        saved_qat = state.get("engine.qat_signature")
        if saved_qat is not None:
            training_cfg = self.config.training
            current_qat = {
                "bits": training_cfg.qat_bits,
                "quant_activation": training_cfg.qat_quant_activation,
                "target_modules": list(training_cfg.qat_target_modules or []),
            }
            if saved_qat != current_qat:
                raise ValueError(
                    f"Checkpoint was trained with QAT {saved_qat} but this run configures {current_qat}. "
                    "The bits live on the quantizer modules, not in the state dict, so resuming would "
                    "silently change the model. Match the QAT settings or start a fresh run."
                )

        saved_peft = state.get("engine.peft_signature")
        if saved_peft is not None:
            training_cfg = self.config.training
            current_peft = {
                "method": getattr(training_cfg, "peft_method", None),
                "kwargs": dict(getattr(training_cfg, "peft_kwargs", None) or {}),
            }
            if saved_peft != current_peft:
                raise ValueError(
                    f"Checkpoint was trained with PEFT {saved_peft} but this run configures {current_peft}. "
                    "Hyper-parameters such as alpha/dropout are not stored in the state dict, so resuming "
                    "would silently change how the adapter is scaled. Match the PEFT settings or start a "
                    "fresh run."
                )

    def _run_callbacks(self, method_name: str, *args, **kwargs):
        for callback in self.callbacks:
            getattr(callback, method_name)(*args, **kwargs)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        """Log an evaluation/metrics dict at rank 0.

        Used by :class:`EvaluationCallback` to surface periodic evaluation
        results. Numeric values are formatted like the batch-stats log;
        non-numeric values (e.g. ``num_samples``) are included as-is.
        """
        if self.rank != 0 or not metrics:
            return
        parts: list[str] = []
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                parts.append(f"{key}: {value:.4f}")
            else:
                parts.append(f"{key}: {value}")
        self.logger.info("Evaluation metrics: " + " | ".join(parts))

    def _reduce_metric(self, tensor: torch.Tensor) -> torch.Tensor:
        """Sum-reduce a per-rank metric across ranks, then divide by the number
        of DISTINCT data shards it was computed from.

        ``DistributedManager.reduce_mean`` divides by the full world, which is
        wrong under pure TP where every rank sees the same data;
        the divisor is set in ``_setup_components`` — 1 for pure TP, the world
        size otherwise. A no-op for single-rank / pure-TP runs.
        """
        divisor = self._metric_reduce_divisor
        if divisor <= 1:
            return tensor
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / divisor
        return tensor

    def _setup_components(self):
        """Builds all necessary components for training from the task."""
        self.logger.info("Setting up training components...")

        # Build model and move to device
        model = self.task.build_model().to(self.device)
        if self.rank == 0:
            total, trainable = count_parameters(model)  # Use the utility function
            self.logger.info(f"🏗️  Model: {total:,} total params, {trainable:,} trainable")

        # Gradient checkpointing (r175 docs sweep HIGH): the key was shipped in
        # every sample config but mapped to NO field, so pydantic silently
        # dropped it and users got full-activation memory usage while believing
        # they had enabled checkpointing. Apply NOW — before broadcast/compile/
        # wrap — so PP stage replication (pipeline.py propagates the source
        # model's flag) and DDP/FSDP wrappers all observe the enabled setting.
        if self.config.optimization.gradient_checkpointing:
            enable_gc = getattr(model, "enable_gradient_checkpointing", None)
            if callable(enable_gc):
                enable_gc()
                self.logger.info("🧠 Gradient checkpointing enabled (optimization.gradient_checkpointing)")
            else:
                self.logger.warning(
                    "optimization.gradient_checkpointing=True but the model (%s) has no "
                    "enable_gradient_checkpointing(); the key is ignored for this task.",
                    type(model).__name__,
                )

        # DDP requires every rank to start from *identical* parameters.  Our
        # DistributedManager.setup seeds rank R's RNG with ``42 + R`` (so data
        # ordering differs per rank), which means a freshly built model also
        # RNG-initialises differently on each rank — and DDP only averages
        # *gradients*, it does not reconcile divergent weights.  Without an
        # explicit broadcast, a fresh multi-GPU run optimises a different
        # model per rank and never converges on the real loss.  Broadcast
        # rank 0's parameters now, before the model is wrapped or compiled.
        # (Resumed runs are already in sync via the shared checkpoint; this
        # broadcast is a cheap no-op for them.)
        broadcast_parameters(model)

        # Tasks that clone a frozen reference model inside ``build_model``
        # (e.g. :class:`~llm.training.tasks.dpo_task.DPOTask`) copy the
        # policy *before* the broadcast above, so their reference carries
        # each rank's own RNG-initialised weights. Sync it from rank 0 too,
        # otherwise multi-GPU DPO computes per-rank-divergent reference
        # logps and the loss is mathematically wrong.
        # Tasks that build their reference later (PPO deep-copies the
        # already-broadcast policy) expose no ``ref_model`` here and are
        # unaffected.
        ref_model = getattr(self.task, "ref_model", None)
        if ref_model is not None:
            broadcast_parameters(ref_model)

        # Compile model if enabled. Mode and dynamic-shape marking come from
        # OptimizationConfig (Finding AL). Default mode is "default" — the
        # previous hardcoded "reduce-overhead" used CUDA graphs, which is
        # incompatible with variable-length sequences and KV-cache eviction.
        # Users who want CUDA-graph capture can still opt in explicitly.
        #
        # TP v1 is NOT compiled: its correctness rests
        # on custom autograd Functions around raw collectives
        # (_BackwardAllReduce / _ForwardAllReduce) and an autograd-aware
        # logits all-gather; tracing those with torch.compile risks silent
        # miscompiles or graph-broken collectives. Correctness first; compile
        # over TP is a follow-up optimization. PP v1 is likewise NOT compiled:
        # the pipelining schedule drives the per-stage modules with silent
        # P2P send/recv ops that a compile graph must not capture.
        self.is_training_tp = self.config.distributed.parallel_strategy == "tp"
        # Single-rank PP is a no-op identity ("a 1-stage pipeline is the serial
        # model" — the wrap path returns the bare model untouched). Disabling
        # the PP branch here means the standard loop runs instead of dispatching
        # ``_pp_train_step`` on a model with no ``_pp`` tag (which crashed with
        # a raw AttributeError and a misleading "completed with inf" log — review
        # HIGH on).
        self.is_training_pp = self.config.distributed.parallel_strategy == "pp" and self.world_size > 1
        if self.config.distributed.parallel_strategy == "pp" and self.world_size <= 1:
            self.logger.info(
                "PP on a single rank is a no-op identity (a 1-stage pipeline IS the serial "
                "model); running the standard loop."
            )
        self.is_training_3d = self.config.distributed.parallel_strategy == "3d" and self.world_size > 1
        if self.config.distributed.parallel_strategy == "3d" and self.world_size <= 1:
            raise ValueError("parallel_strategy='3d' needs world_size > 1 (a 2-stage x N-TP grid)")
        self.is_training_zero = self.config.distributed.parallel_strategy == "zero" and self.world_size > 1
        # ADR-014: `zero_stage=2` shards gradients too. Parsed even for
        # world_size==1 (where both stages reduce to the plain optimizer) so the
        # configuration stays readable in logs.
        self.zero_stage = int(self.config.distributed.zero_stage) if self.is_training_zero else 1
        if self.config.distributed.parallel_strategy == "zero" and self.world_size <= 1:
            self.logger.info(
                "ZeRO on a single rank is a no-op identity (one rank IS the "
                "whole optimizer); running the standard loop."
            )
        if self.config.optimization.use_compile and (
            self.is_training_tp or self.is_training_pp or self.is_training_3d or self.is_training_zero
        ):
            strategy = (
                "TP"
                if self.is_training_tp
                else ("PP" if self.is_training_pp else ("3D" if self.is_training_3d else "ZeRO"))
            )
            self.logger.info(f"{strategy} v1 skips torch.compile (collective-autograd / P2P schedule); running eager.")
        if (
            self.config.optimization.use_compile
            and not (self.is_training_tp or self.is_training_pp or self.is_training_3d)
            and sys.version_info >= (3, 8)
        ):
            self.logger.info(
                f"🚀 Compiling model with torch.compile (mode={self.config.optimization.compile_mode!r})..."
            )
            compile_kwargs: dict[str, Any] = {"mode": self.config.optimization.compile_mode}
            if self.config.optimization.compile_dynamic is not None:
                compile_kwargs["dynamic"] = self.config.optimization.compile_dynamic
            try:
                model = torch.compile(model, **compile_kwargs)
            except (RuntimeError, TypeError, AttributeError) as e:
                self.logger.warning(f"torch.compile failed: {e}. Continuing without it.")

        # ``torch.compile`` may reassign ``model`` and confuse the type
        # checker about its concrete type; narrow it back before wrapping.
        if not isinstance(model, nn.Module):
            raise TypeError(f"build_model() must return an nn.Module, got {type(model).__name__}")
        self.model = wrap_model_for_training(
            model,
            parallel_strategy=self.config.distributed.parallel_strategy,
            device=self.device,
            world_size=self.world_size,
            # FSDP knobs. ``wrap_model_for_training`` has always accepted
            # these, and the config declares + documents all three, but the
            # engine never forwarded them — so `distributed.fsdp_mixed_precision`
            # / `fsdp_auto_wrap_min_params` / `fsdp_cpu_offload` in a YAML were
            # silently ignored and every FSDP run got the wrapper defaults.
            fsdp_mixed_precision=self.config.distributed.fsdp_mixed_precision,
            fsdp_auto_wrap_min_params=self.config.distributed.fsdp_auto_wrap_min_params,
            fsdp_cpu_offload=self.config.distributed.fsdp_cpu_offload,
            tp_size=self.config.distributed.tp_size,
            dp_size=self.config.distributed.dp_size,
            pp_size=self.config.distributed.pp_size,
            pp_n_microbatches=self.config.distributed.pp_n_microbatches,
        )

        self.use_standard_loop = self.task.uses_standard_training_loop()
        if self.is_training_zero and not self.use_standard_loop:
            raise ValueError(
                "parallel_strategy='zero' (ZeRO Stage-1) only supports standard-loop tasks in v1. "
                f"{type(self.task).__name__} uses a custom training loop."
            )
        if self.is_training_pp or self.is_training_3d:
            if not self.use_standard_loop:
                raise ValueError(
                    "parallel_strategy='pp'/'3d' only supports standard-loop tasks whose loss is the "
                    "pipeline's LM-shift+CE contract (LMTask family). "
                    f"{type(self.task).__name__} uses a custom training loop."
                )
            if not self.task.supports_pipeline_parallel():
                raise ValueError(
                    f"parallel_strategy='pp'/'3d' is incompatible with {type(self.task).__name__}: the "
                    "task's train_step passes inputs/attention-mask the pipeline stage forward "
                    "does not reproduce. Use a plain LanguageModelingTask for PP."
                )
            # The AMP dtype / GradScaler interaction must be judged AFTER
            # ``resolved_amp_dtype`` is known, so the actual PP+AMP refusal
            # lives further down (near the scaler construction).

        # Use data_module to get dataloaders. TP v1 replicated the batch to
        # every rank (each rank trains the SAME microbatches so column/row
        # partials and replicated-parameter gradients stay consistent). TP + data-parallel 2D shards the data
        # across data-parallel GROUPS instead: each DP group owns a disjoint
        # ``DistributedSampler`` shard, and every rank inside one TP group
        # still loads the SAME shard as its group (so the TP internals see
        # replicated data within the group); gradients are later averaged
        # across DP groups at the step boundary (``allreduce_dp_grads``).
        # PP v1 (pure pipeline) likewise replicates: every STAGE must consume
        # the SAME microbatch sequence, so all ranks load one replicated
        # shard (data_rank=0, data_world=1) and the schedule just pumps it.
        if self.is_training_tp and self.world_size > 1:
            _tp_size, data_world, data_rank, _tp_rank = tp_dp_layout(self.world_size, self.config.distributed.tp_size)
        elif self.is_training_pp and self.world_size > 1:
            # PURE PP (pp_size == world_size) replicates the data shard across
            # every stage (all stage ranks pump the same microbatch sequence
            # through the pipeline, so data_rank=0/data_world=1). PP +
            # data-parallel 2D instead shards the data per DP
            # group: each DP column owns a disjoint shard (pipelined within
            # the group), and gradients are averaged across DP groups at the
            # step boundary via ``allreduce_pp_dp_grads``.
            _pp_size, data_world, data_rank, _pp_rank = pp_dp_layout(self.world_size, self.config.distributed.pp_size)
        elif self.is_training_3d and self.world_size > 1:
            # '3d' (for dp=1 for dp>1): every STAGE must
            # consume the SAME microbatch sequence, so each rank loads its DP
            # COLUMN's shard (data_world = dp_size; all pp*tp ranks inside a
            # column replicate the same shard). dp_size==1 -> data_world=1
            # (one replicated shard, like pure PP).
            rt3 = cast(Any, self.model)._pp3d
            data_rank, data_world = rt3.data_rank, rt3.data_world
        else:
            # Single-rank TP is a no-op identity (mirrors the wrap path), so an
            # explicit tp_size > 1 config on a 1-GPU run must not be validated
            # as if a TP grid existed — it loads like any serial run.
            data_rank, data_world = self.rank, self.world_size
        # Metric-reduction divisor: ``DistributedManager.reduce_mean`` divides
        # by the full WORLD, which is the right denominator only when every
        # rank computed a DIFFERENT value — DDP/FSDP data shards, and TP+DP 2D
        # where each DP-group shard appears tp_size times so the world-average
        # equals the DP-group average. PURE TP (dp_size=1) instead has every
        # rank evaluate the SAME data and produce the SAME loss; dividing by
        # world deflates the logged train/val loss by world_size.
        # PURE PP bcast the last stage's loss to every other stage, so every
        # rank again holds the SAME value and world-size division recovers it.
        self._metric_reduce_divisor = 1 if (self.is_training_tp and data_world == 1) else self.world_size
        self.is_streaming = getattr(self.data_module, "is_streaming", False)
        self.dataloader, self.sampler = self.data_module.train_dataloader(data_rank, data_world)
        self.val_dataloader, self.val_sampler = self.data_module.val_dataloader(data_rank, data_world)

        if self.is_streaming and self.config.data.steps_per_epoch is None:
            raise ValueError("Streaming DataModules require data.steps_per_epoch to be set.")

        if self.use_standard_loop:
            if self.is_training_zero:
                # ZeRO Stage-1: each rank builds an optimizer over ONLY its owned
                # (round-robin) parameter shard, then all-gathers the updated
                # weights each step. ``build_optimizer_for`` routes the owned
                # subset through the task's own ``build_optimizer`` so all
                # hyperparameters/groups are preserved.
                zero_cls = ZeroStage2Optimizer if self.zero_stage == 2 else ZeroOptimizer
                self.optimizer = zero_cls(
                    lambda owned: self.task.build_optimizer_for(owned),
                    self.model.parameters(),
                    rank=self.rank,
                    world_size=self.world_size,
                )
            else:
                self.optimizer = self.task.build_optimizer(self.model)
            self.scheduler = self.task.build_scheduler(self.optimizer)
            self.criterion = self.task.build_criterion().to(self.device)
        else:
            self.optimizer = None
            self.scheduler = None
            self.criterion = None

        # Narrow the possibly-None standard-loop attributes: the standard
        # loop guarantees all three are set.
        if self.use_standard_loop and (self.optimizer is None or self.scheduler is None or self.criterion is None):
            raise RuntimeError("standard-loop components were not built")

        # Resolve 'auto' dtype
        self.resolved_amp_dtype = self.config.optimization.amp_dtype
        if self.resolved_amp_dtype == "auto":
            if self.device.type == "cuda":
                if torch.cuda.is_bf16_supported():
                    self.resolved_amp_dtype = "bfloat16"
                    self.logger.info("✨ Auto-detected BF16 support. Using bfloat16 for AMP.")
                else:
                    self.resolved_amp_dtype = "float16"
                    self.logger.info("✨ Auto-detected no BF16 support. Using float16 for AMP.")
            else:
                self.resolved_amp_dtype = "float32"
                self.logger.info("✨ Using float32 (no AMP) on CPU.")

        # BF16 typically doesn't need scaling
        use_scaler = (
            self.config.optimization.use_amp and self.device.type == "cuda" and self.resolved_amp_dtype == "float16"
        )
        self.scaler = torch.amp.GradScaler(enabled=use_scaler)

        # PP + AMP: only BF16 is viable. ScheduleGPipe computes
        # AND backprops the loss inside step(), so a GradScaler (float16 AMP)
        # cannot scale the loss before the schedule's backward — the update
        # would use unscaled fp16 gradients and diverge. BF16 needs no loss
        # scaling, so ``use_amp + amp_dtype in (auto, bfloat16)`` runs the
        # schedule's forward/backward inside bf16 autocast (the engine wraps
        # ``step``/``eval`` in ``_amp_context``); float16 is refused loudly.
        if (
            (self.is_training_pp or self.is_training_3d)
            and self.config.optimization.use_amp
            and self.resolved_amp_dtype == "float16"
        ):
            raise ValueError(
                "parallel_strategy='pp'/'3d' with use_amp=True requires bf16 (set amp_dtype='bfloat16'): "
                "the pipeline schedule computes AND backprops the loss inside step(), so a GradScaler "
                "(float16 AMP) cannot scale the loss before the schedule's backward. Use bf16 (no "
                "loss scaling) or fp32."
            )

        # ZeRO Stage-1: fp16 AMP is refused in v1 for
        # the same reason as PP — the GradScaler step must drive a plain
        # optimizer whose internals (unscale_/per-param-grad inspection) the
        # sharded ZeroOptimizer does not yet expose. BF16 (no loss scaling,
        # scaler disabled) and fp32 are fine.
        if self.is_training_zero and self.config.optimization.use_amp and self.resolved_amp_dtype == "float16":
            raise ValueError(
                "parallel_strategy='zero' with use_amp=True requires bf16 (set amp_dtype='bfloat16') or fp32: "
                "ZeRO Stage-1 v1 does not integrate with the fp16 GradScaler yet. Use bf16 or set use_amp=False."
            )

        # Task-supplied callbacks (e.g. AdaLoRA pruning) are wired last
        # so they see the wrapped, device-resident model.
        self._register_task_callbacks()

        model_to_load = model_for_checkpoint_io(self.model)

        if self.use_standard_loop:
            self.start_epoch, self.best_loss = self.checkpoint_manager.load_checkpoint(
                model_to_load,
                self.optimizer,
                self.scheduler,
                self.scaler,
                self.device,
                expected_model_config=self.config.model.model_dump(),
            )
            load_extra_state(
                self.checkpoint_manager.loaded_extra_state,
                self,
                self.data_module,
                self.task,
                *self.callbacks,
            )
        else:
            self.start_epoch = 0
            self.best_loss = float("inf")
            self.task.prepare_training(self)
            if self.config.checkpoint.resume_from_checkpoint:
                resume_optimizer = self.task.get_resume_optimizer()
                if resume_optimizer is None:
                    raise ValueError(
                        f"{type(self.task).__name__} must implement get_resume_optimizer() when resuming training."
                    )
                self.start_epoch, self.best_loss = self.checkpoint_manager.load_checkpoint(
                    model_to_load,
                    resume_optimizer,
                    None,
                    self.scaler,
                    self.device,
                    expected_model_config=self.config.model.model_dump(),
                )
                load_extra_state(
                    self.checkpoint_manager.loaded_extra_state,
                    self,
                    self.data_module,
                    self.task,
                    *self.callbacks,
                )

        # ``load_checkpoint`` only ever writes the POLICY (model_to_load).
        # Tasks that clone a frozen companion at build time — DPO's reference
        # model snapshots the *initial* policy in ``build_model``, BEFORE the
        # checkpoint is applied — must re-align that companion with the loaded
        # weights here, or a resumed run silently computes its training signal
        # against a random model (deep-dive Finding 1). Runs with
        # no resume apply a fresh random policy, so the task's own build-time
        # snapshot is already correct and the hook is a no-op for them.
        self.task.on_checkpoint_loaded(model_to_load)

        self.checkpoint_manager.best_loss = self.best_loss

    def _iter_training_batches(self):
        if self.is_streaming:
            data_iter = iter(self.dataloader)
            num_batches = self.config.data.steps_per_epoch
            if num_batches is None:
                raise RuntimeError("streaming requires data.steps_per_epoch")
            for batch_idx in range(num_batches):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # Corpus exhausted before the step budget: streaming
                    # pretraining cycles the corpus, so restart the source
                    # from the beginning and keep going.
                    dataset = self.dataloader.dataset
                    reset = getattr(dataset, "reset", None)
                    if reset is None:
                        raise RuntimeError(
                            "streaming dataloader exhausted before steps_per_epoch "
                            f"and its dataset ({type(dataset).__name__}) has no reset()"
                        ) from None
                    reset()
                    data_iter = iter(self.dataloader)
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        raise RuntimeError("streaming corpus is empty; nothing to train on") from None
                yield batch_idx, batch, num_batches
            return

        num_batches = len(self.dataloader)
        for batch_idx, batch in enumerate(self.dataloader):
            yield batch_idx, batch, num_batches

    def _amp_context(self) -> AbstractContextManager:
        """The autocast context for a model forward under AMP.

        ``resolved_amp_dtype`` is the resolved dtype ("float32" on CPU /
        no-AMP runs), and "float32" must NOT issue fp16 autocast — CPU
        autocast silently no-ops fp16 and would error if PyTorch hardens
        it; fp32 needs no autocast at all.

        Both the training forward and the validation forward use this, so
        backends that REQUIRE half precision (``flash_attn`` — the kernel
        rejects fp32) stay in autocast during validation too (surfaced by
        the TP+flash engine e2e: validation ran the flash forward in fp32
        and crashed).
        """
        amp_dtype = torch.float16
        amp_enabled = self.config.optimization.use_amp
        if self.resolved_amp_dtype == "bfloat16":
            amp_dtype = torch.bfloat16
        elif self.resolved_amp_dtype == "float32":
            amp_enabled = False
        return torch.autocast(device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype)

    def _pp_extract_inputs(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Pull ``input_ids`` / ``labels`` out of a training batch.

                Mirrors :meth:`llm.training.tasks.lm_task.LMTask.train_step`: a dict
                batch carries ``input_ids`` / ``labels`` keys, a tuple is
                ``(input_ids, labels)``. PP v1 only runs for the LMTask family (the
                task advertises ``supports_pipeline_parallel``), so this contract is
                normally guaranteed by the engine's setup guard — but the guard gates
                on the TASK, not the DATA MODULE, so a malformed batch is validated
                here and refused loudly rather than silently mis-binding a wider tuple
                (e.g. ``(input_ids, attention_mask, labels)`` would otherwise treat
                the mask as labels and train on a nonsense loss; review MEDIUM on
        ).
        """
        if isinstance(batch, dict):
            if "input_ids" not in batch or "labels" not in batch:
                raise ValueError(
                    f"PP batch dict must carry 'input_ids' and 'labels' keys, got {sorted(batch.keys())}. "
                    "A data module that yields richer batches (attention_mask etc.) is incompatible "
                    "with pipeline parallelism v1."
                )
            return batch["input_ids"], batch["labels"]
        if len(batch) != 2:
            raise ValueError(
                f"PP batch tuple must be exactly (input_ids, labels), got {len(batch)} elements. "
                "A data module that yields wider tuples (attention_mask, extra targets, ...) is "
                "incompatible with pipeline parallelism v1."
            )
        return batch[0], batch[1]

    def _pp_train_step(self, batch: Any) -> tuple[torch.Tensor, dict]:
        """Run one training mini-batch through the pipeline schedule.

        :meth:`ScheduleGPipe.step` chunks the batch (into ``n_microbatches``
        when configured) and drives every stage's forward AND
        backward (filling ``losses`` on the last stage — one entry per
        microbatch; the schedule normalises gradients by the microbatch count,
        so the optimisation step is unchanged by the chunking). The loss_fn
        folds the gradient-accumulation 1/accum_steps scale so the accumulated
        step gradient matches the serial loop's scaled_loss semantics. The
        MEAN of the per-microbatch losses (each scaled by 1/accum) is the
        batch loss; it is broadcast so every rank holds the same value for
        ``reduce_mean`` / ``save_best`` / EarlyStopping.
        """
        input_ids, labels = self._pp_extract_inputs(batch)
        runtime = cast(Any, self.model)._pp
        accum = self.config.optimization.gradient_accumulation_steps
        losses: list[Any] = []
        # PP AMP: the schedule's forward AND its internal backward
        # both run under the same autocast context, so the bf16 path applies
        # mixed precision to every stage. A no-op for fp32/CPU-auto.
        with self._amp_context():
            runtime.schedule.step(
                input_ids,
                target=labels,
                losses=losses,
                loss_kwargs={"criterion": self.criterion, "scale": accum},
            )
        # With n_microbatches=1, ``losses`` has one entry = the whole batch's
        # SCALED loss (raw/accum — the loss_fn folded in the accumulation
        # factor); with n_microbatches>1 each entry is one chunk's scaled loss
        # and the batch loss is their mean. Recover the RAW loss for logging /
        # save_best / callbacks so the PP path honours the same
        # contract as the serial loop.
        batch_loss = sum(losses) / len(losses) if losses else torch.tensor(0.0, device=self.device)
        local = batch_loss * accum
        loss = runtime.broadcast_loss(local)
        finite = bool(torch.isfinite(loss))
        metrics = {
            "loss": loss.item() if finite else 0.0,
            "ppl": torch.exp(loss).item() if finite and loss.item() < 20 else float("inf"),
        }
        return loss, metrics

    def _pp_validation_step(self, batch: Any) -> tuple[torch.Tensor, dict]:
        """Forward-only pipeline step for validation (``schedule.eval``)."""
        input_ids, labels = self._pp_extract_inputs(batch)
        runtime = cast(Any, self.model)._pp
        losses: list[Any] = []
        # ``eval`` keeps the stage forwards without backward; the last stage's
        # loss still lands in ``losses`` and is broadcast exactly like train.
        # The same autocast context as training applies.
        with self._amp_context():
            runtime.schedule.eval(
                input_ids,
                target=labels,
                losses=losses,
                loss_kwargs={"criterion": self.criterion, "scale": 1.0},
            )
        if runtime.stage_index == runtime.num_stages - 1 and not losses:
            # The schedule's loss contract for ``eval`` is a silent-pass-through
            # (``**kwargs`` into ``step``); if a torch minor release stops
            # filling ``losses`` here, a 0.0 val loss would broadcast and mask
            # the breakage (review LOW on). Fail loud.
            raise RuntimeError(
                "pipeline `eval` returned no per-microbatch losses on the last stage — the "
                "torch.distributed.pipelining loss contract may have changed."
            )
        batch_loss = sum(losses) / len(losses) if losses else torch.tensor(0.0, device=self.device)
        loss = runtime.broadcast_loss(batch_loss)
        metrics = {
            "val_loss": loss.item(),
            "val_ppl": torch.exp(loss).item() if loss.item() < 20 else float("inf"),
        }
        return loss, metrics

    def _pp3d_train_step(self, batch: Any) -> tuple[torch.Tensor, dict]:
        """Run one training mini-batch through the PP+TP schedule."""
        input_ids, labels = self._pp_extract_inputs(batch)
        runtime = cast(Any, self.model)._pp3d
        accum = self.config.optimization.gradient_accumulation_steps
        losses: list[Any] = []
        with self._amp_context():
            # The runtime folds the 1/accum_steps scale into its own loss, so
            # the accumulated step gradient matches the serial loop (same
            # contract as _pp_train_step).
            runtime.step(
                input_ids,
                target=labels,
                criterion=self.criterion,
                scale=accum,
                losses=losses,
            )
        batch_loss = sum(losses) / len(losses) if losses else torch.tensor(0.0, device=self.device)
        local = batch_loss * accum
        loss = runtime.broadcast_last_loss(local)
        finite = bool(torch.isfinite(loss))
        metrics = {
            "loss": loss.item() if finite else 0.0,
            "ppl": torch.exp(loss).item() if finite and loss.item() < 20 else float("inf"),
        }
        return loss, metrics

    def _pp3d_validation_step(self, batch: Any) -> tuple[torch.Tensor, dict]:
        """Forward-only PP+TP validation step."""
        input_ids, labels = self._pp_extract_inputs(batch)
        runtime = cast(Any, self.model)._pp3d
        evals: list[Any] = []
        with self._amp_context():
            runtime.eval(input_ids, target=labels, criterion=self.criterion, evals=evals)
        batch_loss = sum(evals) / len(evals) if evals else torch.tensor(0.0, device=self.device)
        loss = runtime.broadcast_last_loss(batch_loss)
        metrics = {
            "val_loss": loss.item(),
            "val_ppl": torch.exp(loss).item() if loss.item() < 20 else float("inf"),
        }
        return loss, metrics

    def _run_epoch(self, epoch: int) -> float:
        if self.optimizer is None or self.criterion is None:
            raise RuntimeError("standard-loop components are required")
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)
        self.model.train()
        self.performance_monitor.reset_epoch_stats()

        epoch_loss = 0.0
        accum_steps = self.config.optimization.gradient_accumulation_steps
        batch_count = 0
        # Grad-accumulation window micro-batch counter. Each loss is scaled
        # by 1/accum_steps, so a FULL window accumulates one global-batch's
        # average gradient at step time. When an epoch's tail is a partial
        # window (num_batches % accum_steps != 0) the forced final step
        # would otherwise carry only window_count/accum_steps of the intended
        # magnitude — a silent, step-to-step-varying effective-LR reduction
        # . We track the count and re-scale at step time.
        accum_counter = 0

        # Zero gradients at start of epoch
        self.optimizer.zero_grad(set_to_none=True)

        max_steps = self.config.training.max_steps
        for batch_idx, batch, num_batches in self._iter_training_batches():
            if max_steps > 0 and self.global_step >= max_steps:
                if self.rank == 0:
                    self.logger.info(f"Reached max_steps={max_steps}; stopping training.")
                break
            # Count only batches actually processed. ``num_batches`` is the
            # full-epoch length, so when ``max_steps`` truncates the last
            # epoch mid-way the average must divide by the processed count —
            # otherwise the partial epoch's avg_loss is deflated (which
            # corrupts save_best / EarlyStopping / ReduceLROnPlateau deep-dive).
            batch_count += 1
            self._run_callbacks("on_batch_start", epoch=epoch, batch_idx=batch_idx)
            batch_start_time = time.time()
            # Move batch to device. Non-tensor keys (integer lengths,
            # dataset indices, masks-as-lists) are preserved — silently
            # dropping them broke tasks that read batch metadata, with no way
            # to tell an absent key from a dropped one.
            if isinstance(batch, dict):
                batch = {
                    k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
            else:
                batch = tuple(t.to(self.device, non_blocking=True) for t in batch)

            if self.is_training_pp:
                # PP: the pipeline schedule already ran the stage-forward AND
                # stage-backward inside step(), and
                # the 1/accum_steps gradient-accumulation scale is folded into
                # the schedule's own loss — so there is NO separate backward
                # here (a second .backward() would double backprop) and no
                # ``scaled_loss`` to backprop.
                loss, metrics = self._pp_train_step(batch)
            elif self.is_training_3d:
                # '3d': the PPTPRuntime step does stage forward AND
                # backward + folds the 1/accum_steps scale into the loss, so
                # like PP there is no separate backward / scaled_loss here.
                loss, metrics = self._pp3d_train_step(batch)
            else:
                with self._amp_context():
                    loss, metrics = self.task.train_step(batch, self.model, self.criterion)
                    # Gradient-accum scaling: the RAW loss is what callbacks and
                    # logging should see; the scaled copy backprops.
                    scaled_loss = loss / accum_steps

            accum_counter += 1
            is_step_boundary = (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1 == num_batches)

            # DDP subtlety: interior accumulation micro-batches
            # must not trigger a gradient all-reduce — only the final boundary
            # backward synchronizes. All-reducing every micro-batch multiplies
            # cross-rank communication by accum_steps (the entire reason
            # ``no_sync()`` exists). Model may be the wrapped DDP module or a
            # plain module in single-process / CPU runs. The PP branch skips
            # this entirely — the schedule backpropped already.
            if self.is_training_pp or self.is_training_3d:
                pass
            elif isinstance(self.model, DistributedDataParallel) and not is_step_boundary:
                with self.model.no_sync():
                    self.scaler.scale(scaled_loss).backward()
            else:
                self.scaler.scale(scaled_loss).backward()

            # Perform optimization step every accum_steps or at end of epoch
            if is_step_boundary:
                self.scaler.unscale_(self.optimizer)
                if accum_counter != accum_steps:
                    # Partial final window (epoch tail): every loss was scaled
                    # by 1/accum_steps, so this step only accumulated
                    # `accum_counter/accum_steps` of a global batch. Re-scale
                    # the gradient to full-batch-average magnitude so the
                    # effective learning rate does not silently drop on
                    # partial windows.
                    _scale = accum_steps / accum_counter
                    for _param in self.model.parameters():
                        if _param.grad is not None:
                            _param.grad.mul_(_scale)
                accum_counter = 0
                # ``training.gradient_clip_val == 0`` means "no clipping" — the
                # documented convention, and what ``ppo.max_grad_norm`` already
                # does at its call site. Resolving it to ``inf`` here keeps every
                # branch below on ONE code path: torch still computes the total
                # norm (so a non-finite gradient still trips the step-skip guard
                # below) but the clip coefficient is always >= 1, so no gradient
                # is touched. Passing the 0 through instead multiplied every
                # gradient by zero — the step was skipped in effect while
                # ``global_step`` advanced, so training looked healthy and the
                # weights never moved.
                clip_val = self.config.training.gradient_clip_val
                effective_clip_val = float("inf") if clip_val <= 0 else clip_val
                # TP + data-parallel 2D: average gradients across
                # the data-parallel groups so replicated params and shard
                # copies converge to the true full-batch gradient. Runs AFTER
                # unscale_ + partial-window re-scaling (fp32 reduce, correct
                # scale) and ONLY at the step boundary — interior
                # gradient-accumulation microbatches must not sync (the same
                # rule the DDP no_sync() branch above enforces).
                # ``is_pp3d`` MUST precede ``is_tp``: a 3d stage is tagged
                # ``_pp3d`` AND ``_tp`` (``apply_tensor_parallel_stage`` sets
                # both). Taking the TP branch on a 3d stage silently skipped
                # the cross-DP-column averaging (``allreduce_3d_dp_grads``) —
                # the stage's ``_tp.dp_group`` is None, so ``allreduce_dp_grads``
                # was a no-op — and clipped on the local TP group instead of
                # the pipeline column, so DP columns trained on different data
                # diverged and each stage clipped by a different factor.
                # Mirrors the ordering in ``load_model_state_dict`` /
                # ``model_state_dict``.
                if is_pp3d(self.model):
                    # '3d': first average gradients over the
                    # data-parallel columns (no-op for dp_size==1), then do the
                    # column-aware global-norm clip — every rank in a column
                    # holds a DISJOINT TP-sharded stage, so the full norm is the
                    # sum over the pipeline column and each rank must clip by
                    # the SAME factor (mirrors the PP-aware clip).
                    allreduce_3d_dp_grads(self.model)
                    rt3 = cast(Any, self.model)._pp3d
                    clip_group = rt3.pp_group if rt3.pp_group is not None else dist.group.WORLD
                    grad_norm = clip_grad_norm_tp(
                        self.model,
                        effective_clip_val,
                        group=clip_group,
                    )
                elif is_tp(self.model):
                    allreduce_dp_grads(self.model)
                    # TP-aware global-norm clip: EVERY rank must use the FULL
                    # model's norm (all-reduced over the TP group), not its own
                    # shard's local norm, or each shard clips by a different
                    # factor and the replicated copies drift.
                    grad_norm = clip_grad_norm_tp(self.model, effective_clip_val)
                elif is_pp(self.model):
                    # PP + data-parallel 2D: average gradients
                    # across the strided DP group so identical stage copies on
                    # different data shards converge to the true full-batch
                    # gradient. A no-op for pure PP (no DP group). Then the
                    # PP-aware global-norm clip: each rank holds a DISJOINT
                    # stage, so the full-model norm is the sum over the whole
                    # pipeline group — ``clip_grad_norm_tp`` with an explicit
                    # group reduces squared norms over that group. One all-reduce; every rank clips its stage by
                    # the SAME full-model factor.
                    allreduce_pp_dp_grads(self.model)
                    grad_norm = clip_grad_norm_tp(
                        self.model,
                        effective_clip_val,
                        group=cast(Any, self.model)._pp.group,
                    )
                elif self.is_training_zero and self.zero_stage == 2:
                    # ZeRO Stage-2 (ADR-014): gradients are sharded, so the ORDER
                    # is reversed relative to Stage-1 — clip FIRST on the global
                    # norm while every rank still holds every gradient, THEN
                    # reduce and drop the non-owned ones. Clipping after the
                    # reduction (or per rank) would apply a different factor to
                    # each shard; measured 1.0000 vs 0.9383 for ranks whose
                    # gradients differ in scale.
                    #
                    # ``clip_gradients_globally`` returns the cross-rank norm; a
                    # non-finite value is the GradScaler skip signal exactly as in
                    # the other branches.
                    if not isinstance(self.optimizer, ZeroStage2Optimizer):  # pragma: no cover - guarded at build
                        raise RuntimeError("zero_stage=2 requires a ZeroStage2Optimizer")
                    # ``clip_gradients_globally`` documents ``<= 0`` as "no
                    # clipping" and refuses a non-finite max_norm, whereas the
                    # resolved ``effective_clip_val`` turns 0 into inf for the
                    # torch ``clip_grad_norm_`` branches (where inf is a
                    # no-op). Forward the raw setting here so the documented
                    # ``gradient_clip_val=0`` does not raise on the first step;
                    # the global norm is still computed for the finite guard.
                    grad_norm = self.optimizer.clip_gradients_globally(clip_val)
                    self.optimizer.reduce_gradients_to_owners()
                elif self.is_training_zero:
                    # ZeRO Stage-1: the model is a plain full
                    # copy (no DDP), so average the locally-summed gradients over
                    # the world group to get the true full-batch gradient before
                    # the sharded optimizer step. Runs only at the step boundary,
                    # after unscale_ / partial-window re-scaling. Once averaged,
                    # every rank holds the identical full gradient, so the plain
                    # global-norm clip applies a consistent factor on all ranks.
                    allreduce_zero_grads(self.model)
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), effective_clip_val)
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), effective_clip_val)
                # GradScaler silently skips the real parameter update when a
                # gradient is inf/NaN (found_inf, recorded during unscale_).
                # ``clip_grad_norm_`` computes its total norm from the same
                # unscaled gradients, so a non-finite ``grad_norm`` is exactly
                # the scaler's skip signal — detected here with zero extra
                # syncs. A skipped step must NOT advance
                # ``global_step`` (that counter drives max_steps and the
                # AdaLoRA prune cadence) and must NOT fire
                # ``on_optimizer_step`` — the AdaLoRA gradient-EMA would fold
                # ``|inf/NaN|`` into its running importance and stay
                # NaN-poisoned forever (``alpha * NaN = NaN``).
                step_skipped = not bool(torch.isfinite(grad_norm))
                if step_skipped and not self.scaler.is_enabled():
                    # No GradScaler protection (fp32/bf16/CPU): refusing the
                    # update ourselves keeps poisoned gradients out of the
                    # parameters instead of writing NaN weights.
                    pass
                else:
                    self.scaler.step(self.optimizer)
                # update() must still run on the skipped path: it advances the
                # scaler's internal stage machine and decays the loss scale.
                self.scaler.update()
                if not step_skipped:
                    # Fire ``on_optimizer_step`` BEFORE zero_grad so
                    # gradient-reading observers (AdaLoRA EMA tracker) get
                    # the real gradients, not the post-zero zeros.
                    self._run_callbacks("on_optimizer_step", epoch=epoch, batch_idx=batch_idx)
                self.optimizer.zero_grad(set_to_none=True)
                if not step_skipped:
                    self.global_step += 1
            else:
                # Interior micro-step of a gradient-accumulation window: no
                # optimizer step, so no clipping happened and no gradient norm
                # was computed. There is no value to report — a ``0.0``
                # placeholder is worse than nothing, because 0.0 is a REAL
                # possible norm and reads as "the gradients vanished". Measured
                # with accum=2 over 5 batches: the collected norms were
                # [0.0, 1.1013, 0.0, 0.7844, 1.1946] — two of five were the
                # injected placeholder, and the batch log printed
                # "Grad Norm: 0.00" for 40% of its lines.
                grad_norm = None

            # ``loss`` here is the RAW micro-batch loss (the accum scaling only
            # went into ``scaled_loss`` for backprop), so step-end callbacks
            # and epoch aggregation see the true value even under gradient
            # accumulation.
            #
            # ``batches_seen`` advances per MICRO-batch, so per-batch telemetry
            # gets a unique x value even when several batches share one
            # ``global_step`` under gradient accumulation.
            self.batches_seen += 1
            self._run_callbacks("on_train_step_end", epoch=epoch, batch_idx=batch_idx, loss=loss, metrics=metrics)

            batch_loss = metrics.get("loss", loss.item())  # raw loss from the task
            epoch_loss += batch_loss

            # Performance monitoring
            self.performance_monitor.log_batch_time(time.time() - batch_start_time)
            self.performance_monitor.log_loss(batch_loss)
            if grad_norm is not None:
                # Only step boundaries produced a norm; interior micro-steps
                # deliberately contribute nothing (see above).
                self.performance_monitor.log_gradient_norm(grad_norm.item())

            if (batch_idx + 1) % self.config.logging.log_interval == 0 and self.rank == 0:
                self._log_batch_stats(
                    epoch,
                    batch_idx,
                    num_batches,
                    metrics,
                    grad_norm=grad_norm,
                    batch_time=time.time() - batch_start_time,
                )
            self._run_callbacks("on_batch_end", epoch=epoch, batch_idx=batch_idx)

        # an empty training epoch must never silently return
        # 0.0 — save_best/EarlyStopping/ReduceLROnPlateau would treat that as
        # a perfect loss and persist a garbage checkpoint. A zero-batch epoch
        # (drop_last on a tiny multi-GPU corpus, or a custom loader that
        # yields nothing) is always a configuration error: fail loudly.
        if batch_count == 0:
            raise RuntimeError(
                "training epoch produced 0 batches: the dataloader is empty "
                "(e.g. DistributedSampler drop_last left every rank with no "
                "samples on a corpus smaller than the replica count). Refusing "
                "to treat an empty epoch as a 0.0 loss."
            )

        loss_tensor = torch.tensor(epoch_loss / batch_count, device=self.device)
        global_avg_loss = self._reduce_metric(loss_tensor).item()

        return global_avg_loss

    def _run_validation_epoch(self, epoch: int) -> float | None:
        if self.criterion is None:
            raise RuntimeError("standard-loop components are required")
        self._run_callbacks("on_validation_start", epoch=epoch)
        self.model.eval()  # Set model to evaluation mode
        self.performance_monitor.reset_epoch_stats()

        val_loss = 0.0
        # Use val_dataloader if available, otherwise skip validation
        if self.val_dataloader is None:
            self.logger.warning("Validation dataloader not provided. Skipping validation.")
            self._run_callbacks("on_validation_end", epoch=epoch, logs={"val_loss": None})
            return None

        if self.val_sampler:  # Set epoch for validation sampler if it exists
            self.val_sampler.set_epoch(epoch)

        num_batches = len(self.val_dataloader)
        if num_batches == 0:
            # An empty validation split is not an error — skip validation
            # instead of dividing by zero below.
            self.logger.warning("Validation dataloader is empty. Skipping validation.")
            self._run_callbacks("on_validation_end", epoch=epoch, logs={"val_loss": None})
            return None

        with torch.no_grad():  # Disable gradient calculations
            for batch_idx, batch in enumerate(self.val_dataloader):
                # Move batch to device. Preserve non-tensor keys (
                # mirrors the training loop).
                if isinstance(batch, dict):
                    batch = {
                        k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }
                else:
                    batch = tuple(t.to(self.device, non_blocking=True) for t in batch)

                # Validation runs under the SAME AMP autocast as training
                #: backends that require half precision
                # (flash_attn kernel rejects fp32) must not run the
                # validation forward in fp32. PP v1 is fp32-only and uses the
                # forward-only pipeline schedule (``schedule.eval``) instead.
                if self.is_training_pp:
                    loss, metrics = self._pp_validation_step(batch)
                elif self.is_training_3d:
                    loss, metrics = self._pp3d_validation_step(batch)
                else:
                    with self._amp_context():
                        loss, metrics = self.task.validation_step(batch, self.model, self.criterion)

                batch_loss = metrics.get("loss", loss.item())
                val_loss += batch_loss

                # Performance monitoring (optional for validation)
                self.performance_monitor.log_loss(batch_loss)

                if (batch_idx + 1) % self.config.logging.log_interval == 0 and self.rank == 0:
                    self._log_batch_stats(epoch, batch_idx, num_batches, metrics)  # Reuse log_batch_stats

        loss_tensor = torch.tensor(val_loss / num_batches, device=self.device)
        global_avg_loss = self._reduce_metric(loss_tensor).item()
        self._run_callbacks("on_validation_end", epoch=epoch, logs={"val_loss": global_avg_loss})

        return global_avg_loss

    def _log_batch_stats(self, epoch, batch_idx, num_batches, metrics, *, grad_norm=None, batch_time=None):
        if self.optimizer is None:
            raise RuntimeError("standard-loop components are required")
        lr = self.optimizer.param_groups[0]["lr"]
        mem_alloc, mem_cached = self.performance_monitor.get_current_gpu_memory()
        # ``grad_norm`` is the norm THIS batch produced, passed in by the caller.
        # Reading ``gradient_norms[-1]`` instead was wrong twice over: an interior
        # micro-step has no norm of its own, so the history either had an injected
        # ``0.0`` placeholder (printed as a genuine "Grad Norm: 0.00") or, once
        # the placeholder was removed, the PREVIOUS step's norm, which read as if
        # the current batch had measured it. ``n/a`` is the honest answer when
        # this batch took no optimizer step.
        # ``batch_time`` is THIS batch's duration. It used to come from
        # ``get_avg_batch_time()``, a running mean over the whole epoch, under a
        # label that reads as a per-batch figure: measured over 5 batches whose
        # real times were 319.1 / 2.6 / 1.5 / 1.5 / 1.5 ms, the log printed
        # 319.1 / 160.9 / 107.7 / 81.2 / 65.2 ms — a steadily "improving" curve
        # that was really the warm-up batch being averaged away.
        #
        # ``None`` when the caller did not measure one (the validation loop
        # reuses this helper but never timed its batches), which then prints
        # n/a instead of a training-phase average masquerading as a validation
        # timing.

        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])

        grad_norm_str = "n/a" if grad_norm is None else f"{grad_norm:.2f}"
        batch_time_str = "n/a" if batch_time is None else f"{batch_time * 1000:.1f}ms"
        log_msg = (
            f"Epoch {epoch + 1:2d} | Batch {batch_idx + 1:4d}/{num_batches} | "
            f"{metrics_str} | Grad Norm: {grad_norm_str} | "
            f"LR: {lr:.6f} | B-Time: {batch_time_str} | "
            f"Mem: {mem_alloc:.2f}/{mem_cached:.2f} GB"
        )
        self.logger.info(log_msg)

    def run(self):
        self._run_callbacks("on_train_start")
        if self.rank == 0:
            self.logger.info("🎉 Starting training...")

        if not self.use_standard_loop:
            try:
                self.task.run_training(self)
            except Exception as e:
                self._run_callbacks("on_exception", exception=e)
                raise
            finally:
                if self.rank == 0:
                    total_time = time.time() - self.training_start_time
                    self.logger.info(f"✅ Training completed in {total_time / 3600:.2f} hours.")
                self._run_callbacks("on_train_end")
            return

        try:
            if self.optimizer is None:
                raise RuntimeError("standard-loop components are required")
            for epoch in range(self.start_epoch, self.config.training.epochs):
                self._run_callbacks("on_epoch_start", epoch=epoch)
                # A stop requested during ``on_epoch_start`` means "skip this
                # epoch entirely": break before any training runs (the previous
                # epoch was committed at the bottom of its iteration).
                if self.should_stop_training:
                    if self.rank == 0:
                        self.logger.info(f"Training stopped early at epoch {epoch + 1} by EarlyStopping callback.")
                    break

                epoch_start_time = time.time()
                avg_loss = self._run_epoch(epoch)
                val_loss = None
                if self.config.training.run_validation:
                    val_loss = self._run_validation_epoch(epoch)

                # Capture the LR the epoch ACTUALLY trained at, BEFORE advancing
                # the scheduler. Reading it afterwards reports the NEXT epoch's
                # LR: ``get_last_lr()`` returns whatever the last ``step()``
                # produced. Measured with warmup_epochs=3 over 10 epochs —
                # epoch 0 trained at 1.0e-07 while the summary printed 3.3e-02
                # (five orders of magnitude out), and the final epoch printed
                # 0.0 because the scheduler had already reached the end.
                epoch_lr = self.optimizer.param_groups[0]["lr"]
                if self.scheduler:
                    # ReduceLROnPlateau needs the metric, others don't
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(
                            val_loss if val_loss is not None else avg_loss
                        )  # Use val_loss for scheduler if available
                    else:
                        self.scheduler.step()

                DistributedManager.barrier()

                if self.rank == 0:
                    epoch_time = time.time() - epoch_start_time
                    lr = epoch_lr
                    peak_mem = self.performance_monitor.get_peak_gpu_memory()
                    self.logger.info("-" * 80)
                    log_msg = (
                        f"Epoch {epoch + 1:2d}/{self.config.training.epochs} SUMMARY | Train Loss: {avg_loss:.4f} | "
                    )
                    if val_loss is not None:
                        log_msg += f"Val Loss: {val_loss:.4f} | "
                    log_msg += f"LR: {lr:.6f} | Time: {epoch_time:.2f}s | Peak Mem: {peak_mem:.2f} GB"
                    self.logger.info(log_msg)
                    self.logger.info("-" * 80)

                # Collect extra state on ALL ranks before the rank-0 save gate:
                # streaming DataModules gather per-rank shard cursors
                # collectively (all_gather_object) so the checkpoint persisted
                # by rank 0 holds every rank's resume cursor. Calling this only
                # on rank 0 would drop all other shards (silent re-training
                # from line 0 on resume) and would deadlock any collective.
                extra_state = collect_extra_state(self, self.data_module, self.task, *self.callbacks)

                # FSDP's FULL_STATE_DICT state_dict(), the TP full-state-dict
                # gather AND the PP cross-stage gather are cross-rank
                # collectives: EVERY rank
                # must enter them via save_checkpoint or rank 0 blocks forever
                # on the gather. Non-rank-0 ranks enter and discard; only rank
                # 0 writes and fires the callback. ZeRO joins this set for the
                # same reason: its optimizer state is sharded across ranks, so
                # the payload it persists is gathered collectively.
                if (
                    self.rank == 0
                    or is_fsdp(self.model)
                    or is_tp(self.model)
                    or is_pp(self.model)
                    or is_pp3d(self.model)
                    or self.is_training_zero
                ):
                    # Save checkpoint based on validation loss if available, otherwise training loss
                    metric_for_checkpoint = val_loss if val_loss is not None else avg_loss
                    self.checkpoint_manager.save_checkpoint(
                        epoch,
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        self.scaler,
                        metric_for_checkpoint,
                        extra_state=extra_state,
                        model_config=self.config.model.model_dump(),
                    )
                if self.rank == 0:
                    self._run_callbacks("on_save_checkpoint", epoch=epoch)

                # ``epoch_lr`` is the LR this epoch TRAINED at — captured before
                # the scheduler advance above. Callbacks run after that advance,
                # so reading ``scheduler.get_last_lr()`` there would write the
                # NEXT epoch's LR to TensorBoard (the same off-by-one the epoch
                # summary had).
                logs = {"avg_loss": avg_loss, "lr": epoch_lr}
                if val_loss is not None:
                    logs["val_loss"] = val_loss
                self._run_callbacks("on_epoch_end", epoch=epoch, logs=logs)

                # Re-check the stop flag AFTER the epoch's scheduler step,
                # checkpoint save and epoch-end callbacks:
                # EarlyStopping fires in ``on_epoch_end`` (it was only
                # examined at the next loop top, spawning a full extra epoch),
                # and a stop set during ``on_validation_end`` / a step must
                # still commit the current epoch (the old mid-loop check ran
                # before scheduler/save and silently dropped its checkpoint).
                if self.should_stop_training:
                    if self.rank == 0:
                        self.logger.info(f"Training stopped early after epoch {epoch + 1} by EarlyStopping callback.")
                    break

                # Check max_steps AFTER checkpoint save + epoch-end callbacks
                # so the checkpoint for the current epoch is persisted even
                # when max_steps is hit mid-epoch.  Moving this before the
                # save would silently drop the checkpoint (verified by
                # test_dpo_runs_and_saves_checkpoint).
                if self.config.training.max_steps > 0 and self.global_step >= self.config.training.max_steps:
                    if self.rank == 0:
                        self.logger.info(f"Reached max_steps={self.config.training.max_steps}; training complete.")
                    break

        except Exception as e:
            self._run_callbacks("on_exception", exception=e)
            raise

        finally:
            if self.rank == 0:
                total_time = time.time() - self.training_start_time
                self.logger.info(f"✅ Training completed in {total_time / 3600:.2f} hours on {self.world_size} GPUs.")
                self.logger.info(f"🌟 Best loss achieved: {self.checkpoint_manager.best_loss:.4f}")
            self._run_callbacks("on_train_end")
