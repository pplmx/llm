from __future__ import annotations

import operator
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import torch

from llm.core.adalora import AdaLoRAGradientEMA, prune_adalora
from llm.runtime.checkpoint import CheckpointContributor

if TYPE_CHECKING:
    # ``SummaryWriter`` is only used as a type annotation and lazily imported
    # at runtime below — ``tensorboard`` is an optional dependency
    # (the ``[logging]`` extra) that core training must not require.
    from torch.utils.tensorboard import SummaryWriter


if TYPE_CHECKING:
    # Import the real TrainingEngine for annotations only. ``from __future__
    # import annotations`` keeps the annotations as strings, so this never
    # creates a runtime circular import.
    from llm.training.core.engine import TrainingEngine

    callbacks: list[Any]
    dataloader: Any
    should_stop_training: bool = False

    def log_metrics(self, metrics: dict[str, Any]) -> None: ...


class Callback(CheckpointContributor):
    """
    Base class for creating callbacks in the training engine.

    Callbacks are functions that the training engine will call at various points
    during training (e.g., at the start of training, at the end of an epoch, etc.).

    Subclasses that hold recoverable state (e.g. the AdaLoRA gradient-EMA
    tracker) override :meth:`get_checkpoint_state` and
    :meth:`load_checkpoint_state`. The engine folds callback state into
    the checkpoint ``extra_state`` automatically.
    """

    def __init__(self):
        self._engine: TrainingEngine | None = None

    @property
    def engine(self) -> TrainingEngine:
        """The :class:`TrainingEngine` instance (set via :meth:`set_engine`).

        Raises ``RuntimeError`` if accessed before ``set_engine`` is called.
        The type checker sees ``TrainingEngine`` (not ``TrainingEngine | None``)
        because the property always returns or raises.
        """
        if self._engine is None:
            raise RuntimeError("set_engine() must be called before accessing engine")
        return self._engine

    def get_checkpoint_state(self) -> dict[str, Any] | None:
        """Return state to merge into the checkpoint ``extra_state``.

        Default: nothing. Override in subclasses that hold recoverable
        state (AdaLoRA EMA tracker, curriculum schedules, ...).
        """
        return None

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        """Restore state from a checkpoint ``extra_state`` fragment.

        Default: no-op. The same fragment is shared across all
        checkpoint contributors; subclasses should look up their own
        namespaced key rather than consuming the whole dict.
        """
        return None

    def set_engine(self, engine: TrainingEngine):
        """Called by the TrainingEngine to provide a reference to itself."""
        self._engine = engine

    def on_train_start(self, logs: dict[str, Any] | None = None):
        """Called at the beginning of training."""
        pass

    def on_train_end(self, logs: dict[str, Any] | None = None):
        """Called at the end of training."""
        pass

    def on_epoch_start(self, epoch: int, logs: dict[str, Any] | None = None):
        """Called at the beginning of an epoch."""
        pass

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None):
        """Called at the end of an epoch."""
        pass

    def on_batch_start(self, epoch: int, batch_idx: int, logs: dict[str, Any] | None = None):
        """Called at the beginning of a batch."""
        pass

    def on_batch_end(self, epoch: int, batch_idx: int, logs: dict[str, Any] | None = None):
        """Called at the end of a batch."""
        pass

    def on_train_step_end(
        self,
        epoch: int,
        batch_idx: int,
        loss: torch.Tensor,
        metrics: dict[str, Any],
        logs: dict[str, Any] | None = None,
    ):
        """Called after the train_step (forward/backward/optimizer.step) is completed for a batch."""
        pass

    def on_optimizer_step(self, epoch: int, batch_idx: int, logs: dict[str, Any] | None = None):
        """Called after ``optimizer.step()`` but **before** ``optimizer.zero_grad()``.

        Use this hook to read parameter gradients that the next
        ``zero_grad`` call would clear — e.g. AdaLoRA's gradient-EMA
        tracker. The default is a no-op so existing callbacks are
        unaffected.
        """
        pass

    def on_validation_start(self, epoch: int, logs: dict[str, Any] | None = None):
        """Called at the beginning of validation phase."""
        pass

    def on_validation_end(self, epoch: int, logs: dict[str, Any] | None = None):
        """Called at the end of validation phase."""
        pass

    def on_save_checkpoint(self, epoch: int, logs: dict[str, Any] | None = None):
        """Called before saving a checkpoint."""
        pass

    def on_exception(self, exception: Exception, logs: dict[str, Any] | None = None):
        """Called when an exception occurs during training."""
        pass


class MetricsLogger(Callback):
    """
    A simple callback to log metrics at the end of each epoch.
    """

    @override
    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None):
        if self.engine.rank == 0 and logs:
            log_message = f"Epoch {epoch + 1} Metrics: "
            for key, value in logs.items():
                if isinstance(value, int | float):
                    log_message += f"{key}: {value:.4f} | "
                else:
                    log_message += f"{key}: {value} | "
            self.engine.logger.info(log_message.strip(" |"))


class EarlyStopping(Callback):
    """
    Callback for early stopping training if a monitored metric does not improve.

    Args:
        monitor (str): Quantity to be monitored. Default: 'val_loss'.
        min_delta (float): Minimum change in the monitored quantity to qualify as an improvement. Default: 0.0.
        patience (int): Number of epochs with no improvement after which training will be stopped. Default: 0.
        mode (str): One of {'auto', 'min', 'max'}. In 'min' mode, training will stop when the quantity
                    monitored has stopped decreasing; in 'max' mode it will stop when the quantity
                    monitored has stopped increasing. Default: 'auto'.
        verbose (bool): Verbosity mode. Default: True.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        min_delta: float = 0.0,
        patience: int = 0,
        mode: str = "auto",
        verbose: bool = True,
    ):
        super().__init__()
        self.monitor = monitor
        self._min_delta = min_delta
        self.min_delta = min_delta
        self.patience = patience
        self.verbose = verbose
        self.wait = 0
        self.stopped_epoch = 0
        self.best_value = None
        self.mode = mode
        self._resumed = False
        self._check_mode()

    def _check_mode(self):
        """Resolve ``monitor_op`` and the sign of ``min_delta`` from the mode.

        Idempotent: it derives the sign from the ORIGINAL ``_min_delta`` each
        time instead of mutating ``self.min_delta`` in place. The old version
        did ``self.min_delta *= -1``, so a second call flipped the sign back
        (measured: -0.1 -> +0.1 -> -0.1) and early stopping silently compared
        against the wrong threshold. Only ``__init__`` calls it today, but the
        in-place mutation makes any future re-resolve (e.g. after restoring a
        recipe) quietly wrong.
        """
        if self.mode not in ["auto", "min", "max"]:
            raise ValueError(f"EarlyStopping mode {self.mode} is unknown, 'auto', 'min' or 'max'.")
        if self.mode == "min" or (self.mode == "auto" and "loss" in self.monitor):
            self.monitor_op = operator.lt
            self.min_delta = -self._min_delta
            return
        self.monitor_op = operator.gt
        self.min_delta = self._min_delta

    @override
    def get_checkpoint_state(self) -> dict[str, Any] | None:
        """Persist the patience counter and best value across a resume.

        Without this the patience counter restarts from scratch on every
        resume: a run that had almost exhausted its patience keeps training
        full epochs instead of stopping soon.
        """
        return {
            "early_stopping": {
                "wait": self.wait,
                "stopped_epoch": self.stopped_epoch,
                "best_value": self.best_value,
            }
        }

    @override
    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        """Restore patience/best from a resumed checkpoint.

        Sets ``_resumed`` so the subsequent ``on_train_start`` (which fires
        after ``load_extra_state`` in the engine's init-then-run sequence)
        does NOT clobber the restored counter back to a fresh start.
        """
        if not state:
            return
        stored = state.get("early_stopping")
        if stored is None:
            return
        self._resumed = True
        self.wait = int(stored.get("wait", self.wait))
        self.stopped_epoch = int(stored.get("stopped_epoch", self.stopped_epoch))
        if stored.get("best_value") is not None:
            self.best_value = stored["best_value"]

    @override
    def on_train_start(self, logs: dict[str, Any] | None = None):
        # On a fresh run start from zero; on a resume keep the restored
        # patience/best so a run that has almost stopped keeps the pressure.
        if not self._resumed:
            self.wait = 0
            self.stopped_epoch = 0
            self.best_value = None
        if self.verbose and self.engine.rank == 0:
            self.engine.logger.info(f"EarlyStopping: Monitoring '{self.monitor}' with patience {self.patience}.")

    @override
    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None):
        if logs is None:
            return
        current = logs.get(self.monitor)
        if current is None:
            if self.verbose and self.engine.rank == 0:
                self.engine.logger.warning(
                    f"EarlyStopping: Metric '{self.monitor}' not found in logs. Skipping early stopping check."
                )
            return

        if self.best_value is None:
            self.best_value = current
        elif self.monitor_op(current - self.min_delta, self.best_value):
            self.best_value = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.engine.should_stop_training = True
                if self.verbose and self.engine.rank == 0:
                    self.engine.logger.info(
                        f"EarlyStopping: Training stopped early at epoch {epoch + 1} due to no improvement in '{self.monitor}'."
                    )


class TensorBoardLogger(Callback):
    """
    Callback to log metrics to TensorBoard.
    """

    def __init__(self, log_dir: str = "runs"):
        super().__init__()
        self.log_dir = log_dir
        self.writer: SummaryWriter | None = None

    @override
    def on_train_start(self, logs: dict[str, Any] | None = None):
        if self.engine.rank == 0:
            # ``self.log_dir`` is the FULL destination: the caller (train.py)
            # already passes ``config.logging.log_dir``. Appending
            # ``config.logging.log_dir`` again doubled the path component
            # (``logs/logs``) and the writer landed in the wrong tree
            # .
            log_path = Path(self.log_dir)
            try:
                self.writer = self._make_writer(log_path)
            except ImportError:
                # ``tensorboard`` is an OPTIONAL extra (``[logging]``) while
                # this callback is wired unconditionally by ``train.py`` — so a
                # plain `llm train` on a default install used to abort the run
                # in ``on_train_start`` before the first batch. Degrade to
                # no-TensorBoard with a one-line hint (the same
                # no-op-with-a-warning contract ``llm.data.dvc`` uses for its
                # optional backend) instead of failing the training run.
                self.writer = None
                self.engine.logger.warning(
                    "TensorBoard logging disabled — tensorboard is not installed. "
                    "Install with `uv sync --extra logging` (or `pip install 'llm[logging]'`) to enable it."
                )
                return
            self.engine.logger.info(f"TensorBoard: Logging to {log_path}")

    @staticmethod
    def _make_writer(log_path: Path) -> SummaryWriter:
        """Lazily import ``tensorboard`` and build a ``SummaryWriter``.

        ``tensorboard`` is an optional dependency (the ``[logging]`` extra).
        Importing it eagerly at module load would make the entire training
        module — including unrelated callbacks like
        :class:`EvaluationCallback` — fail on hosts without it. The import is
        deferred to here so the failure only happens when TensorBoard
        logging is actually requested, with an actionable install hint.
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise ImportError(
                "tensorboard is an optional training dependency. Install with `pip install 'llm[logging]'`."
            ) from exc
        return SummaryWriter(log_path)

    @override
    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None):
        if self.engine.rank == 0 and self.writer and logs:
            for key, value in logs.items():
                if isinstance(value, int | float):
                    self.writer.add_scalar(f"Epoch/{key}", value, epoch)
            # Log learning rate when the engine owns an optimizer/scheduler.
            # Custom-loop tasks (PPO/RLHF) keep their optimizers inside the
            # trainer, so neither is set here — skip the LR scalar instead of
            # raising (the engine validates the standard-loop
            # contract at setup, so a missing optimizer is only legal for
            # custom loops).
            # Prefer the LR the epoch actually trained at, which the engine puts
            # in ``logs`` before the scheduler advance. Falling back to
            # ``scheduler.get_last_lr()`` reports the NEXT epoch's LR: callbacks
            # fire after ``scheduler.step()``, so with warmup the first epoch's
            # scalar was 3.3e-02 while training used 1.0e-07.
            if "lr" in logs:
                self.writer.add_scalar("Epoch/LearningRate", logs["lr"], epoch)
            elif self.engine.scheduler:
                lr = self.engine.scheduler.get_last_lr()[0]
                self.writer.add_scalar("Epoch/LearningRate", lr, epoch)
            elif self.engine.optimizer is not None:
                lr = self.engine.optimizer.param_groups[0]["lr"]
                self.writer.add_scalar("Epoch/LearningRate", lr, epoch)

    @override
    def on_train_step_end(
        self,
        epoch: int,
        batch_idx: int,
        loss: torch.Tensor,
        metrics: dict[str, Any],
        logs: dict[str, Any] | None = None,
    ):
        if self.engine.rank == 0 and self.writer:
            # Use the engine's own counters: streaming dataloaders wrap an
            # ``IterableDataset`` with no ``__len__``, so deriving the index from
            # ``len(dataloader)`` crashes on stream_lm.
            #
            # The x axis is ``batches_seen`` (micro-batches), NOT
            # ``global_step`` (optimizer steps). Under gradient accumulation one
            # optimizer step covers several batches, so the step counter gives
            # them the SAME x value and TensorBoard keeps only the last write —
            # measured with accum=2 over 5 batches: 4 distinct x values for 5
            # points.
            global_step = getattr(self.engine, "batches_seen", self.engine.global_step)
            self.writer.add_scalar("Batch/Loss", loss.item(), global_step)
            for key, value in metrics.items():
                if isinstance(value, int | float):
                    self.writer.add_scalar(f"Batch/{key}", value, global_step)

    @override
    def on_train_end(self, logs: dict[str, Any] | None = None):
        if self.engine.rank == 0 and self.writer:
            self.writer.close()
            self.engine.logger.info("TensorBoard: Writer closed.")


class EvaluationCallback(Callback):
    """Callback for periodic evaluation during training."""

    def __init__(self, eval_runner, eval_interval: int = 1000):
        super().__init__()
        # ``on_train_step_end`` computes ``global_step % self.eval_interval``, so a
        # zero interval is a division by zero the moment a step is recorded. The
        # only current caller (``build_periodic_eval_callback``) already returns
        # ``None`` for a falsy interval, which makes this unreachable today — but
        # that guard lives in a DIFFERENT module, so any future construction site
        # would reintroduce a crash whose traceback points here, not at the caller
        # that passed 0. Refuse it at the boundary instead.
        if eval_interval < 1:
            raise ValueError(
                f"eval_interval must be >= 1, got {eval_interval}: the callback computes "
                "`global_step % eval_interval`. Use eval_interval=0 at the CONFIG level "
                "to disable periodic evaluation; that path never builds this callback."
            )
        self.eval_runner = eval_runner
        self.eval_interval = eval_interval
        # The optimizer step whose eval already ran — under gradient
        # accumulation ``on_train_step_end`` fires every MICRO batch while
        # ``global_step`` only advances at boundaries, so the same step would
        # otherwise re-trigger eval once per micro batch.
        self._last_eval_step = 0

    @override
    def get_checkpoint_state(self) -> dict[str, Any] | None:
        """Persist the last-evaluated optimizer step across a resume.

        Without this a resumed run re-evaluates the checkpoint's step once
        (the ``_last_eval_step == global_step`` guard starts at 0 on resume,
        so the first boundary step fires an extra eval that already ran
        before the checkpoint). Periodicity is preserved on resume."""
        return {"periodic_eval": {"last_eval_step": self._last_eval_step}}

    @override
    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        """Restore the last-evaluated step from a resumed checkpoint."""
        if not state:
            return
        stored = state.get("periodic_eval")
        if stored is None:
            return
        self._last_eval_step = int(stored.get("last_eval_step", self._last_eval_step))

    @override
    def on_train_step_end(
        self,
        epoch: int,
        batch_idx: int,
        loss: torch.Tensor,
        metrics: dict[str, Any],
        logs: dict[str, Any] | None = None,
    ):
        """Run evaluation every N optimizer steps, on rank 0 only.

        Collective-forward strategies (tp/fsdp/pp/3d) are refused at
        construction by ``build_periodic_eval_callback``; for ddp/zero and
        single-process runs the forward is local, so only rank 0 needs to run.
        The model is toggled to eval mode around the run and restored
        afterwards so the training loop's batch-norm/dropout state is not
        disturbed.

        Cadence is keyed on ``engine.global_step`` (the optimizer-step counter)
        — gating on the dataloader ``batch_idx`` instead rescaled the interval
        by ``gradient_accumulation_steps`` and reset every epoch/resume, so
        evals landed between optimizer steps. Matches TensorBoardLogger /
        LRSchedulerCallback / AdaLoRA pruning, all of which use
        ``engine.global_step`` for the same reason.
        """
        if getattr(self.engine, "rank", 0) != 0:
            return
        global_step = getattr(self.engine, "global_step", 0)
        if global_step < 1 or global_step % self.eval_interval != 0:
            return
        if global_step == self._last_eval_step:
            # Same optimizer step as the last eval — a non-boundary microbatch
            # under gradient accumulation. Run exactly once per step.
            return
        self._last_eval_step = global_step
        model = self.engine.model
        was_training = model.training
        model.eval()
        try:
            results = self.eval_runner.run(model)
        finally:
            if was_training:
                model.train()
        self.engine.log_metrics(results)


class LRSchedulerCallback(Callback):
    """
    Callback to log learning rate at each step and epoch end.
    """

    @override
    def on_train_step_end(
        self,
        epoch: int,
        batch_idx: int,
        loss: torch.Tensor,
        metrics: dict[str, Any],
        logs: dict[str, Any] | None = None,
    ):
        optimizer = self.engine.optimizer
        if optimizer is None:
            # Custom-loop tasks (PPO/RLHF) own their optimizers inside the
            # trainer, so ``engine.optimizer`` is deliberately unset — there
            # is nothing to observe here. Not an error: the
            # engine validates the standard-loop contract at setup.
            return
        if self.engine.rank == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            # Engine's own step counter — safe for streaming dataloaders
            # (IterableDataset has no ``__len__``; see TensorBoardLogger).
            global_step = self.engine.global_step
            if (
                self.engine.config.logging.log_interval > 0
                and (batch_idx + 1) % self.engine.config.logging.log_interval == 0
            ):
                self.engine.logger.info(f"Batch {batch_idx + 1} LR: {current_lr:.6f}")

            # Log to TensorBoard if available
            if hasattr(self.engine, "callbacks"):
                for cb in self.engine.callbacks:
                    if isinstance(cb, TensorBoardLogger) and cb.writer:
                        cb.writer.add_scalar("Batch/LearningRate", current_lr, global_step)

    @override
    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None):
        optimizer = self.engine.optimizer
        if optimizer is None:
            # Custom-loop tasks (PPO/RLHF) — no engine-owned optimizer to
            # observe; skip quietly like on_train_step_end.
            return
        if self.engine.rank == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            self.engine.logger.info(f"Epoch {epoch + 1} End LR: {current_lr:.6f}")

            # Log to TensorBoard if available
            if hasattr(self.engine, "callbacks"):
                for cb in self.engine.callbacks:
                    if isinstance(cb, TensorBoardLogger) and cb.writer:
                        cb.writer.add_scalar("Epoch/LearningRate_End", current_lr, epoch)


class AdaLoRAPruningCallback(Callback):
    """Adaptive-budget pruning for AdaLoRA during SFT/DPO training.

    Implements the trainer-side half of AdaLoRA Algorithm 1
    (Zhang et al. 2023, page 4). On every optimizer step the callback:

    1. Folds ``|∂L/∂λ_i|`` from each ``AdaLoRALinear`` into the EMA
       tracker (so ``update`` runs even between prune calls — pruning
       without an EMA would degenerate to magnitude-only ranking).
    2. Every ``adalora_prune_every`` steps, calls
       :func:`prune_adalora` with the linear budget schedule
       ``(adalora_tinit, adalora_tfinal)`` and the tracker's
       ``gradient_emas`` so importance scoring uses the EMA signal.
    3. Logs ``adalora/effective_rank`` (mean over AdaLoRA layers) at
       rank 0 each time the prune fires.

    The callback is a strict no-op when ``use_adalora=False``, so it is
    safe to register on every engine without an explicit feature flag.

    Args:
        use_adalora: Master switch. When ``False`` the callback does
            nothing and ``get_checkpoint_state`` returns ``None``.
        adalora_init_rank: ``init_rank`` passed to ``apply_adalora``
            by the task (kept here for clarity only).
        adalora_target_rank: ``target_rank`` — the budget the schedule
            collapses to at ``adalora_tfinal``.
        adalora_ema_alpha: EMA smoothing factor for the tracker.
        adalora_tinit: First optimizer step eligible for pruning.
        adalora_tfinal: Optimizer step at which the budget reaches
            ``adalora_target_rank``. ``None`` defers to the engine's
            step count at prune time (we just keep the budget at
            ``adalora_init_rank`` until ``tinit`` and at
            ``adalora_target_rank`` after a reasonable mid-point — see
            ``on_train_step_end`` for the exact fallback).
        adalora_prune_every: Optimizer-step cadence for the prune
            call. The EMA still updates every step.
    """

    def __init__(
        self,
        use_adalora: bool = False,
        adalora_init_rank: int = 12,
        adalora_target_rank: int = 6,
        adalora_ema_alpha: float = 0.95,
        adalora_tinit: int = 0,
        adalora_tfinal: int | None = None,
        adalora_prune_every: int = 50,
    ):
        super().__init__()
        self.use_adalora = use_adalora
        self.adalora_init_rank = adalora_init_rank
        self.adalora_target_rank = adalora_target_rank
        self.adalora_ema_alpha = adalora_ema_alpha
        self.adalora_tinit = adalora_tinit
        self.adalora_tfinal = adalora_tfinal
        self.adalora_prune_every = adalora_prune_every
        # Built in on_train_start; None while disabled.
        self._tracker: AdaLoRAGradientEMA | None = None

    def _ensure_tracker(self) -> None:
        """Build the EMA tracker from the engine's AdaLoRA layers if missing.

        Walk every AdaLoRALinear reachable from engine.model; ``model.modules()``
        already unwraps DDP/FSDP so no distributed special-casing needed.
        """
        if self._tracker is None and self.use_adalora and self.engine is not None:
            self._tracker = AdaLoRAGradientEMA(
                self.engine.model,
                alpha=self.adalora_ema_alpha,
            )

    @override
    def on_train_start(self, logs: dict[str, Any] | None = None):
        self._ensure_tracker()

    @override
    def on_optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        logs: dict[str, Any] | None = None,
    ):
        """Fold gradients into the EMA **before** ``zero_grad`` clears them.

        We hook ``on_optimizer_step`` rather than ``on_train_step_end``
        because the engine calls ``optimizer.zero_grad(set_to_none=True)``
        between the two — by the time ``on_train_step_end`` fires, every
        ``.grad`` is None and the EMA would never accumulate anything.
        """
        if not self.use_adalora or self._tracker is None:
            return
        self._tracker.update()

    @override
    def on_train_step_end(
        self,
        epoch: int,
        batch_idx: int,
        loss: torch.Tensor,
        metrics: dict[str, Any],
        logs: dict[str, Any] | None = None,
    ):
        if not self.use_adalora or self._tracker is None or self.engine is None:
            return

        # Prune only on cadence. We use ``engine.global_step`` (the
        # optimizer-step counter), not the batch index, so gradient
        # accumulation doesn't bias the cadence. The EMA was already
        # updated in ``on_optimizer_step`` (which fires earlier in the
        # engine's per-batch sequence).
        global_step = getattr(self.engine, "global_step", 0)
        if global_step <= 0 or global_step % self.adalora_prune_every != 0:
            return

        # Resolve tfinal. When None, defer to ``epochs * steps_per_epoch // 2``
        # (matches the ticket spec). When ``steps_per_epoch`` is unavailable
        # we can't compute a meaningful mid-point — fall back to collapsing
        # the budget to ``adalora_target_rank`` immediately on the next prune.
        # We never recompute tfinal per-call (a moving tfinal means the
        # budget never converges).
        tfinal = self.adalora_tfinal
        if tfinal is None:
            cfg = getattr(self.engine, "config", None)
            try:
                steps_per_epoch = int(
                    getattr(getattr(cfg, "data", None), "steps_per_epoch", 0) or 0  # type: ignore[union-attr]
                )
                training_cfg = getattr(cfg, "training", None)
                epochs = int(getattr(training_cfg, "epochs", 1) or 1) if training_cfg is not None else 1
            except AttributeError, TypeError, ValueError:
                steps_per_epoch = 0
                epochs = 1
            if steps_per_epoch > 0:
                tfinal = max(self.adalora_tinit + 1, (epochs * steps_per_epoch) // 2)
            else:
                # No schedule is knowable from the config (non-streaming data
                # has no ``steps_per_epoch`` and the user left ``tfinal``
                # unset). Fall back to *deferring* the prune — staying at
                # ``init_rank`` — rather than collapsing the whole budget to
                # ``target_rank`` at the first cadence: ``tfinal=global_step``
                # made ``current_step >= tfinal`` true immediately, an abrupt
                # cut that also risks the un-prune crash on a resumed run. Set ``adalora_tfinal`` (or provide streaming
                # ``steps_per_epoch``) for a real schedule.
                if self.engine.rank == 0:
                    self.engine.logger.info(
                        "adalora: no steps_per_epoch/tfinal — deferring prune; "
                        "set adalora_tfinal for a gradual rank schedule"
                    )
                return

        prune_adalora(
            self.engine.model,
            schedule=(self.adalora_tinit, tfinal),
            current_step=global_step,
            gradient_emas=self._tracker.as_dict(),
        )

        # Log mean effective rank so the trainer can see pruning happen.
        if self.engine.rank == 0:
            from llm.core.adalora import AdaLoRALinear

            ranks = [m.effective_rank for m in self.engine.model.modules() if isinstance(m, AdaLoRALinear)]
            if ranks:
                mean_rank = sum(ranks) / len(ranks)
                self.engine.logger.info(f"adalora/effective_rank={mean_rank:.1f}")

    @override
    def get_checkpoint_state(self) -> dict[str, Any] | None:
        if self._tracker is None:
            return None
        return self._tracker.state_dict()

    @override
    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        # Build the tracker here if needed: the engine calls load_extra_state
        # during __init__, which is BEFORE on_train_start creates the tracker
        # — without this the restored EMA-fragment would be a no-op there and
        # every resumed run silently restarts the importance signal from
        # zeros (the old roundtrip test only passed because it
        # called on_train_start before load).
        self._ensure_tracker()
        if self._tracker is None or not state:
            return
        self._tracker.load_state_dict(state)


class PEFTAdapterCheckpointCallback(Callback):
    """Auto-save PEFT adapter weights to a sidecar file at training end.

    Built on top of the T2 PEFT #47 :func:`save_peft` / :func:`load_peft`
    helpers. At :meth:`on_train_end`, writes the model's trainable
    adapter parameters to ``peft_save_path`` using the same envelope
    format (:data:`~llm.core.peft.checkpoint.PEFT_CHECKPOINT_FORMAT_VERSION`),
    so a fresh model can recover the trained adapter via
    :func:`load_peft` without going through the full
    :class:`CheckpointManager` flow.

    The sidecar is separate from the main checkpoint because:

    1. **Adapter weights are tiny compared to base weights** — saving
       them as a sidecar enables "share just the adapter" workflows
       (cross-base-model transfer, adapter-only inference).
    2. **The main checkpoint already preserves adapter weights** inside
       ``model_state`` for standard resume — no duplication needed.

    The callback is a strict no-op when ``peft_method`` is ``None`` or
    ``peft_save_path`` is ``None``, so it is safe to register
    conditionally (the task only wires it when ``peft_method`` is
    actually set on the config).

    Loading is **NOT** automatic on resume — the standard
    ``CheckpointManager.load_checkpoint`` already restores the full
    ``model_state`` (which contains the adapter weights). Users who
    want cross-base-model adapter transfer (no main checkpoint, just
    the sidecar) should call :func:`load_peft` explicitly after
    :meth:`LanguageModelingTask.build_model`.

    Args:
        peft_method: Registered PEFT method name (e.g. ``"lora"``).
            When ``None``, the callback is a strict no-op.
        peft_kwargs: Method-specific kwargs forwarded verbatim to
            :func:`save_peft` — e.g. ``{"rank": 8, "alpha": 16.0}``
            for LoRA. Stored in the sidecar envelope so a future
            :func:`load_peft` knows how to re-apply the method.
        peft_save_path: Where to write the adapter file. When
            ``None``, :meth:`on_train_end` does nothing (config
            opt-out).
    """

    def __init__(
        self,
        peft_method: str | None = None,
        peft_kwargs: dict[str, Any] | None = None,
        peft_save_path: str | Path | None = None,
    ):
        super().__init__()
        self.peft_method = peft_method
        # Defensive copy + dict() cast — caller may pass a Pydantic
        # model attribute that we shouldn't mutate.
        self.peft_kwargs: dict[str, Any] = dict(peft_kwargs or {})
        self.peft_save_path = Path(peft_save_path) if peft_save_path is not None else None

    @override
    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        """Write the adapter sidecar. No-op when not configured.

        Failure is logged + swallowed rather than re-raised — the main
        checkpoint has already been written by the time
        ``on_train_end`` fires, and losing the sidecar is recoverable
        (re-train, or use the main checkpoint). Crashing here would
        lose the main checkpoint too.

        Rank-gated to rank 0: the engine invokes
        ``on_train_end`` on EVERY rank, and ``save_peft`` does an
        unconditional ``torch.save`` to the same path — under DDP, N
        processes concurrently write/truncate the same file (race
        corruption) and do N-1 redundant full writes. This mirrors the
        main checkpoint save, which is rank-0-gated by the engine.
        """
        if self.peft_method is None or self.peft_save_path is None:
            return
        if self._engine is None:
            return
        if getattr(self.engine, "rank", 0) != 0:
            # Non-rank-0 processes must NOT write the shared sidecar.
            return
        try:
            # Lazy import — the callback module is on the trainer hot
            # path; we don't want to import the PEFT stack (and torch's
            # PEFT helper chain) until we actually need to save.
            from llm.core.peft.checkpoint import save_peft

            save_peft(
                self.engine.model,
                self.peft_save_path,
                self.peft_method,
                **self.peft_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 — see docstring
            # ``logger.warning`` may not exist on a stub engine in
            # tests, so guard the call.
            logger = getattr(self.engine, "logger", None)
            if logger is not None:
                logger.warning(
                    f"PEFT adapter sidecar save failed: {exc}. "
                    f"Main checkpoint is unaffected. Path={self.peft_save_path}"
                )

    @override
    def get_checkpoint_state(self) -> dict[str, Any] | None:
        """Stash the sidecar path in the main checkpoint's ``extra_state``.

        The actual adapter weights live on disk in the sidecar file
        itself — we only need to remember WHERE the sidecar is so a
        resumed run knows where to write the next one.
        """
        if self.peft_save_path is None:
            return None
        return {"peft_save_path": str(self.peft_save_path)}

    @override
    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        """Restore the sidecar path from a resumed checkpoint."""
        if state is None:
            return
        path_str = state.get("peft_save_path") if isinstance(state, dict) else None
        if path_str is not None:
            self.peft_save_path = Path(path_str)
