import logging
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from llm.training.core.config import TrainingConfig

import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler

from llm.core.adalora import apply_adalora
from llm.core.adapter import apply_adapter
from llm.core.bitfit import apply_bitfit
from llm.core.ia3 import apply_ia3
from llm.core.peft import apply_peft
from llm.core.prefix_tuning import apply_prefix_tuning
from llm.quantization.fake_quant import apply_fake_quant
from llm.runtime import ModelFactory
from llm.training.core.callbacks import AdaLoRAPruningCallback
from llm.training.tasks.base_task import TrainingTask

logger = logging.getLogger(__name__)


class LanguageModelingTask(TrainingTask):
    """
    A task for causal language modeling.
    """

    @override
    def build_model(self) -> nn.Module:
        model = ModelFactory.from_config(self.config.model)
        t_cfg = self.config.training
        # New unified PEFT dispatch (T2 PEFT #44). When ``peft_method``
        # is set, the method is resolved through ``PEFT_REGISTRY`` and
        # ``peft_kwargs`` is forwarded verbatim to ``apply_peft`` (and
        # thence to the per-method ``apply_*`` function). This is the
        # recommended path going forward — the legacy ``use_*`` flag
        # branches below are preserved for backward compatibility with
        # existing configs (which set the flags directly without going
        # through the registry).
        peft_method = getattr(t_cfg, "peft_method", None)
        if peft_method is not None:
            kwargs = dict(t_cfg.peft_kwargs or {})
            apply_peft(model, peft_method, **kwargs)
            # QAT is INDEPENDENT of PEFT, not an alternative to it: a
            # LoRA run of a model destined for 8-bit deployment is exactly the
            # combination QAT exists for. Returning here used to swallow
            # ``use_qat`` entirely — measured, ``use_qat=True`` alone wrapped 9
            # linears in ``FakeQuantLinear`` while ``use_qat=True,
            # peft_method='lora'`` wrapped 0, with no error and no warning. The
            # task then trained without QAT while reporting it, which is the
            # train-on-one-distribution / deploy-on-another failure QAT is meant
            # to prevent. It is applied AFTER the PEFT wrap so the quantizer
            # sits outside the adapter, matching how the merged adapter is what
            # gets quantized at deploy time.
            self._apply_qat_if_enabled(model, t_cfg)
            return model
        # Legacy per-method flag path (T3 #40-#42, T2 PEFT #18-#20).
        # Each ``use_*`` flag stays opt-in; defaults preserve current
        # behavior so existing configs are unaffected. The five branches
        # below are intentional — when ``peft_method`` is None we still
        # need them. New PEFT methods should land on the new path
        # (``peft_method`` + ``peft_kwargs``), not by appending here.
        # AdaLoRA is opt-in. When ``use_adalora=True`` we wrap every
        # ``nn.Linear`` (or the filtered subset) in ``AdaLoRALinear``
        # and freeze the base weights. The pruning callback registered
        # by ``build_callbacks`` then drives the rank schedule.
        if getattr(t_cfg, "use_adalora", False):
            apply_adalora(
                model,
                init_rank=t_cfg.adalora_init_rank,
                target_rank=t_cfg.adalora_target_rank,
                alpha=t_cfg.adalora_alpha,
                target_modules=t_cfg.adalora_target_modules,
                orth_reg_weight=t_cfg.adalora_orth_reg_weight,
            )
        # Prefix Tuning is opt-in. When ``use_prefix_tuning=True`` we
        # wrap every ``MultiHeadAttention`` (or the filtered subset) in
        # ``PrefixTuningAttention`` and freeze the base MHA so only the
        # prefix path is trainable. Unlike AdaLoRA there is no
        # scheduler / tracker — the user calls
        # ``fold_reparameterization`` at inference time (matching the
        # LoRA apply / merge pattern).
        if getattr(t_cfg, "use_prefix_tuning", False):
            apply_prefix_tuning(
                model,
                prefix_len=t_cfg.prefix_tuning_len,
                reparam_hidden=t_cfg.prefix_reparam_hidden,
                target_modules=t_cfg.prefix_target_modules,
            )
        # IA³ is opt-in. When ``use_ia3=True`` we wrap every
        # ``nn.Linear`` (or the filtered subset) in ``IA3Linear`` and
        # freeze the base weight so only ``ia3_l`` is trainable. Like
        # Prefix Tuning there is no scheduler / tracker — the user
        # calls ``merge_ia3`` at inference time (matching the LoRA
        # apply / merge pattern).
        if getattr(t_cfg, "use_ia3", False):
            apply_ia3(
                model,
                init_scale=t_cfg.ia3_init_scale,
                target_modules=t_cfg.ia3_target_modules,
            )
        # BitFit is opt-in. When ``use_bitfit=True`` we freeze every
        # parameter and enable gradients on every bias (or the
        # filtered subset). Like Prefix Tuning and IA³ there is no
        # scheduler / tracker — BitFit is a one-shot
        # ``requires_grad`` toggle at ``build_model`` time, with no
        # inference-time merge step (the biases are simply left in
        # place at inference — they cost nothing extra).
        if getattr(t_cfg, "use_bitfit", False):
            apply_bitfit(
                model,
                target_modules=t_cfg.bitfit_target_modules,
            )
        # Adapter Layers (Houlsby 2019) is opt-in. When
        # ``use_adapter=True`` we wrap every ``nn.Linear`` (or the
        # filtered subset) in ``AdapterLinear`` (down → activation →
        # up bottleneck residual) and freeze the base weight so only
        # the adapter is trainable. Like Prefix Tuning / IA³ / BitFit
        # there is no scheduler / tracker — ``apply_adapter`` is a
        # one-shot wrap at ``build_model`` time, and there is no
        # inference-time merge (the up projection is zero, so the
        # wrapper contributes nothing unless trained).
        if getattr(t_cfg, "use_adapter", False):
            apply_adapter(
                model,
                bottleneck_dim=t_cfg.adapter_bottleneck_dim,
                target_modules=t_cfg.adapter_target_modules,
            )
        # QAT (ROADMAP 13.2): opt-in fake-quantization. When
        # ``use_qat=True`` every matching nn.Linear is wrapped in
        # FakeQuantLinear (dynamic scale, straight-through estimator) so
        # training adapts the full-precision weights to the deployment
        # quantization grid — improving post-quant accuracy vs PTQ, which is
        # unchanged.
        self._apply_qat_if_enabled(model, t_cfg)
        return model

    @staticmethod
    def _apply_qat_if_enabled(model: nn.Module, t_cfg: TrainingConfig) -> None:
        """Wrap matching linears in ``FakeQuantLinear`` when ``use_qat`` is set.

        Shared by the registry path (``peft_method``) and the legacy flag path so
        the two cannot drift: QAT used to be applied only on the legacy path,
        making it unreachable whenever a PEFT method was configured.
        """
        if getattr(t_cfg, "use_qat", False):
            apply_fake_quant(
                model,
                bits=t_cfg.qat_bits,
                quant_activation=t_cfg.qat_quant_activation,
                target_modules=t_cfg.qat_target_modules,
            )

    @override
    def build_callbacks(self) -> list:
        """Register the AdaLoRA pruning callback when ``use_adalora=True``
        and the PEFT adapter-checkpoint callback when ``peft_method``
        is set.

        The callbacks are wired after ``build_model`` runs, so any
        tracker / state they need to construct sees the model in its
        final position (and any DDP/FSDP wrapper that the engine
        applies on top).
        """
        callbacks: list = []
        t_cfg = self.config.training

        # T3 #42 AdaLoRA pruning callback (periodic prune-to-rank
        # cadence driven by the optimizer-step counter).
        if getattr(t_cfg, "use_adalora", False):
            callbacks.append(
                AdaLoRAPruningCallback(
                    use_adalora=True,
                    adalora_init_rank=t_cfg.adalora_init_rank,
                    adalora_target_rank=t_cfg.adalora_target_rank,
                    adalora_ema_alpha=t_cfg.adalora_ema_alpha,
                    adalora_tinit=t_cfg.adalora_tinit,
                    adalora_tfinal=t_cfg.adalora_tfinal,
                    adalora_prune_every=t_cfg.adalora_prune_every,
                )
            )

        # T2 PEFT #48 PEFT adapter sidecar (one-shot write at
        # on_train_end via save_peft). The default path is
        # ``{checkpoint_dir}/peft_adapter_{method}.bin`` when no
        # explicit ``peft_save_path`` is set — the method-name suffix
        # avoids clobbering when the user later switches PEFT methods.
        peft_method = getattr(t_cfg, "peft_method", None)
        if peft_method is not None:
            from pathlib import Path

            from llm.training.core.callbacks import (
                PEFTAdapterCheckpointCallback,
            )

            explicit_path = getattr(t_cfg, "peft_save_path", None)
            if explicit_path is not None:
                resolved_path: Path | None = Path(explicit_path)
            else:
                ckpt_dir = getattr(
                    getattr(self.config, "checkpoint", None),
                    "checkpoint_dir",
                    None,
                )
                # ``resolved_path`` may legitimately stay ``None`` when
                # ``ckpt_dir`` is unset; consumers (the
                # ``PEFTAdapterCheckpointCallback``) treat ``None`` as
                # "no sidecar, no-op at train end".
                resolved_path = None if ckpt_dir is None else Path(ckpt_dir) / f"peft_adapter_{peft_method}.bin"

            callbacks.append(
                PEFTAdapterCheckpointCallback(
                    peft_method=peft_method,
                    peft_kwargs=dict(t_cfg.peft_kwargs or {}),
                    peft_save_path=resolved_path,
                )
            )

        return callbacks

    @override
    def build_optimizer(self, model: nn.Module) -> optim.Optimizer:
        # Filter parameters that require gradients
        param_groups = [
            {
                "params": [p for p in model.parameters() if p.requires_grad],
                "weight_decay": self.config.training.weight_decay,
            }
        ]

        return optim.AdamW(
            param_groups,
            lr=self.config.training.lr,
            eps=1e-8,
            betas=(0.9, 0.95),
            fused=torch.cuda.is_available(),
        )

    @override
    def build_scheduler(self, optimizer: optim.Optimizer) -> LRScheduler | None:
        scheduler_type = self.config.training.scheduler_type

        # ReduceLROnPlateau is NOT an LRScheduler, so it cannot compose with
        # the LinearLR warmup (SequentialLR requires LRScheduler items). The
        # engine special-cases its metric-based step (val/avg loss). Before
        # the config advertised ``step``/``plateau`` but built no
        # scheduler, silently training at constant LR.
        if scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=max(1, self.config.training.epochs // 5),
            )

        if scheduler_type == "step":
            main_scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=max(1, self.config.training.epochs // 2),
                gamma=0.5,
            )
        elif scheduler_type == "cosine":
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, self.config.training.epochs - self.config.training.warmup_epochs),
                eta_min=self.config.training.lr * 0.1,
            )
        else:
            # Unknown/unsupported scheduler type: run at constant LR.
            return None

        if self.config.training.warmup_epochs > 0:
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-6, end_factor=1.0, total_iters=self.config.training.warmup_epochs
            )
            return optim.lr_scheduler.SequentialLR(
                optimizer,
                [warmup_scheduler, main_scheduler],
                milestones=[self.config.training.warmup_epochs],
            )

        return main_scheduler

    @override
    def supports_pipeline_parallel(self) -> bool:
        # ``train_step`` is exactly the pipeline's contract:
        # ``model(input_ids)`` + LM shift + CE (no attention mask threaded
        # into the model), so PP reproduces the serial loss bit-for-bit
        # .
        return True

    @override
    def build_criterion(self) -> nn.Module:
        # Cross Entropy Loss for next token prediction. ignore_index=-100 is
        # the standard LM convention: datasets mask padding positions with
        # -100 so the model is never rewarded for predicting pad (== EOS for
        # an HF tokenizer) at pad slots, and val PPL is not inflated.
        return nn.CrossEntropyLoss(ignore_index=-100)

    def _get_batch_logps(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        average_log_prob: bool = False,
    ) -> torch.Tensor:
        """Mean-or-sum log-probability of the labels under the model's logits.

        Shared by the preference tasks (DPO, SimPO): gathering the label
        log-probs from the next-token log-softmax, masked to the non-``-100``
        label positions. ``average_log_prob`` normalises the sum by the number
        of unmasked tokens (SimPO's length-normalised implicit reward) instead
        of returning the raw sum.
        """
        if logits.shape[1] != labels.shape[1]:
            raise ValueError(f"Logits seq_len {logits.shape[1]} != Labels seq_len {labels.shape[1]}")

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        # A length-1 sequence has no next-token target, so the shift above
        # produces an EMPTY tensor and this helper returned 0.0 for every row.
        # Callers are DPO and SimPO: a zero log-prob makes both the implicit
        # reward and the chosen-rejected margin vanish, so the loss sits at
        # exactly its initial value while the run looks healthy — the silent
        # no-op the sibling LM/CST shift sites already refuse with this same
        # message. Refusing here keeps every next-token path consistent
        # instead of having one quietly succeed on degenerate input.
        if shift_labels.numel() == 0:
            raise ValueError("sequence length must be > 1 for next-token language modeling")

        log_probs = functional.log_softmax(shift_logits, dim=-1)
        mask = (shift_labels != -100).float()
        temp_labels = shift_labels.clone()
        temp_labels[temp_labels == -100] = 0
        selected_log_probs = torch.gather(log_probs, dim=-1, index=temp_labels.unsqueeze(-1)).squeeze(-1)
        selected_log_probs = selected_log_probs * mask
        sum_log_probs = selected_log_probs.sum(dim=1)
        if average_log_prob:
            divisor = mask.sum(dim=1)
            return sum_log_probs / (divisor + 1e-8)
        return sum_log_probs

    @override
    def train_step(self, batch, model: nn.Module, criterion: nn.Module) -> tuple[torch.Tensor, dict]:
        # Batch is expected to be (input_ids, labels) or dict
        if isinstance(batch, dict):
            input_ids = batch["input_ids"]
            targets = batch["labels"]
        else:
            input_ids, targets = batch

        logits = model(input_ids)

        # Causal LM loss: logits[s] predicts targets[s + 1]. Without this
        # shift the model can drive loss to ~0 by copying the current token
        # (its own embedding leaks through the residual stream), producing a
        # checkpoint that scores at random on real next-token evaluation.
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = targets[..., 1:].contiguous()
        if shift_labels.numel() == 0:
            raise ValueError("sequence length must be > 1 for next-token language modeling")

        loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        if not torch.isfinite(loss):
            # A diverged step is a signal, not a "perfect" step:
            # complain loudly instead of silently logging loss 0.0 / ppl 1.0 as
            # if the model trained. The returned 0.0 ``requires_grad`` tensor is
            # decoupled from the model graph, so this step's backward/optimizer
            # become a no-op — the run survives transient overflows but MUST be
            # visible in the logs (lr / dtype / data divergence).
            #
            # ``isfinite`` rather than ``isnan``: +inf and -inf are equally
            # catastrophic but slipped through the NaN-only guard. An inf batch
            # loss was reported as a REAL loss, accumulated into the epoch mean
            # (so the whole epoch scored inf) and fed to ``save_best`` /
            # ``EarlyStopping`` — while the engine's gradient check silently
            # skipped the optimizer step. The two layers disagreed about whether
            # the step happened.
            logger.warning(
                "Non-finite training loss detected (%s) — criterion returned %s. Reporting "
                "loss 0.0 / ppl 1.0 so the run continues, but this batch was NOT "
                "learned; check learning rate, dtype, and data for divergence.",
                "NaN" if torch.isnan(loss) else ("+inf" if loss.item() > 0 else "-inf"),
                loss.item(),
            )
            return torch.tensor(0.0, device=loss.device, requires_grad=True), {"loss": 0.0, "ppl": 1.0}

        metrics = {
            "loss": loss.item(),
            "ppl": torch.exp(loss).item() if loss.item() < 20 else float("inf"),  # PPL calculation
        }

        return loss, metrics

    @override
    def validation_step(self, batch, model: nn.Module, criterion: nn.Module) -> tuple[torch.Tensor, dict]:
        if isinstance(batch, dict):
            input_ids = batch["input_ids"]
            targets = batch["labels"]
        else:
            input_ids, targets = batch

        logits = model(input_ids)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = targets[..., 1:].contiguous()
        if shift_labels.numel() == 0:
            raise ValueError("sequence length must be > 1 for next-token language modeling")
        loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        metrics = {"val_loss": loss.item(), "val_ppl": torch.exp(loss).item() if loss.item() < 20 else float("inf")}

        return loss, metrics
