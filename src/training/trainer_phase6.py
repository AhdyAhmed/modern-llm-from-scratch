"""
Phase 6 Sparse DeepSeekMoE Trainer Orchestrator (src/training/trainer_phase6.py)

Phase-specific extensions for Era 4 Sparse MoE:
- Inherits shared training dynamics, precision management, and checkpointing from BaseTrainer.
- Step-Level Load Balancing Orchestration (`StepLevelBalancingController`):
  - Dynamic selection bias balancing (auxiliary-loss-free DeepSeek-V3 style) and aux loss.
  - Microbatch expert count accumulation across gradient accumulation steps.
  - Transactional state updates on successful optimizer steps.
- MoE routing telemetry (routing entropy, coefficient of variation, expert loads).
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.model.moe import DeepSeekMoE, StepLevelBalancingController
from src.model.transformer import GPTModel
from src.training.adaptive_vram import format_vram_banner, get_adaptive_vram_config
from src.training.base_trainer import BaseTrainer, BaseTrainingConfig
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer_phase6 import configure_optimizers_phase6
from src.training.scheduler import get_cosine_lr


@dataclass
class Phase6TrainingConfig(BaseTrainingConfig):
    """Explicit configuration contract for Phase 6 Sparse MoE training runs."""
    balancing_mode: str = "selection_bias"   # "none", "aux_loss", or "selection_bias"
    router_bias_update_rate: float = 1e-3
    aux_loss_coeff: float = 0.01
    dispatch_mode: str = "grouped"          # "serial" or "grouped"
    precision: str = "bf16"
    allow_tf32: bool = True
    use_flash_sdp: bool = True
    fused_optimizer: bool = True
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_accum_steps: int = 1
    max_norm: float = 1.0
    total_steps: int = 8666
    warmup_ratio: float = 0.05
    min_warmup_iters: int = 20
    eval_batches: int = 20
    checkpoint_interval_steps: int = 500
    eval_interval_steps: int = 500


class TrainerPhase6(BaseTrainer):
    """
    Era 4 Production Trainer for Sparse DeepSeekMoE Architectures.
    """

    def __init__(
        self,
        model: GPTModel,
        config: ModelConfig,
        train_bin_path: Union[str, Path],
        val_bin_path: Union[str, Path],
        training_config: Optional[Phase6TrainingConfig] = None,
        device: str = "cuda",
        learning_rate: Optional[float] = None,
        grad_accum_steps: Optional[int] = None,
        precision: Optional[str] = None,
        balancing_mode: Optional[str] = None,
    ):
        p6_cfg = training_config or Phase6TrainingConfig()
        if learning_rate is not None:
            p6_cfg.learning_rate = learning_rate
        if grad_accum_steps is not None:
            p6_cfg.grad_accum_steps = grad_accum_steps
        if precision is not None:
            p6_cfg.precision = precision
        if balancing_mode is not None:
            p6_cfg.balancing_mode = balancing_mode

        super().__init__(
            model=model,
            config=config,
            train_bin_path=train_bin_path,
            val_bin_path=val_bin_path,
            training_config=p6_cfg,
            device=device,
            phase_tag="phase6_deepseek_moe",
        )
        self.p6_cfg = p6_cfg
        self.optimizer_meta = self.opt_metadata
        self.resolved_precision = "cpu_fp32" if self.device.type != "cuda" else self.effective_precision
        self.use_amp = (self.device.type == "cuda" and self.autocast_dtype in (torch.bfloat16, torch.float16))

        # Configure MoE layers dispatch mode
        self.moe_layers: List[DeepSeekMoE] = self.model.get_moe_layers()
        for layer in self.moe_layers:
            layer.dispatch_mode = self.p6_cfg.dispatch_mode

        # Step-level balancing controller
        self.controller = StepLevelBalancingController(
            mode=self.p6_cfg.balancing_mode,
            bias_update_rate=self.p6_cfg.router_bias_update_rate,
            aux_loss_coeff=self.p6_cfg.aux_loss_coeff,
        )

    @property
    def step(self) -> int:
        return self.current_step

    @step.setter
    def step(self, value: int) -> None:
        self.current_step = value

    def _setup_optimizer(self) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """Phase 6 disjoint optimizer setup preserving MoE expert and router tensors."""
        return configure_optimizers_phase6(
            self.model,
            learning_rate=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
            betas=self.train_cfg.betas,
            fused=self.train_cfg.fused_optimizer,
            device_type=self.device.type,
        )

    def _compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Computes LM loss and optional MoE auxiliary balancing loss."""
        outputs = self.model(x, y)
        lm_loss = outputs[1] if isinstance(outputs, tuple) else outputs

        if self.p6_cfg.balancing_mode == "aux_loss":
            aux_loss = self.model.get_moe_aux_loss()
            return lm_loss + self.p6_cfg.aux_loss_coeff * aux_loss
        return lm_loss

    @torch.no_grad()
    def estimate_eval_loss(self, eval_batches: int = 20, batch_size: int = 32) -> Tuple[float, float, float]:
        """Audits validation loss, auxiliary loss, and perplexity on held-out tokens."""
        self.model.eval()
        total_lm = 0.0
        total_aux = 0.0

        for _ in range(eval_batches):
            x, y = get_memmap_batch(self.val_bin, self.config.block_size, batch_size, self.device)
            if self.use_amp:
                with torch.amp.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                    _, lm_loss, _ = self.model(x, y)
                    aux_loss = self.model.get_moe_aux_loss()
            else:
                _, lm_loss, _ = self.model(x, y)
                aux_loss = self.model.get_moe_aux_loss()

            total_lm += float(lm_loss.item())
            total_aux += float(aux_loss.item()) if isinstance(aux_loss, torch.Tensor) else float(aux_loss)

        avg_lm = total_lm / max(1, eval_batches)
        avg_aux = total_aux / max(1, eval_batches)
        val_ppl = math.exp(min(avg_lm, 20.0))
        self.model.train()
        return avg_lm, avg_aux, val_ppl

    def train(
        self,
        time_budget_minutes: Optional[float] = None,
        target_steps: Optional[int] = None,
        max_steps: Optional[int] = None,
        phase_tag: str = "phase6_deepseek_moe",
        checkpoint_manager: Optional[CheckpointManager] = None,
        observer: Optional[ExperimentObserver] = None,
        resume_from_best: bool = True,
        stop_condition: Optional[Callable[[], bool]] = None,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Executes Phase 6 Sparse MoE training loop with dynamic load balancing."""
        total_steps = target_steps or max_steps or self.p6_cfg.total_steps
        mgr = checkpoint_manager or self.checkpoint_manager
        start_time = time.time()
        deadline = (start_time + (time_budget_minutes * 60.0)) if time_budget_minutes is not None else None
        k = self.p6_cfg.grad_accum_steps
        tokens_per_step = batch_size * self.config.block_size * k

        if resume_from_best and mgr is not None:
            best_pt = mgr.root / phase_tag / "best" / "best_model.pt"
            if best_pt.exists():
                ckpt = mgr.load_best(phase_tag, self.model, self.optimizer, device=str(self.device))
                if ckpt is not None:
                    self.current_step = ckpt.get("step", 0)
                    self.tokens_processed = ckpt.get("tokens_seen", ckpt.get("tokens_processed", 0))
                    self.best_val_loss = ckpt.get("val_loss", float("inf"))
                    if "controller_state" in ckpt:
                        self.controller.load_state_dict(ckpt["controller_state"], self.moe_layers)

        warmup_steps = max(
            self.p6_cfg.min_warmup_iters,
            int(total_steps * self.p6_cfg.warmup_ratio),
        )

        while self.current_step < total_steps:
            if deadline is not None and time.time() >= deadline:
                print(f"[TIME LIMIT] Elapsed {(time.time() - start_time) / 60.0:.2f} min. Stopping.")
                break
            if stop_condition is not None and stop_condition():
                break

            step = self.current_step
            lr = get_cosine_lr(
                step,
                warmup_iters=warmup_steps,
                lr_decay_iters=total_steps,
                max_lr=self.p6_cfg.learning_rate,
                min_lr=self.p6_cfg.min_lr,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            accum_lm_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            for _ in range(k):
                x, y = get_memmap_batch(self.train_bin, self.config.block_size, batch_size, self.device)
                use_autocast = self.device.type == "cuda" and self.autocast_dtype in (
                    torch.bfloat16,
                    torch.float16,
                )
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=use_autocast,
                ):
                    loss = self._compute_loss(x, y) / k

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_lm_loss += loss.item()
                self.tokens_processed += x.numel()
                self.controller.accumulate_microbatch(self.moe_layers)

            optimizer_stepped = True
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p6_cfg.max_norm)
                if torch.isnan(norm) or torch.isinf(norm):
                    optimizer_stepped = False
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p6_cfg.max_norm)
                if torch.isnan(norm) or torch.isinf(norm):
                    optimizer_stepped = False
                else:
                    self.optimizer.step()

            # Execute Step-Level Balancing Adjustment
            self.controller.step(self.moe_layers, optimizer_stepped=optimizer_stepped)
            self.current_step += 1

            # Evaluation & Checkpointing
            if self.current_step % self.p6_cfg.eval_interval_steps == 0 or self.current_step == total_steps:
                val_lm, val_aux, val_ppl = self.estimate_eval_loss(eval_batches=self.p6_cfg.eval_batches)
                print(f"--> [EVAL @ Step {self.current_step}] Val Loss: {val_lm:.4f} | Val PPL: {val_ppl:.2f}")

                if val_lm < self.best_val_loss and mgr is not None:
                    self.best_val_loss = val_lm
                    extra_meta = {
                        "val_loss": val_lm,
                        "val_aux_loss": val_aux,
                        "val_ppl": val_ppl,
                        "balancing_mode": self.p6_cfg.balancing_mode,
                        "dispatch_mode": self.p6_cfg.dispatch_mode,
                        "precision": self.resolved_precision,
                        "tokens_seen": self.tokens_processed,
                        "controller_state": self.controller.state_dict(self.moe_layers),
                    }
                    mgr.save(
                        phase_tag=phase_tag,
                        model=self.model,
                        optimizer=self.optimizer,
                        config=self.config,
                        step=self.current_step,
                        val_loss=val_lm,
                        tokens_processed=self.tokens_processed,
                        elapsed_sec=time.time() - start_time,
                        scaler=self.scaler,
                        extra_metadata=extra_meta,
                    )

        total_time = time.time() - start_time
        return {
            "step": self.current_step,
            "final_step": self.current_step,
            "tokens_processed": self.tokens_processed,
            "best_val_loss": self.best_val_loss,
            "elapsed_seconds": total_time,
        }
