"""
Phase 4 Modern Dense Architecture Trainer Orchestrator (src/training/trainer_phase4.py)

Phase-specific extensions for Era 3 Modern Dense LLMs:
- Inherits verified training dynamics and precision management from BaseTrainer.
- Specializes for RMSNorm, RoPE, SwiGLU FFN, Grouped-Query Attention (GQA), and QK-Norm.
- Integrates hardware-adaptive VRAM scaling and disjoint parameter partitioning.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.model.transformer import GPTModel
from src.training.adaptive_vram import format_vram_banner, get_adaptive_vram_config
from src.training.base_trainer import BaseTrainer, BaseTrainingConfig
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer_phase4 import configure_optimizers_phase4
from src.training.scheduler import get_cosine_lr


@dataclass
class Phase4TrainingConfig(BaseTrainingConfig):
    """Explicit configuration contract for Phase 4 Modern Dense training runs."""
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
    total_steps: int = 13000
    warmup_ratio: float = 0.05
    min_warmup_iters: int = 20
    eval_batches: int = 20
    checkpoint_interval_steps: int = 1000
    eval_interval_steps: int = 1000


class TrainerPhase4(BaseTrainer):
    """
    Era 3 Production Trainer for Modern Dense Architectures
    (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm).
    """

    def __init__(
        self,
        model: GPTModel,
        config: ModelConfig,
        train_bin_path: Union[str, Path],
        val_bin_path: Union[str, Path],
        training_config: Optional[Phase4TrainingConfig] = None,
        device: str = "cuda",
        learning_rate: Optional[float] = None,
        grad_accum_steps: Optional[int] = None,
        precision: Optional[str] = None,
    ):
        p4_cfg = training_config or Phase4TrainingConfig()
        if learning_rate is not None:
            p4_cfg.learning_rate = learning_rate
        if grad_accum_steps is not None:
            p4_cfg.grad_accum_steps = grad_accum_steps
        if precision is not None:
            p4_cfg.precision = precision

        super().__init__(
            model=model,
            config=config,
            train_bin_path=train_bin_path,
            val_bin_path=val_bin_path,
            training_config=p4_cfg,
            device=device,
            phase_tag="phase4_modern_dense",
        )
        self.p4_cfg = p4_cfg
        self.optimizer_meta = self.opt_metadata
        self.precision_dtype = self.autocast_dtype
        self.use_amp = (self.device.type == "cuda" and self.autocast_dtype in (torch.bfloat16, torch.float16))

    @property
    def step(self) -> int:
        return self.current_step

    @step.setter
    def step(self, value: int) -> None:
        self.current_step = value

    def _setup_optimizer(self) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """Phase 4 disjoint optimizer setup with fused AdamW detection."""
        return configure_optimizers_phase4(
            self.model,
            learning_rate=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
            betas=self.train_cfg.betas,
            fused=self.train_cfg.fused_optimizer,
            device_type=self.device.type,
        )

    @torch.no_grad()
    def evaluate(self, num_batches: int = 20, batch_size: int = 64) -> Tuple[float, float]:
        """Runs validation loss and perplexity evaluation with independent RNG."""
        self.model.eval()
        total_loss = 0.0

        for _ in range(num_batches):
            x, y = get_memmap_batch(
                self.val_bin, self.config.block_size, batch_size, self.device
            )
            use_autocast = self.device.type == "cuda" and self.autocast_dtype in (
                torch.bfloat16,
                torch.float16,
            )
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=use_autocast,
            ):
                outputs = self.model(x, y)
                loss = outputs[1] if isinstance(outputs, tuple) else outputs
            total_loss += loss.item()

        self.model.train()
        mean_val_loss = total_loss / max(1, num_batches)
        val_ppl = math.exp(min(20.0, mean_val_loss))
        return mean_val_loss, val_ppl

    def train(
        self,
        target_steps: int = 13000,
        time_budget_minutes: Optional[float] = None,
        phase_tag: str = "phase4_modern_dense",
        checkpoint_manager: Optional[CheckpointManager] = None,
        observer: Optional[ExperimentObserver] = None,
        generation_callback: Optional[Callable[[GPTModel, int], None]] = None,
        micro_batch_size: int = 64,
        eval_batches: int = 20,
    ) -> Dict[str, Any]:
        """Executes Phase 4 Modern Dense training orchestration."""
        mgr = checkpoint_manager or self.checkpoint_manager
        start_time = time.time()
        time_budget_sec = (time_budget_minutes * 60.0) if time_budget_minutes else None
        k = self.p4_cfg.grad_accum_steps
        warmup_iters = max(
            self.p4_cfg.min_warmup_iters,
            int(target_steps * self.p4_cfg.warmup_ratio),
        )

        for step in range(self.current_step, target_steps):
            self.current_step = step
            elapsed_session = time.time() - start_time
            total_elapsed = self.total_elapsed_sec + elapsed_session

            if time_budget_sec and elapsed_session >= time_budget_sec:
                print(f"[TIME LIMIT REACHED] Stopping at step {step}.")
                break

            lr = get_cosine_lr(
                step,
                warmup_iters=warmup_iters,
                lr_decay_iters=target_steps,
                max_lr=self.p4_cfg.learning_rate,
                min_lr=self.p4_cfg.min_lr,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Gradient accumulation
            accum_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            for _ in range(k):
                x, y = get_memmap_batch(
                    self.train_bin, self.config.block_size, micro_batch_size, self.device
                )
                use_autocast = self.device.type == "cuda" and self.autocast_dtype in (
                    torch.bfloat16,
                    torch.float16,
                )
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=use_autocast,
                ):
                    outputs = self.model(x, y)
                    loss = (outputs[1] if isinstance(outputs, tuple) else outputs) / k

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_loss += loss.item()
                self.tokens_processed += x.numel()

            if observer is not None:
                observer.record_step(
                    step=step + 1,
                    train_loss=accum_loss,
                    lr=lr,
                    speed_tok_s=0.0,
                    vram_mb=0.0,
                    elapsed_min=total_elapsed / 60.0,
                )

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                if self.p4_cfg.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p4_cfg.max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.p4_cfg.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p4_cfg.max_norm)
                self.optimizer.step()

            # Evaluation & Checkpoint
            if (step + 1) % self.p4_cfg.eval_interval_steps == 0 or (step + 1) == target_steps:
                val_loss, val_ppl = self.evaluate(num_batches=eval_batches, batch_size=micro_batch_size)
                print(f"--> [EVAL @ Step {step+1}] Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    if mgr:
                        mgr.save(
                            phase_tag=phase_tag,
                            model=self.model,
                            optimizer=self.optimizer,
                            config=self.config,
                            step=step + 1,
                            val_loss=val_loss,
                            tokens_processed=self.tokens_processed,
                            elapsed_sec=total_elapsed,
                            scaler=self.scaler,
                            only_save_best=True,
                        )

                if generation_callback:
                    generation_callback(self.model, step + 1)

        total_time = self.total_elapsed_sec + (time.time() - start_time)
        return {
            "step": self.current_step + 1,
            "tokens_processed": self.tokens_processed,
            "best_val_loss": self.best_val_loss,
            "elapsed_seconds": total_time,
        }
