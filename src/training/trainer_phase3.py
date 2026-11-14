"""
Phase 3 Modern Training Dynamics Orchestrator (src/training/trainer_phase3.py)

Phase-specific extensions for Era 2 Training Dynamics:
- Inherits shared training loop, precision policy, and checkpointing from BaseTrainer.
- Specializes for FlashAttention SDPA, BF16 Mixed Precision, and Fused AdamW.
- Provides independent validation RNG streams and backward gradient parity verification.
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
from src.training.base_trainer import BaseTrainer, BaseTrainingConfig
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer_phase3 import configure_optimizers_phase3
from src.training.scheduler import get_cosine_lr


@dataclass
class Phase3TrainingConfig(BaseTrainingConfig):
    """Explicit configuration contract for Phase 3 training runs."""
    precision: str = "bf16"
    allow_tf32: bool = True
    use_flash_sdp: bool = True
    fused_optimizer: bool = True
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_accum_steps: int = 1
    max_norm: float = 1.0
    warmup_ratio: float = 0.05
    min_warmup_iters: int = 20
    eval_batches: int = 20
    checkpoint_interval_steps: int = 1000
    eval_interval_steps: int = 1000


class TrainerPhase3(BaseTrainer):
    """
    Era 2 Production Trainer implementing modern efficiency dynamics,
    FlashAttention SDPA, BF16 AMP, and isolated checkpoint management.
    """

    def __init__(
        self,
        model: GPTModel,
        model_config: ModelConfig,
        train_config: Phase3TrainingConfig,
        train_bin: Union[str, Path],
        val_bin: Union[str, Path],
        device: torch.device,
    ):
        super().__init__(
            model=model,
            config=model_config,
            train_bin_path=train_bin,
            val_bin_path=val_bin,
            training_config=train_config,
            device=device,
            phase_tag="phase3_training_dynamics",
        )
        self.model_config = model_config
        self.train_config = train_config
        self.opt_audit = self.opt_metadata

        # Parity precision attributes expected by unit tests
        has_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        req_precision = train_config.precision.lower()

        if req_precision == "bf16":
            if has_cuda and torch.cuda.is_bf16_supported():
                self.use_amp = True
                self.amp_dtype = torch.bfloat16
                self.resolved_precision = "bf16"
            elif has_cuda:
                self.use_amp = True
                self.amp_dtype = torch.float16
                self.resolved_precision = "fp16 (fallback from bf16)"
            else:
                self.use_amp = False
                self.amp_dtype = torch.float32
                self.resolved_precision = "fp32 (cpu fallback)"
        elif req_precision == "fp16":
            if has_cuda:
                self.use_amp = True
                self.amp_dtype = torch.float16
                self.resolved_precision = "fp16"
            else:
                self.use_amp = False
                self.amp_dtype = torch.float32
                self.resolved_precision = "fp32 (cpu fallback)"
        else:
            self.use_amp = False
            self.amp_dtype = torch.float32
            self.resolved_precision = "fp32"

    def _setup_optimizer(self) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """Phase 3 optimizer setup using disjoint parameter groups and fused kernel check."""
        return configure_optimizers_phase3(
            self.model,
            weight_decay=self.train_cfg.weight_decay,
            learning_rate=self.train_cfg.learning_rate,
            betas=self.train_cfg.betas,
            fused=self.train_cfg.fused_optimizer,
            device_type=self.device.type,
        )

    def evaluate(self, batch_size: int = 64, num_batches: int = 20) -> float:
        """Evaluates model over validation split without altering training RNG."""
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for _ in range(num_batches):
                xb, yb = get_memmap_batch(
                    self.val_bin, self.model_config.block_size, batch_size, self.device
                )
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    _, loss, _ = self.model(xb, yb)
                total_loss += loss.item()

        self.model.train()
        return total_loss / max(1, num_batches)

    def train(
        self,
        max_steps: Optional[int] = None,
        time_budget_minutes: Optional[float] = None,
        batch_size: int = 64,
        phase_tag: str = "phase3_training_dynamics",
        checkpoint_manager: Optional[CheckpointManager] = None,
        observer: Optional[ExperimentObserver] = None,
        generation_callback: Optional[Callable[[GPTModel, int], None]] = None,
    ) -> Dict:
        """Executes Phase 3 training loop bounded by steps or time."""
        mgr = checkpoint_manager or self.checkpoint_manager
        start_time = time.time()
        time_budget_sec = (time_budget_minutes * 60.0) if time_budget_minutes else None
        target_steps = (self.current_step + max_steps) if max_steps else self.train_config.total_steps
        warmup_iters = max(
            self.train_config.min_warmup_iters,
            int(target_steps * self.train_config.warmup_ratio),
        )

        for step in range(self.current_step, target_steps):
            self.current_step = step
            elapsed_session = time.time() - start_time
            total_elapsed = self.total_elapsed_sec + elapsed_session

            if time_budget_sec and elapsed_session >= time_budget_sec:
                print(f"[TIME LIMIT] Allocated {time_budget_minutes}m completed. Stopping.")
                break

            lr = get_cosine_lr(
                step,
                warmup_iters=warmup_iters,
                lr_decay_iters=target_steps,
                max_lr=self.train_config.learning_rate,
                min_lr=self.train_config.min_lr,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Gradient accumulation
            accum_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)
            k = self.train_config.grad_accum_steps

            for _ in range(k):
                xb, yb = get_memmap_batch(
                    self.train_bin, self.model_config.block_size, batch_size, self.device
                )
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    _, loss, _ = self.model(xb, yb)
                    loss = loss / k

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_loss += loss.item()
                self.tokens_processed += xb.numel()

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                if self.train_config.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.train_config.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.max_norm)
                self.optimizer.step()

            # Periodic eval & checkpoint
            if (step + 1) % self.train_config.eval_interval_steps == 0 or (step + 1) == target_steps:
                val_loss = self.evaluate(batch_size=batch_size, num_batches=self.train_config.eval_batches)
                val_ppl = math.exp(min(20.0, val_loss))
                print(f"--> [EVAL @ Step {step+1}] Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    if mgr:
                        mgr.save(
                            phase_tag=phase_tag,
                            model=self.model,
                            optimizer=self.optimizer,
                            config=self.model_config,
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
            "final_step": self.current_step + 1,
            "tokens_processed": self.tokens_processed,
            "best_val_loss": self.best_val_loss,
            "elapsed_seconds": total_time,
        }
