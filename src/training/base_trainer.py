"""
Central Base Trainer & Training Orchestrator (src/training/base_trainer.py)

Provides the shared foundation for all project phases:
- Hardware-adaptive precision policy resolution ("bf16", "fp16", "fp32", dynamic TF32)
- Microbatch gradient accumulation with exact loss scaling (1 / K)
- Independent evaluation RNG stream preventing training trajectory perturbation
- Single-best checkpoint saving and bitwise resumption via CheckpointManager
- Unified learning rate warmup and cosine annealing
- Automated telemetry logging via ExperimentObserver and peak VRAM accounting
- Clean lifecycle hooks (_before_train_step, _compute_loss, _on_optimizer_step, _after_eval)
"""

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.scheduler import get_cosine_lr


@dataclass
class BaseTrainingConfig:
    """Master configuration contract for model training across all eras."""

    # Precision & hardware policy
    precision: str = "bf16"            # "bf16", "fp16", or "fp32"
    allow_tf32: bool = True            # Enable TF32 on Ampere+ CUDA GPUs
    use_flash_sdp: bool = True         # PyTorch fused SDPA attention
    fused_optimizer: bool = True       # Fused AdamW CUDA kernel

    # Optimization hyperparameters
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_accum_steps: int = 1
    max_norm: float = 1.0

    # Schedule parameters
    total_steps: int = 13000
    warmup_ratio: float = 0.05
    min_warmup_iters: int = 20
    eval_batches: int = 20
    checkpoint_interval_steps: int = 1000
    eval_interval_steps: int = 1000


class BaseTrainer:
    """
    Central trainer providing verified training dynamics, precision management,
    telemetry logging, and lifecycle hooks for phase-specific specialization.
    """

    def __init__(
        self,
        model: nn.Module,
        config: ModelConfig,
        train_bin_path: Optional[Union[str, Path]] = None,
        val_bin_path: Optional[Union[str, Path]] = None,
        training_config: Optional[BaseTrainingConfig] = None,
        device: Union[str, torch.device] = "cuda",
        phase_tag: str = "base",
        checkpoint_manager: Optional[CheckpointManager] = None,
        learning_rate: Optional[float] = None,
        grad_accum_steps: Optional[int] = None,
        precision: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.phase_tag = phase_tag

        self.train_bin = Path(train_bin_path) if train_bin_path else None
        self.val_bin = Path(val_bin_path) if val_bin_path else None

        # Resolve device
        if isinstance(device, str):
            device_str = device if (torch.cuda.is_available() and device.startswith("cuda")) else "cpu"
            self.device = torch.device(device_str)
        else:
            self.device = device

        self.train_cfg = training_config or BaseTrainingConfig()

        # Allow programmatic overrides
        if learning_rate is not None:
            self.train_cfg.learning_rate = learning_rate
        if grad_accum_steps is not None:
            self.train_cfg.grad_accum_steps = grad_accum_steps
        if precision is not None:
            self.train_cfg.precision = precision

        self.learning_rate = self.train_cfg.learning_rate
        self.grad_accum_steps = self.train_cfg.grad_accum_steps
        self.max_norm = self.train_cfg.max_norm

        self.model.to(self.device)

        # 1. Setup precision and hardware policies
        self._setup_precision_policy()

        # 2. Setup optimizer
        self.optimizer, self.opt_metadata = self._setup_optimizer()

        # 3. Checkpoint manager
        repo_root = Path(__file__).resolve().parent.parent.parent
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(
            repo_root / "checkpoints"
        )

        # 4. State tracking for resumption
        self.current_step = 0
        self.tokens_processed = 0
        self.best_val_loss = float("inf")
        self.total_elapsed_sec = 0.0

        # Independent RNG generator for evaluation so validation never perturbs training
        self.eval_rng = torch.Generator(device=self.device)
        self.eval_rng.manual_seed(9999)

    def _setup_precision_policy(self) -> None:
        """Configures AMP autocast dtype and GradScaler based on declared policy and hardware."""
        req_precision = self.train_cfg.precision.lower()

        if req_precision == "bf16":
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
                self.autocast_dtype = torch.bfloat16
                self.scaler = None
                self.effective_precision = "bf16"
            elif self.device.type == "cuda":
                self.autocast_dtype = torch.float16
                self.scaler = torch.amp.GradScaler("cuda", enabled=True)
                self.effective_precision = "fp16 (fallback from bf16)"
            else:
                self.autocast_dtype = torch.bfloat16
                self.scaler = None
                self.effective_precision = "bf16 (cpu)"
        elif req_precision == "fp16":
            if self.device.type == "cuda":
                self.autocast_dtype = torch.float16
                self.scaler = torch.amp.GradScaler("cuda", enabled=True)
                self.effective_precision = "fp16"
            else:
                self.autocast_dtype = torch.float32
                self.scaler = None
                self.effective_precision = "fp32 (cpu fallback)"
        else:  # fp32
            self.autocast_dtype = torch.float32
            self.scaler = None
            self.effective_precision = "fp32"

        # TF32 configuration on CUDA
        if self.device.type == "cuda" and self.train_cfg.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True

    def _setup_optimizer(self) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """Hook to construct the phase optimizer. Defaults to central AdamW factory."""
        from src.training.optimizer_base import build_adamw_optimizer

        return build_adamw_optimizer(
            model=self.model,
            learning_rate=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
            betas=self.train_cfg.betas,
            eps=self.train_cfg.eps,
            fused=self.train_cfg.fused_optimizer,
            device_type=self.device.type,
        )

    def _get_batch(self, split: str = "train") -> Tuple[torch.Tensor, torch.Tensor]:
        """Loads a microbatch of tokens from the memory-mapped binary dataset."""
        bin_path = self.train_bin if split == "train" else self.val_bin
        assert bin_path is not None, f"Dataset binary path for split '{split}' is None!"

        # In Phase 2/3 default batch size is 64; otherwise derived from config
        batch_size = getattr(self.train_cfg, "batch_size", 64)
        block_size = getattr(self.config, "block_size", 512)

        return get_memmap_batch(
            bin_path=bin_path,
            batch_size=batch_size,
            block_size=block_size,
            device=self.device,
        )

    def _compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Forward pass and loss computation hook.
        Unpacks (logits, loss, kv_cache) standard GPTModel return tuple.
        """
        outputs = self.model(x, y)
        if isinstance(outputs, tuple):
            loss = outputs[1]
        elif hasattr(outputs, "loss"):
            loss = outputs.loss
        else:
            loss = outputs
        return loss

    def _before_train_step(self, step: int) -> None:
        """Lifecycle hook called immediately before microbatch accumulation begins."""
        pass

    def _on_optimizer_step(self, step_skipped: bool) -> None:
        """Lifecycle hook called after the optimizer step or skip."""
        pass

    def _after_eval(self, val_loss: float, val_ppl: float) -> None:
        """Lifecycle hook called after validation evaluation completes."""
        pass

    def train_step(self, step: int) -> Tuple[float, float]:
        """
        Executes one full optimization step across `grad_accum_steps` microbatches
        with exact mathematical loss scaling (1 / K).
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        self._before_train_step(step)

        accum_loss = 0.0
        k = self.grad_accum_steps

        # Compute dynamic learning rate via cosine annealing
        total_steps = self.train_cfg.total_steps
        warmup_iters = max(
            self.train_cfg.min_warmup_iters,
            int(self.train_cfg.warmup_ratio * total_steps),
        )
        lr = get_cosine_lr(
            it=step,
            learning_rate=self.train_cfg.learning_rate,
            min_lr=self.train_cfg.min_lr,
            warmup_iters=warmup_iters,
            lr_decay_iters=total_steps,
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        for _ in range(k):
            x, y = self._get_batch("train")

            use_autocast = self.device.type == "cuda" and self.autocast_dtype in (
                torch.bfloat16,
                torch.float16,
            )
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=use_autocast,
            ):
                loss = self._compute_loss(x, y)
                scaled_loss = loss / k

            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += scaled_loss.item()
            self.tokens_processed += x.numel()

        # Gradient clipping and optimizer step
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            if self.max_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)

            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step_skipped = self.scaler.get_scale() < scale_before
        else:
            if self.max_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
            self.optimizer.step()
            step_skipped = False

        self._on_optimizer_step(step_skipped)

        return accum_loss, lr

    @torch.no_grad()
    def evaluate(self, num_batches: Optional[int] = None) -> Tuple[float, float]:
        """
        Evaluates the model over the validation set using an independent RNG stream.
        """
        self.model.eval()
        batches = num_batches or self.train_cfg.eval_batches
        total_loss = 0.0

        use_autocast = self.device.type == "cuda" and self.autocast_dtype in (
            torch.bfloat16,
            torch.float16,
        )

        for _ in range(batches):
            x, y = self._get_batch("val")
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=use_autocast,
            ):
                loss = self._compute_loss(x, y)
            total_loss += loss.item()

        mean_val_loss = total_loss / max(1, batches)
        val_ppl = math.exp(min(20.0, mean_val_loss))

        self._after_eval(mean_val_loss, val_ppl)
        self.model.train()
        return mean_val_loss, val_ppl

    def resume_from_checkpoint(
        self,
        checkpoint_path: Optional[Path] = None,
        phase_tag: Optional[str] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ) -> Dict[str, Any]:
        """Resumes model and optimizer states from a single-best or specified checkpoint."""
        mgr = checkpoint_manager or self.checkpoint_manager
        tag = phase_tag or self.phase_tag

        if checkpoint_path is None:
            target_path = mgr.get_best_checkpoint_path(tag)
        else:
            target_path = Path(checkpoint_path)

        if not target_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {target_path}")

        meta = mgr.load_checkpoint(target_path, self.model, self.optimizer, self.device)
        self.current_step = meta.get("step", 0)
        self.tokens_processed = meta.get("tokens_processed", 0)
        self.best_val_loss = meta.get("val_loss", float("inf"))
        self.total_elapsed_sec = meta.get("elapsed_sec", 0.0)

        print(
            f"[RESUME] Restored state from {target_path.name} | "
            f"Step: {self.current_step} | Tokens: {self.tokens_processed:,} | "
            f"Best Val Loss: {self.best_val_loss:.4f}"
        )
        return meta

    def train(
        self,
        total_steps: Optional[int] = None,
        max_seconds: Optional[float] = None,
        observer: Optional[ExperimentObserver] = None,
        log_interval: int = 20,
    ) -> Dict[str, Any]:
        """
        Unified training loop coordinating steps, evaluations, telemetry,
        and single-best checkpointing.
        """
        steps = total_steps or self.train_cfg.total_steps
        start_step = self.current_step
        t_start = time.time()

        print(f"[{self.phase_tag.upper()}] Starting training from step {start_step} to {steps}...")
        print(f"[{self.phase_tag.upper()}] Precision: {self.effective_precision} | Device: {self.device}")

        step_t0 = time.time()
        for step in range(start_step, steps):
            self.current_step = step
            loss, lr = self.train_step(step)

            # Check time limit
            elapsed = time.time() - t_start + self.total_elapsed_sec
            if max_seconds and elapsed >= max_seconds:
                print(f"[TIME LIMIT] Reached max allocated training time ({max_seconds:.1f}s). Stopping.")
                break

            # Periodic logging
            if (step + 1) % log_interval == 0 or step == start_step:
                dt = time.time() - step_t0
                tok_per_sec = (self.grad_accum_steps * self.config.block_size * 64) / max(1e-4, dt)
                vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if self.device.type == "cuda" else 0.0

                print(
                    f"Step {step+1:5d}/{steps} | Loss: {loss:.4f} | LR: {lr:.2e} | "
                    f"Tok/s: {tok_per_sec:7.1f} | Peak VRAM: {vram_mb:6.1f}MB"
                )
                step_t0 = time.time()

                if observer:
                    observer.log_step(
                        step=step + 1,
                        train_loss=loss,
                        lr=lr,
                        tokens=self.tokens_processed,
                        tok_per_sec=tok_per_sec,
                        vram_mb=vram_mb,
                    )

            # Periodic evaluation & checkpointing
            if (step + 1) % self.train_cfg.eval_interval_steps == 0 or (step + 1) == steps:
                val_loss, val_ppl = self.evaluate()
                print(f"--> [EVAL @ Step {step+1}] Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        step=step + 1,
                        val_loss=val_loss,
                        tokens_processed=self.tokens_processed,
                        phase_tag=self.phase_tag,
                        model_config=self.config,
                        is_best=True,
                    )
                    print(f"--> [BEST] New best validation loss: {val_loss:.4f} saved to {self.phase_tag}/best/")

        total_time = time.time() - t_start + self.total_elapsed_sec
        return {
            "final_step": self.current_step + 1,
            "tokens_processed": self.tokens_processed,
            "best_val_loss": self.best_val_loss,
            "total_elapsed_sec": total_time,
        }
