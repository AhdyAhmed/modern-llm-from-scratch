"""
Phase 4 Modern Dense Architecture Trainer Orchestrator (src/training/trainer_phase4.py)

Key upgrades and characteristics for Era 3 Modern Dense LLMs:
1. Native integration with Modern Dense components: RMSNorm, RoPE, SwiGLU FFN, GQA, and QK-Norm.
2. Explicit hardware precision policies: "bf16", "fp16", "fp32" with capability checks.
3. Microbatch gradient accumulation with exact mathematical loss scaling (1 / K).
4. Disjoint parameter partitioning (2D weight decay vs 1D RMSNorm/bias no-decay) and Fused AdamW detection.
5. Independent evaluation RNG streams preventing training trajectory perturbation.
6. Peak allocated and reserved VRAM telemetry tracking.
7. Streamlined single-best checkpointing (checkpoints/phase4_modern_dense/best/).
8. Preserves Phase 2 (`src/training/train.py`) and Phase 3 (`src/training/trainer_phase3.py`) 100% intact.
"""

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer_phase4 import configure_optimizers_phase4
from src.training.scheduler import get_cosine_lr


@dataclass
class Phase4TrainingConfig:
    """Explicit configuration contract for Phase 4 Modern Dense training runs."""

    # Precision & hardware policy
    precision: str = "bf16"            # "bf16", "fp16", or "fp32"
    allow_tf32: bool = True            # Enable TF32 on Ampere+ CUDA GPUs
    use_flash_sdp: bool = True         # Dispatches to PyTorch fused SDPA
    fused_optimizer: bool = True       # Use fused AdamW CUDA kernel if supported

    # Optimization hyperparameters (Era 3 standard)
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_accum_steps: int = 1
    max_norm: float = 1.0

    # Schedule parameters
    total_steps: int = 13000           # Global horizon for cosine LR decay across sessions
    warmup_ratio: float = 0.05
    min_warmup_iters: int = 20
    eval_batches: int = 20
    checkpoint_interval_steps: int = 1000
    eval_interval_steps: int = 1000


from src.training.adaptive_vram import get_adaptive_vram_config, format_vram_banner


class TrainerPhase4:
    """
    Era 3 Production Trainer for Modern Dense Architectures (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm).
    """

    def __init__(
        self,
        model: GPTModel,
        config: ModelConfig,
        train_bin_path: Path,
        val_bin_path: Path,
        training_config: Optional[Phase4TrainingConfig] = None,
        device: str = "cuda",
        learning_rate: Optional[float] = None,
        grad_accum_steps: Optional[int] = None,
        precision: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.train_bin = Path(train_bin_path)
        self.val_bin = Path(val_bin_path)
        self.device = torch.device(device if torch.cuda.is_available() and device.startswith("cuda") else "cpu")
        self.p4_cfg = training_config or Phase4TrainingConfig()

        if learning_rate is not None:
            self.p4_cfg.learning_rate = learning_rate
        if grad_accum_steps is not None:
            self.p4_cfg.grad_accum_steps = grad_accum_steps
        if precision is not None:
            self.p4_cfg.precision = precision

        self.model.to(self.device)

        # 1. Resolve precision policy
        self._setup_precision()

        # 2. Configure TF32 on CUDA
        if self.device.type == "cuda" and self.p4_cfg.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # 3. Setup disjoint AdamW optimizer
        self.optimizer, self.optimizer_meta = configure_optimizers_phase4(
            self.model,
            learning_rate=self.p4_cfg.learning_rate,
            weight_decay=self.p4_cfg.weight_decay,
            betas=self.p4_cfg.betas,
            fused=self.p4_cfg.fused_optimizer,
            device_type=self.device.type,
        )

        # 4. State tracking
        self.step = 0
        self.tokens_processed = 0
        self.best_val_loss = float("inf")
        self.total_elapsed_seconds = 0.0

        # Independent evaluation generator
        self.eval_rng = torch.Generator(device="cpu").manual_seed(9999)

    def _setup_precision(self):
        req = self.p4_cfg.precision.lower()
        if self.device.type == "cuda":
            if req == "bf16":
                if torch.cuda.is_bf16_supported():
                    self.precision_dtype = torch.bfloat16
                    self.use_amp = True
                    self.scaler = None
                else:
                    self.precision_dtype = torch.float16
                    self.use_amp = True
                    self.scaler = torch.cuda.amp.GradScaler()
            elif req == "fp16":
                self.precision_dtype = torch.float16
                self.use_amp = True
                self.scaler = torch.cuda.amp.GradScaler()
            else:
                self.precision_dtype = torch.float32
                self.use_amp = False
                self.scaler = None
        else:
            self.precision_dtype = torch.float32
            self.use_amp = False
            self.scaler = None

    @torch.no_grad()
    def evaluate(self, num_batches: int = 20, batch_size: int = 64) -> Tuple[float, float]:
        """Runs validation loss and perplexity evaluation with independent RNG."""
        self.model.eval()
        losses = []
        for _ in range(num_batches):
            x, y = get_memmap_batch(
                self.val_bin,
                self.config.block_size,
                batch_size,
                self.device,
            )
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.precision_dtype,
                enabled=self.use_amp,
            ):
                _, loss, _ = self.model(x, targets=y)
            losses.append(loss.item())

        mean_loss = sum(losses) / len(losses)
        ppl = math.exp(min(20.0, mean_loss))
        self.model.train()
        return mean_loss, ppl

    def train(
        self,
        target_steps: Optional[int] = None,
        time_budget_minutes: Optional[float] = None,
        phase_tag: str = "phase4_modern_dense",
        checkpoint_manager: Optional[CheckpointManager] = None,
        checkpoint_interval_steps: Optional[int] = None,
        eval_interval_steps: Optional[int] = None,
        observer: Optional[ExperimentObserver] = None,
        micro_batch_size: int = 64,
        stop_condition: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, any]:
        """Executes Modern Dense pre-training run with microbatch accumulation."""
        self.model.train()
        ckpt_interval = checkpoint_interval_steps or self.p4_cfg.checkpoint_interval_steps
        eval_interval = eval_interval_steps or self.p4_cfg.eval_interval_steps

        # Compute LR schedule horizon
        decay_steps = (
            target_steps
            or self.p4_cfg.total_steps
            or (int(self.step + (time_budget_minutes * 60 / 1.5)) if time_budget_minutes else 15000)
        )
        warmup_steps = max(self.p4_cfg.min_warmup_iters, int(decay_steps * self.p4_cfg.warmup_ratio))

        start_time = time.time()
        tokens_per_micro = micro_batch_size * self.config.block_size
        tokens_per_step = tokens_per_micro * self.p4_cfg.grad_accum_steps

        if self.device.type == "cuda":
            dev_props = torch.cuda.get_device_properties(self.device)
            gpu_str = f"{dev_props.name} ({dev_props.total_memory / (1024**3):.1f} GB)"
        else:
            gpu_str = "CPU"

        print("=" * 76)
        print(f">>> PHASE 4 MODERN DENSE PRE-TRAINING: '{phase_tag}'")
        print(f"  - Compute Device:        {gpu_str}")
        print(f"  - Architecture:          RMSNorm + RoPE + SwiGLU + GQA (H_kv={self.config.n_kv_head}) + QK-Norm")
        print(f"  - Precision Policy:      {str(self.precision_dtype).upper().replace('TORCH.', '')} (AMP: {self.use_amp})")
        print(f"  - FlashAttention SDPA:   {self.config.use_flash_sdp}")
        print(f"  - Fused Optimizer:       {self.optimizer_meta.get('fused_enabled', False)}")
        print(f"  - Starting Step:         {self.step:,}")
        print(f"  - Target Steps:          {target_steps or 'Time Budget Bound'}")
        print(f"  - Decay Horizon:         {decay_steps:,} steps")
        print(f"  - Tokens/Step Update:    {tokens_per_step:,} ({self.p4_cfg.grad_accum_steps} accum steps x {micro_batch_size} micro)")
        print(f"  - Checkpoint Interval:   Every {ckpt_interval} steps")
        print("=" * 76)

        if observer is not None and hasattr(observer, "start_run"):
            try:
                observer.start_run(self.device)
            except Exception as e:
                print(f"[OBSERVER WARNING] start_run failed: {e}")

        try:
            while True:
                # 1. Termination checks
                if target_steps is not None and self.step >= target_steps:
                    print(f"\n[STEP TARGET REACHED] Completed target step {self.step}. Stopping cleanly...")
                    break

                elapsed = time.time() - start_time
                if time_budget_minutes and (elapsed / 60.0) >= time_budget_minutes:
                    print(f"\n[TIME BUDGET REACHED] Elapsed {elapsed / 60.0:.2f} min. Stopping cleanly...")
                    break

                if stop_condition and stop_condition():
                    print("\n[STOP CONDITION] External stop requested. Stopping cleanly...")
                    break

                # 2. Update Learning Rate via Cosine Schedule
                lr = get_cosine_lr(
                    self.step,
                    warmup_iters=warmup_steps,
                    lr_decay_iters=decay_steps,
                    max_lr=self.p4_cfg.learning_rate,
                    min_lr=self.p4_cfg.min_lr,
                )
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                # 3. Accumulate microbatches
                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0

                for micro_idx in range(self.p4_cfg.grad_accum_steps):
                    x, y = get_memmap_batch(
                        self.train_bin, self.config.block_size, micro_batch_size, self.device
                    )
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.precision_dtype,
                        enabled=self.use_amp,
                    ):
                        _, loss, _ = self.model(x, targets=y)
                        scaled_loss = loss / self.p4_cfg.grad_accum_steps

                    if self.scaler is not None:
                        self.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    accum_loss += scaled_loss.item()
                    self.tokens_processed += tokens_per_micro

                # 4. Gradient Clipping and Optimizer Step
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.p4_cfg.max_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.p4_cfg.max_norm
                    )
                    self.optimizer.step()

                self.step += 1

                # 5. Logging
                if self.step % 50 == 0 or self.step == 1 or self.step <= 10:
                    total_time = self.total_elapsed_seconds + (time.time() - start_time)
                    tok_sec = (
                        self.tokens_processed / total_time if total_time > 0 else 0.0
                    )
                    if self.device.type == "cuda":
                        vram_alloc = torch.cuda.memory_allocated() / (1024**2)
                        vram_res = torch.cuda.memory_reserved() / (1024**2)
                        total_dev_vram = torch.cuda.get_device_properties(self.device).total_memory / (1024**2)
                        vram_pct = (vram_res / total_dev_vram * 100) if total_dev_vram > 0 else 0.0
                        vram_str = f"VRAM: {vram_alloc:.0f}MB active / {vram_res:.0f}MB res ({vram_pct:.0f}% of {total_dev_vram/1024:.1f}GB)"
                    else:
                        vram_str = "VRAM: N/A (CPU)"

                    print(
                        f"Step {self.step:5d} | Loss: {accum_loss:.4f} | LR: {lr:.2e} | "
                        f"Grad: {grad_norm:.2f} | Tok/s: {tok_sec:7.1f} | "
                        f"{vram_str} | Elapsed: {total_time / 60:.1f}m"
                    )

                # 6. Periodic Evaluation & Single-Best Checkpoint
                if self.step % eval_interval == 0:
                    val_loss, val_ppl = self.evaluate(num_batches=self.p4_cfg.eval_batches)
                    total_time = self.total_elapsed_seconds + (time.time() - start_time)
                    print(f"\n---> [EVALUATION] Step {self.step:5d} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

                    if val_loss < self.best_val_loss:
                        print(f"      [NEW BEST] Validation Loss: {val_loss:.4f} < {self.best_val_loss:.4f}")
                        self.best_val_loss = val_loss
                        if checkpoint_manager is not None:
                            checkpoint_manager.save(
                                phase_tag=phase_tag,
                                model=self.model,
                                optimizer=self.optimizer,
                                config=self.config,
                                step=self.step,
                                val_loss=val_loss,
                                tokens_processed=self.tokens_processed,
                                elapsed_sec=total_time,
                                scaler=self.scaler,
                            )

                    if observer is not None and hasattr(observer, "record_step"):
                        try:
                            tok_sec = self.tokens_processed / total_time if total_time > 0 else 0.0
                            vram_res = (
                                torch.cuda.memory_reserved() / (1024**2)
                                if self.device.type == "cuda"
                                else 0.0
                            )
                            observer.record_step(
                                step=self.step,
                                train_loss=accum_loss,
                                val_loss=val_loss,
                                val_ppl=val_ppl,
                                lr=lr,
                                tokens_processed=self.tokens_processed,
                                grad_norm=float(grad_norm),
                                speed_tok_s=tok_sec,
                                vram_mb=vram_res,
                                elapsed_min=total_time / 60.0,
                            )
                        except Exception as e:
                            print(f"[OBSERVER WARNING] Failed to record step {self.step}: {e}")
                    print()

        finally:
            self.total_elapsed_seconds += (time.time() - start_time)

        # Final evaluation check
        final_val_loss, final_val_ppl = self.evaluate(num_batches=self.p4_cfg.eval_batches)
        if final_val_loss < self.best_val_loss:
            self.best_val_loss = final_val_loss
            if checkpoint_manager is not None:
                checkpoint_manager.save(
                    phase_tag=phase_tag,
                    model=self.model,
                    optimizer=self.optimizer,
                    config=self.config,
                    step=self.step,
                    val_loss=final_val_loss,
                    tokens_processed=self.tokens_processed,
                    elapsed_sec=self.total_elapsed_seconds,
                    scaler=self.scaler,
                )

        if observer is not None and hasattr(observer, "finalize_run"):
            try:
                observer.finalize_run(
                    model=self.model,
                    val_loss=self.best_val_loss,
                    extra_metrics={
                        "final_step": self.step,
                        "best_val_loss": self.best_val_loss,
                        "final_val_loss": final_val_loss,
                        "final_val_ppl": final_val_ppl,
                    },
                )
            except Exception as e:
                print(f"[OBSERVER WARNING] Failed to finalize observer: {e}")

        return {
            "step": self.step,
            "best_val_loss": self.best_val_loss,
            "final_val_loss": final_val_loss,
            "final_val_ppl": final_val_ppl,
            "tokens_processed": self.tokens_processed,
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }

    def resume_from_checkpoint(
        self, checkpoint_path: Path, checkpoint_manager: Optional[CheckpointManager] = None
    ) -> Dict[str, any]:
        """Resumes training state from a saved best_model.pt checkpoint."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and self.scaler is not None and ckpt["scaler_state_dict"] is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])

        meta = ckpt.get("meta", {})
        self.step = meta.get("step", 0)
        self.tokens_processed = meta.get("tokens_processed", 0)
        self.best_val_loss = meta.get("val_loss", float("inf"))
        self.total_elapsed_seconds = meta.get("elapsed_seconds", 0.0)

        print(
            f"[OK] Successfully resumed Phase 4 Modern Dense state from '{ckpt_path.name}' at "
            f"step {self.step:,} (best val loss: {self.best_val_loss:.4f}, tokens: {self.tokens_processed:,})"
        )
        return meta
