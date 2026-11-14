"""
Phase 2 GPT-2 Baseline Trainer Orchestrator (src/training/trainer_phase2.py)

Phase-specific extensions for Era 1 (GPT-2 Baseline):
- Inherits verified training dynamics, precision policy, and checkpointing from BaseTrainer.
- Configured specifically for Pre-LN LayerNorm, Learned Positional Embeddings, and standard causal attention.
- Preserves legacy Trainer signatures and run_phase_experiment runner.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Union

import torch

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.data.drive_cache import ensure_dataset_ready
from src.model.transformer import GPTModel
from src.training.base_trainer import BaseTrainer, BaseTrainingConfig
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer import configure_optimizers
from src.training.scheduler import get_cosine_lr


@dataclass
class Phase2TrainingConfig(BaseTrainingConfig):
    """Configuration contract for Phase 2 Era 1 GPT-2 Baseline."""
    precision: str = "fp32"
    use_flash_sdp: bool = False
    fused_optimizer: bool = False
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    grad_accum_steps: int = 1
    max_norm: float = 1.0
    eval_batches: int = 20
    checkpoint_interval_steps: int = 1000
    eval_interval_steps: int = 1000


class TrainerPhase2(BaseTrainer):
    """
    Era 1 GPT-2 Baseline Production Trainer.
    Inherits core training loop from BaseTrainer with Phase 2 defaults.
    """

    def __init__(
        self,
        model: GPTModel,
        config: ModelConfig,
        train_bin: Union[str, Path],
        val_bin: Union[str, Path],
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.1,
        grad_accum_steps: int = 1,
        max_norm: float = 1.0,
        training_config: Optional[Phase2TrainingConfig] = None,
    ):
        p2_cfg = training_config or Phase2TrainingConfig()
        p2_cfg.learning_rate = learning_rate
        p2_cfg.weight_decay = weight_decay
        p2_cfg.grad_accum_steps = grad_accum_steps
        p2_cfg.max_norm = max_norm

        super().__init__(
            model=model,
            config=config,
            train_bin_path=train_bin,
            val_bin_path=val_bin,
            training_config=p2_cfg,
            device=device,
            phase_tag="phase2_gpt2_baseline",
        )

        # Legacy aliases for full backward compatibility
        self.use_amp = (self.device.type == "cuda")
        self.amp_dtype = self.autocast_dtype

    def evaluate(self, batch_size: int = 16, num_batches: int = 20) -> float:
        """Evaluates model over validation split, returning mean scalar loss."""
        self.model.eval()
        losses = []
        for _ in range(num_batches):
            vx, vy = get_memmap_batch(
                self.val_bin, self.config.block_size, batch_size, self.device
            )
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.autocast_dtype, enabled=self.use_amp
            ):
                outputs = self.model(vx, vy)
                loss = outputs[1] if isinstance(outputs, tuple) else outputs
            losses.append(loss.item())
        self.model.train()
        return sum(losses) / max(1, len(losses))

    def train(
        self,
        max_steps: Optional[int] = 1000,
        time_budget_minutes: Optional[float] = None,
        batch_size: int = 64,
        phase_tag: str = "phase2_gpt2_baseline",
        checkpoint_manager: Optional[CheckpointManager] = None,
        observer: Optional[ExperimentObserver] = None,
        generation_callback: Optional[Callable] = None,
        eval_interval_steps: int = 250,
        checkpoint_interval_steps: int = 250,
    ) -> Dict:
        """Phase 2 training execution coordinating time/step limits and telemetry."""
        mgr = checkpoint_manager or self.checkpoint_manager
        max_seconds = (time_budget_minutes * 60) if time_budget_minutes else None
        start_time = time.time()
        step_t0 = time.time()

        target_steps = (self.current_step + max_steps) if max_steps is not None else 1000
        for step in range(self.current_step, target_steps):
            self.current_step = step + 1
            lr = get_cosine_lr(
                it=step,
                max_lr=self.learning_rate,
                min_lr=self.train_cfg.min_lr,
                warmup_iters=max(20, int(0.05 * target_steps)),
                lr_decay_iters=target_steps,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Microbatch accumulation
            accum_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)
            for _ in range(self.grad_accum_steps):
                x, y = get_memmap_batch(
                    self.train_bin, self.config.block_size, batch_size, self.device
                )
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.autocast_dtype, enabled=self.use_amp
                ):
                    outputs = self.model(x, y)
                    loss = (outputs[1] if isinstance(outputs, tuple) else outputs) / self.grad_accum_steps

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                accum_loss += loss.item()
                self.tokens_processed += x.numel()

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                if self.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
                self.optimizer.step()

            total_elapsed = self.total_elapsed_sec + (time.time() - start_time)

            if max_seconds and total_elapsed >= max_seconds:
                print(f"[TIME LIMIT REACHED] Stopping training after {total_elapsed:.1f}s.")
                break

            if step % 50 == 0 or step == self.current_step:
                tokens_sec = self.tokens_processed / max(1e-5, total_elapsed)
                vram_mb = (
                    torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                    if self.device.type == "cuda"
                    else 0.0
                )
                print(
                    f"Step {step:6,d} | Loss: {accum_loss:.4f} | LR: {lr:.2e} | "
                    f"Speed: {tokens_sec:,.0f} tok/s | VRAM: {vram_mb:.0f} MB | "
                    f"Elapsed: {total_elapsed / 60:.1f}m"
                )

            if (step + 1) % eval_interval_steps == 0 or (step + 1) == max_steps:
                val_loss = self.evaluate(batch_size=batch_size, num_batches=20)
                val_ppl = math.exp(min(20.0, val_loss))
                print(f"--> [EVAL @ step {step+1:,}] Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

                if mgr:
                    res = mgr.save(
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
                    if res["is_best"]:
                        self.best_val_loss = val_loss
                        print(f"    * [NEW BEST MODEL] Saved best checkpoint (loss: {val_loss:.4f})")

                if generation_callback:
                    generation_callback(self.model, step + 1)

        total_time = self.total_elapsed_sec + (time.time() - start_time)
        return {
            "final_step": self.current_step,
            "best_val_loss": self.best_val_loss,
            "tokens_processed": self.tokens_processed,
            "elapsed_seconds": total_time,
        }


def run_phase_experiment(
    phase_tag: str,
    config: ModelConfig,
    drive_project_root: Path,
    local_scratch_root: Path,
    max_steps: Optional[int] = 200,
    time_budget_minutes: Optional[float] = None,
    batch_size: int = 16,
    grad_accum_steps: int = 1,
    learning_rate: float = 1e-3,
    dataset_name: str = "tinyshakespeare",
    tokenizer_name: str = "char",
    checkpoint_manager: Optional[CheckpointManager] = None,
) -> Dict:
    """Convenience experiment runner for Phase 2."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_bin, val_bin, manifest = ensure_dataset_ready(
        dataset_name=dataset_name,
        tokenizer_name=tokenizer_name,
        drive_project_root=drive_project_root,
        local_scratch_root=local_scratch_root,
    )
    config.vocab_size = manifest["vocab_size"]

    model = GPTModel(config)
    obs_dir = drive_project_root / "logs" / "observations"
    observer = ExperimentObserver(obs_dir, phase_tag)
    ckpt_mgr = checkpoint_manager or CheckpointManager(drive_project_root / "checkpoints")

    trainer = TrainerPhase2(
        model=model,
        config=config,
        train_bin=train_bin,
        val_bin=val_bin,
        device=device,
        learning_rate=learning_rate,
        grad_accum_steps=grad_accum_steps,
    )
    return trainer.train(
        max_steps=max_steps,
        time_budget_minutes=time_budget_minutes,
        batch_size=batch_size,
        phase_tag=phase_tag,
        checkpoint_manager=ckpt_mgr,
        observer=observer,
    )
