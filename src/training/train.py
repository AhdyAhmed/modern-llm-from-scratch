"""
End-to-End Training & Resuming Orchestrator (src/training/train.py)

Supports:
- Time-bounded training (e.g., train for exactly 60 or 120 minutes, then stop cleanly)
- Step-bounded training (e.g., train for 5,000 steps)
- Periodic checkpointing to prevent progress loss
- Best model tracking (overwritten only when validation loss improves)
- Seamless training resumption from any saved checkpoint
- Structured directory organization via `CheckpointManager`
"""

import math
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import torch

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.data.drive_cache import ensure_dataset_ready
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer import configure_optimizers
from src.training.scheduler import get_cosine_lr


class Trainer:
    """Production-grade trainer supporting time limits, resuming, and telemetry."""

    def __init__(
        self,
        model: GPTModel,
        config: ModelConfig,
        train_bin: Path,
        val_bin: Path,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.1,
        grad_accum_steps: int = 1,
        max_norm: float = 1.0,
    ):
        self.model = model.to(device)
        self.config = config
        self.train_bin = Path(train_bin)
        self.val_bin = Path(val_bin)
        self.device = device
        self.learning_rate = learning_rate
        self.grad_accum_steps = grad_accum_steps
        self.max_norm = max_norm

        self.optimizer = configure_optimizers(
            self.model, weight_decay=weight_decay, learning_rate=learning_rate
        )

        # Mixed precision setup
        self.use_amp = device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16)
        )

        # State tracking for resumption
        self.current_step = 0
        self.tokens_processed = 0
        self.best_val_loss = float("inf")
        self.total_elapsed_sec = 0.0

    def resume_from_checkpoint(
        self,
        checkpoint_path: Optional[Path] = None,
        phase_tag: Optional[str] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ) -> Dict:
        """Restores model, optimizer, scaler, and training iteration from best checkpoint."""
        if checkpoint_path is None:
            assert phase_tag and checkpoint_manager, "Provide checkpoint_path or (phase_tag and checkpoint_manager)"
            checkpoint_path = checkpoint_manager.root / phase_tag / "best" / "best_model.pt"

        checkpoint_path = Path(checkpoint_path)
        mgr = checkpoint_manager or CheckpointManager(checkpoint_path.parent.parent.parent)
        meta = mgr.load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            device=self.device,
        )
        self.current_step = meta.get("step", 0)
        self.tokens_processed = meta.get("tokens_processed", 0)
        self.best_val_loss = meta.get("val_loss", float("inf"))
        self.total_elapsed_sec = meta.get("elapsed_seconds", 0.0)
        print(
            f"[RESUMED FROM BEST] Restored model from {checkpoint_path} | "
            f"Step: {self.current_step:,} | Best Val Loss: {self.best_val_loss:.4f} | "
            f"Tokens Seen: {self.tokens_processed:,}"
        )
        return meta

    def train(
        self,
        max_steps: Optional[int] = None,
        time_budget_minutes: Optional[float] = None,
        batch_size: int = 16,
        phase_tag: str = "phase_run",
        checkpoint_manager: Optional[CheckpointManager] = None,
        checkpoint_interval_steps: int = 250,
        eval_interval_steps: int = 250,
        observer: Optional[ExperimentObserver] = None,
        generation_callback: Optional[Callable[[GPTModel, int], None]] = None,
    ) -> Dict:
        """
        Executes training bounded by either step count or wall-clock minutes.
        Saves periodic snapshots and tracks best model.
        """
        self.model.train()
        if observer:
            observer.start_run(self.device)

        start_time = time.time()
        time_budget_sec = (time_budget_minutes * 60.0) if time_budget_minutes else None
        target_total_steps = (self.current_step + max_steps) if max_steps else 1_000_000
        lr_decay_steps = target_total_steps
        warmup_iters = max(20, int(target_total_steps * 0.05))

        target_str = f"{target_total_steps:,}" if max_steps else "Time-Bounded"
        time_str = f"{time_budget_minutes:.1f} minutes" if time_budget_minutes else "None"
        print("=" * 70)
        print(f"TRAINING EXECUTION: '{phase_tag}'")
        print(f"  - Starting Step:         {self.current_step:,}")
        print(f"  - Max Step Target:       {target_str}")
        print(f"  - Time Budget:           {time_str}")
        print(f"  - Checkpoint Interval:   Every {checkpoint_interval_steps} steps")
        print(f"  - Eval Interval:         Every {eval_interval_steps} steps")
        print("=" * 70)

        step = self.current_step
        last_eval_loss = None

        try:
            while True:
                # 1. Check stopping criteria
                elapsed_this_session = time.time() - start_time
                total_elapsed = self.total_elapsed_sec + elapsed_this_session

                if time_budget_sec and elapsed_this_session >= time_budget_sec:
                    print(f"\n[TIME REACHED] Reached allocated time budget of {time_budget_minutes} min. Stopping...")
                    break
                if max_steps and step >= target_total_steps:
                    print(f"\n[STEPS REACHED] Reached target step count of {target_total_steps}. Stopping...")
                    break

                # 2. Update learning rate with cosine decay
                lr = get_cosine_lr(
                    step,
                    warmup_iters=warmup_iters,
                    lr_decay_iters=lr_decay_steps,
                    max_lr=self.learning_rate,
                    min_lr=self.learning_rate * 0.1,
                )
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr

                # 3. Micro-batch gradient accumulation
                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0

                for _ in range(self.grad_accum_steps):
                    xb, yb = get_memmap_batch(
                        self.train_bin, self.config.block_size, batch_size, self.device
                    )
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        _, loss, _ = self.model(xb, yb)
                        loss = loss / self.grad_accum_steps

                    self.scaler.scale(loss).backward()
                    step_loss += loss.item()
                    tokens_in_batch = xb.numel()
                    self.tokens_processed += tokens_in_batch
                    if observer:
                        observer.step(tokens_in_batch)

                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                step += 1
                self.current_step = step

                # 4. Periodic progress logging
                if step % 50 == 0:
                    tokens_sec = (
                        self.tokens_processed / max(1e-5, total_elapsed)
                    )
                    vram_mb = (
                        torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                        if self.device.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"Step {step:6,d} | Loss: {step_loss:.4f} | LR: {lr:.2e} | "
                        f"Speed: {tokens_sec:,.0f} tok/s | VRAM: {vram_mb:.0f} MB | "
                        f"Elapsed: {total_elapsed / 60:.1f}m"
                    )

                # 5. Periodic Validation, Checkpointing & Best Model Update
                is_eval_time = (step % eval_interval_steps == 0)
                is_checkpoint_time = (step % checkpoint_interval_steps == 0)

                if is_eval_time or is_checkpoint_time:
                    val_loss = self.evaluate(batch_size=batch_size, num_batches=20)
                    last_eval_loss = val_loss
                    val_ppl = math.exp(min(20.0, val_loss))
                    print(f"--> [EVAL @ step {step:,}] Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

                    if checkpoint_manager:
                        res = checkpoint_manager.save(
                            phase_tag=phase_tag,
                            model=self.model,
                            optimizer=self.optimizer,
                            config=self.config,
                            step=step,
                            val_loss=val_loss,
                            tokens_processed=self.tokens_processed,
                            elapsed_sec=total_elapsed,
                            scaler=self.scaler,
                            only_save_best=True,
                        )
                        if res["is_best"]:
                            self.best_val_loss = val_loss
                            print(f"    ⭐ [NEW BEST MODEL] Beat previous record! Overwriting {res['best_checkpoint']} (loss: {val_loss:.4f})")
                        else:
                            print(f"    [Checkpoint skipped: val_loss {val_loss:.4f} >= best record {self.best_val_loss:.4f}; keeping best]")

                    if generation_callback:
                        generation_callback(self.model, step)

                    self.model.train()

        except KeyboardInterrupt:
            print("\n[INTERRUPTED] User interrupted training. Existing best checkpoint is preserved.")

        # Final evaluation
        final_val_loss = self.evaluate(batch_size=batch_size, num_batches=20)
        total_time = self.total_elapsed_sec + (time.time() - start_time)

        if checkpoint_manager and final_val_loss < self.best_val_loss:
            res = checkpoint_manager.save(
                phase_tag=phase_tag,
                model=self.model,
                optimizer=self.optimizer,
                config=self.config,
                step=self.current_step,
                val_loss=final_val_loss,
                tokens_processed=self.tokens_processed,
                elapsed_sec=total_time,
                scaler=self.scaler,
                only_save_best=True,
            )
            if res["is_best"]:
                self.best_val_loss = final_val_loss
                print(f"    ⭐ [NEW BEST MODEL AT FINISH] Saved best model (val_loss: {final_val_loss:.4f})")

        extra = {
            "Total Steps": self.current_step,
            "Tokens Processed": f"{self.tokens_processed:,}",
            "Elapsed Time": f"{total_time / 60:.1f} min",
        }
        if observer:
            return observer.finalize_run(self.model, final_val_loss, extra_metrics=extra)

        return {
            "final_step": self.current_step,
            "val_loss": final_val_loss,
            "val_ppl": math.exp(min(20.0, final_val_loss)),
            "tokens_processed": self.tokens_processed,
            "elapsed_seconds": total_time,
        }

    @torch.no_grad()
    def evaluate(self, batch_size: int = 16, num_batches: int = 3) -> float:
        self.model.eval()
        losses = []
        for _ in range(num_batches):
            vx, vy = get_memmap_batch(
                self.val_bin, self.config.block_size, batch_size, self.device
            )
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                _, val_loss, _ = self.model(vx, vy)
            losses.append(val_loss.item())
        self.model.train()
        return sum(losses) / len(losses)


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
    """Convenience experiment runner compatible with Colab runner notebooks."""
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

    trainer = Trainer(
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
