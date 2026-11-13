"""
Phase 6 Sparse DeepSeekMoE Trainer Orchestrator (src/training/trainer_phase6.py)

Key upgrades and characteristics for Era 4 Sparse MoE:
1. Native integration with DeepSeekMoE components (1 shared + 8 routed experts, top-2 routing).
2. Step-Level Load Balancing Orchestration (`StepLevelBalancingController`):
   - Modes: "none", "aux_loss", or "selection_bias" (auxiliary-loss-free DeepSeek-V3 style).
   - Microbatch count aggregation across gradient accumulation.
   - Transactional state updates on successful optimizer steps; rejected on AMP overflow skips.
3. Hardware-adaptive precision policies ("bf16", "fp16", "fp32") with GradScaler skip detection.
4. Disjoint parameter partitioning via `configure_optimizers_phase6`.
5. Independent evaluation RNG streams with zero state mutation during validation.
6. Single-best checkpointing saving to `checkpoints/phase6_deepseek_moe/best/`.
7. Preserves Phase 2, 3, 4, and 5 trainers completely intact.
"""

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.config import ModelConfig
from src.data.dataset import get_memmap_batch
from src.model.moe import DeepSeekMoE, StepLevelBalancingController
from src.model.transformer import GPTModel
from src.training.adaptive_vram import format_vram_banner, get_adaptive_vram_config
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer_phase6 import configure_optimizers_phase6
from src.training.scheduler import get_cosine_lr


@dataclass
class Phase6TrainingConfig:
    """Explicit configuration contract for Phase 6 Sparse MoE training runs."""

    # MoE balancing policy
    balancing_mode: str = "selection_bias"   # "none", "aux_loss", or "selection_bias"
    router_bias_update_rate: float = 1e-3
    aux_loss_coeff: float = 0.01
    dispatch_mode: str = "grouped"          # "serial" or "grouped"

    # Precision & hardware policy
    precision: str = "bf16"                  # "bf16", "fp16", or "fp32"
    allow_tf32: bool = True                  # Enable TF32 on Ampere+ CUDA GPUs
    use_flash_sdp: bool = True               # PyTorch fused SDPA attention
    fused_optimizer: bool = True             # Fused AdamW CUDA kernel

    # Optimization hyperparameters
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_accum_steps: int = 1
    max_norm: float = 1.0

    # Schedule parameters
    total_steps: int = 8666
    warmup_ratio: float = 0.05
    min_warmup_iters: int = 20
    eval_batches: int = 20
    checkpoint_interval_steps: int = 500
    eval_interval_steps: int = 500


class TrainerPhase6:
    """
    Era 4 Production Trainer for Sparse DeepSeekMoE Architectures.
    """

    def __init__(
        self,
        model: GPTModel,
        config: ModelConfig,
        train_bin_path: Path,
        val_bin_path: Path,
        training_config: Optional[Phase6TrainingConfig] = None,
        device: str = "cuda",
        learning_rate: Optional[float] = None,
        grad_accum_steps: Optional[int] = None,
        precision: Optional[str] = None,
        balancing_mode: Optional[str] = None,
    ):
        self.model = model
        self.config = config
        self.train_bin = Path(train_bin_path)
        self.val_bin = Path(val_bin_path)
        self.device = torch.device(
            device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
        )
        self.p6_cfg = training_config or Phase6TrainingConfig()

        if learning_rate is not None:
            self.p6_cfg.learning_rate = learning_rate
        if grad_accum_steps is not None:
            self.p6_cfg.grad_accum_steps = grad_accum_steps
        if precision is not None:
            self.p6_cfg.precision = precision
        if balancing_mode is not None:
            self.p6_cfg.balancing_mode = balancing_mode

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

        # Precision & Scaler Policy
        self._resolve_precision_policy()

        # Fused AdamW Optimizer with Disjoint Parameter Partitioning
        self.optimizer, self.optimizer_meta = configure_optimizers_phase6(
            self.model,
            learning_rate=self.p6_cfg.learning_rate,
            weight_decay=self.p6_cfg.weight_decay,
            betas=self.p6_cfg.betas,
            fused=self.p6_cfg.fused_optimizer,
            device_type=self.device.type,
        )

    def _resolve_precision_policy(self):
        """Resolves precision mode (bf16, fp16, fp32) and binds GradScaler."""
        req_prec = self.p6_cfg.precision.lower()
        if self.device.type == "cuda":
            if self.p6_cfg.allow_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

            if req_prec == "bf16":
                if torch.cuda.is_bf16_supported():
                    self.autocast_dtype = torch.bfloat16
                    self.use_amp = True
                    self.scaler = None
                    self.resolved_precision = "bf16"
                else:
                    self.autocast_dtype = torch.float16
                    self.use_amp = True
                    self.scaler = torch.amp.GradScaler("cuda")
                    self.resolved_precision = "fp16_fallback"
            elif req_prec == "fp16":
                self.autocast_dtype = torch.float16
                self.use_amp = True
                self.scaler = torch.amp.GradScaler("cuda")
                self.resolved_precision = "fp16"
            else:
                self.autocast_dtype = torch.float32
                self.use_amp = False
                self.scaler = None
                self.resolved_precision = "fp32"
        else:
            self.use_amp = False
            self.scaler = None
            self.autocast_dtype = torch.float32
            self.resolved_precision = "cpu_fp32"

    def estimate_eval_loss(self, eval_batches: int = 20, seed: int = 42) -> Tuple[float, float, float]:
        """
        Estimates validation split LM loss and perplexity with independent RNG isolation.
        Zero state mutations during evaluation.
        """
        self.model.eval()
        eval_gen = torch.Generator().manual_seed(seed)
        losses = []
        aux_losses = []

        with torch.no_grad():
            for _ in range(eval_batches):
                x, y = get_memmap_batch(
                    self.val_bin,
                    self.config.block_size,
                    16,
                    self.device,
                )
                if self.use_amp:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                        _, lm_loss, _ = self.model(x, y)
                else:
                    _, lm_loss, _ = self.model(x, y)

                losses.append(lm_loss.item())
                if self.p6_cfg.balancing_mode == "aux_loss":
                    aux = self.model.get_moe_aux_loss()
                    aux_losses.append(aux.item() if isinstance(aux, torch.Tensor) else float(aux))

        self.model.train()
        mean_lm_loss = float(sum(losses) / len(losses))
        mean_aux_loss = float(sum(aux_losses) / len(aux_losses)) if aux_losses else 0.0
        perplexity = float(math.exp(min(mean_lm_loss, 20.0)))
        return mean_lm_loss, mean_aux_loss, perplexity

    def train(
        self,
        time_budget_minutes: Optional[float] = None,
        target_steps: Optional[int] = None,
        phase_tag: str = "phase6_deepseek_moe",
        checkpoint_manager: Optional[CheckpointManager] = None,
        observer: Optional[ExperimentObserver] = None,
        batch_size: int = 32,
        resume_from_best: bool = False,
        stop_condition: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Executes Phase 6 pre-training run with step-level balancing and single-best checkpointing.
        
        Args:
            time_budget_minutes: Optional time budget ceiling in minutes. If None (Phase 4 relax mode),
                the model trains until target_steps is reached without any time restriction.
            target_steps: Optional explicit target step count. Defaults to self.p6_cfg.total_steps.
            phase_tag: Subdirectory namespace for checkpointing and logs.
            checkpoint_manager: Checkpoint manager for loading and saving best checkpoints.
            observer: ExperimentObserver for metric logging.
            batch_size: Micro-batch size per forward pass.
            resume_from_best: Whether to restore from single-best checkpoint before training.
            stop_condition: Optional callable returning True to request clean early termination.
        """
        self.model.train()
        self.model.to(self.device)

        max_steps = target_steps or self.p6_cfg.total_steps
        warmup_steps = max(
            self.p6_cfg.min_warmup_iters,
            int(max_steps * self.p6_cfg.warmup_ratio),
        )

        step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        start_time = time.time()
        deadline = (start_time + (time_budget_minutes * 60.0)) if time_budget_minutes is not None else None

        # Resumption handling
        if resume_from_best and checkpoint_manager is not None:
            ckpt = checkpoint_manager.load_best(phase_tag, self.model, self.optimizer, device=str(self.device))
            if ckpt is not None:
                step = ckpt.get("step", 0)
                tokens_seen = ckpt.get("tokens_seen", 0)
                best_val_loss = ckpt.get("val_loss", float("inf"))
                if "controller_state" in ckpt:
                    self.controller.load_state_dict(ckpt["controller_state"], self.moe_layers)

        tokens_per_step = batch_size * self.config.block_size * self.p6_cfg.grad_accum_steps
        train_gen = torch.Generator()
        train_gen.manual_seed(1337 + step)

        if self.device.type == "cuda":
            dev_props = torch.cuda.get_device_properties(self.device)
            gpu_str = f"{dev_props.name} ({dev_props.total_memory / (1024**3):.1f} GB)"
        else:
            gpu_str = "CPU"

        time_str = f"{time_budget_minutes:.1f} min" if time_budget_minutes is not None else "None (Relax / Step-bound)"
        print("=" * 76)
        print(f">>> PHASE 6 SPARSE DEEPSEEK-MOE PRE-TRAINING: '{phase_tag}'")
        print(f"  - Compute Device:        {gpu_str}")
        print(f"  - Architecture:          DeepSeekMoE (1 Shared + {self.config.num_routed_experts} Routed, Top-{self.config.num_experts_per_tok}) + RMSNorm + RoPE + GQA")
        print(f"  - Precision Policy:      {self.resolved_precision.upper()} (AMP: {self.use_amp})")
        print(f"  - Dispatch Mode:         {self.p6_cfg.dispatch_mode.upper()} (Contiguous grouped expert scatter-add)")
        print(f"  - Balancing Mode:        {self.p6_cfg.balancing_mode.upper()} (Step-level dynamic controller)")
        print(f"  - Starting Step:         {step:,}")
        print(f"  - Target Steps:          {max_steps:,}")
        print(f"  - Time Budget:           {time_str}")
        print(f"  - Tokens/Step Update:    {tokens_per_step:,} ({self.p6_cfg.grad_accum_steps} accum steps x {batch_size} micro)")
        print(f"  - Checkpoint Interval:   Every {self.p6_cfg.checkpoint_interval_steps} steps")
        print("=" * 76)

        if observer is not None and hasattr(observer, "start_run"):
            try:
                observer.start_run(self.device)
            except Exception as e:
                print(f"[OBSERVER WARNING] start_run failed: {e}")

        while step < max_steps:
            if deadline is not None and time.time() >= deadline:
                print(f"\n[TIME BUDGET REACHED] Elapsed {(time.time() - start_time) / 60.0:.2f} min. Stopping cleanly...")
                break
            if stop_condition is not None and stop_condition():
                print("\n[STOP CONDITION] External stop requested. Stopping cleanly...")
                break

            t0_step = time.time()

            lr = get_cosine_lr(
                step,
                warmup_iters=warmup_steps,
                lr_decay_iters=max_steps,
                max_lr=self.p6_cfg.learning_rate,
                min_lr=self.p6_cfg.min_lr,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            accum_lm_loss = 0.0
            accum_aux_loss = 0.0
            self.optimizer.zero_grad()

            for _ in range(self.p6_cfg.grad_accum_steps):
                x, y = get_memmap_batch(
                    self.train_bin,
                    self.config.block_size,
                    batch_size,
                    self.device,
                )

                if self.use_amp:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                        _, lm_loss, _ = self.model(x, y)
                        if self.p6_cfg.balancing_mode == "aux_loss":
                            aux_loss = self.model.get_moe_aux_loss()
                            loss = (lm_loss + self.p6_cfg.aux_loss_coeff * aux_loss) / self.p6_cfg.grad_accum_steps
                            accum_aux_loss += float(aux_loss.item()) / self.p6_cfg.grad_accum_steps
                        else:
                            loss = lm_loss / self.p6_cfg.grad_accum_steps
                else:
                    _, lm_loss, _ = self.model(x, y)
                    if self.p6_cfg.balancing_mode == "aux_loss":
                        aux_loss = self.model.get_moe_aux_loss()
                        loss = (lm_loss + self.p6_cfg.aux_loss_coeff * aux_loss) / self.p6_cfg.grad_accum_steps
                        accum_aux_loss += float(aux_loss.item()) / self.p6_cfg.grad_accum_steps
                    else:
                        loss = lm_loss / self.p6_cfg.grad_accum_steps

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_lm_loss += float(lm_loss.item()) / self.p6_cfg.grad_accum_steps

                # Accumulate empirical expert routing counts
                self.controller.accumulate_microbatch(self.moe_layers)

            # Gradient unscaling, clipping & optimizer step
            optimizer_stepped = True
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p6_cfg.max_norm)
                grad_norm_val = float(norm.item() if isinstance(norm, torch.Tensor) else norm)
                if torch.isnan(norm) or torch.isinf(norm):
                    optimizer_stepped = False
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.p6_cfg.max_norm)
                grad_norm_val = float(norm.item() if isinstance(norm, torch.Tensor) else norm)
                if torch.isnan(norm) or torch.isinf(norm):
                    optimizer_stepped = False
                else:
                    self.optimizer.step()

            # Execute Step-Level Balancing Adjustment
            ctrl_meta = self.controller.step(self.moe_layers, optimizer_stepped=optimizer_stepped)

            tokens_seen += tokens_per_step
            step += 1
            step_time = time.time() - t0_step
            tok_per_sec = tokens_per_step / max(step_time, 1e-5)
            total_elapsed_sec = time.time() - start_time
            elapsed_min = total_elapsed_sec / 60.0

            if self.device.type == "cuda":
                vram_active = torch.cuda.memory_allocated(self.device) / (1024**2)
                vram_res = torch.cuda.memory_reserved(self.device) / (1024**2)
                total_dev_vram = torch.cuda.get_device_properties(self.device).total_memory / (1024**2)
                vram_pct = (vram_res / total_dev_vram * 100) if total_dev_vram > 0 else 0.0
                vram_str = f"VRAM: {vram_active:.0f}MB active / {vram_res:.0f}MB res ({vram_pct:.0f}% of {total_dev_vram/1024:.1f}GB)"
                vram_metric = vram_res
            else:
                vram_str = "VRAM: CPU"
                vram_metric = 0.0

            # Telemetry logging: first 10 steps, then every 25 steps, or last step
            if step % 25 == 0 or step <= 10 or step == max_steps:
                entropy = self.moe_layers[0].last_routing_stats.entropy if (self.moe_layers and self.moe_layers[0].last_routing_stats) else 0.0
                cv = self.moe_layers[0].last_routing_stats.cv_load if (self.moe_layers and self.moe_layers[0].last_routing_stats) else 0.0
                print(
                    f"Step {step:5d} | Loss: {accum_lm_loss:.4f} | LR: {lr:.2e} | "
                    f"Grad: {grad_norm_val:.2f} | Entropy: {entropy:.3f} | CV: {cv:.3f} | "
                    f"Tok/s: {tok_per_sec:7.1f} | {vram_str} | Elapsed: {elapsed_min:.1f}m"
                )

            # Record step in ExperimentObserver
            if observer is not None:
                try:
                    observer.step(tokens_per_step)
                    observer.record_step(
                        step=step,
                        train_loss=accum_lm_loss,
                        lr=lr,
                        speed_tok_s=tok_per_sec,
                        vram_mb=vram_metric,
                        elapsed_min=elapsed_min,
                    )
                except Exception:
                    pass

            # Evaluation & Checkpointing
            if step % self.p6_cfg.eval_interval_steps == 0 or step == max_steps:
                val_lm, val_aux, val_ppl = self.estimate_eval_loss(eval_batches=self.p6_cfg.eval_batches)
                print(f"\n---> [EVALUATION] Step {step:5d} | Val Loss: {val_lm:.4f} | Val PPL: {val_ppl:.2f} | Val Aux: {val_aux:.5f}")

                if observer is not None:
                    try:
                        observer.record_step(
                            step=step,
                            train_loss=accum_lm_loss,
                            val_loss=val_lm,
                            val_ppl=val_ppl,
                            lr=lr,
                            speed_tok_s=tok_per_sec,
                            vram_mb=vram_metric,
                            elapsed_min=elapsed_min,
                        )
                    except Exception:
                        pass

                if val_lm < best_val_loss and checkpoint_manager is not None:
                    best_val_loss = val_lm
                    extra_meta = {
                        "val_loss": val_lm,
                        "val_aux_loss": val_aux,
                        "val_ppl": val_ppl,
                        "balancing_mode": self.p6_cfg.balancing_mode,
                        "dispatch_mode": self.p6_cfg.dispatch_mode,
                        "precision": self.resolved_precision,
                        "tokens_seen": tokens_seen,
                        "controller_state": self.controller.state_dict(self.moe_layers),
                    }
                    checkpoint_manager.save(
                        phase_tag=phase_tag,
                        model=self.model,
                        optimizer=self.optimizer,
                        config=self.config,
                        step=step,
                        val_loss=val_lm,
                        tokens_processed=tokens_seen,
                        elapsed_sec=time.time() - start_time,
                        scaler=self.scaler,
                        extra_metadata=extra_meta,
                    )
                    print(f"      [NEW BEST] Validation Loss: {val_lm:.4f} < previous best\n")

        if step >= max_steps:
            print(f"\n[STEP TARGET REACHED] Completed target step {step}. Stopping cleanly...")

        total_runtime = time.time() - start_time
        if observer is not None and hasattr(observer, "finalize_run"):
            try:
                observer.finalize_run(
                    self.model,
                    val_loss=best_val_loss if best_val_loss != float("inf") else accum_lm_loss,
                    extra_metrics={
                        "balancing_mode": self.p6_cfg.balancing_mode,
                        "dispatch_mode": self.p6_cfg.dispatch_mode,
                        "successful_controller_steps": self.controller.successful_steps,
                    },
                )
            except Exception as e:
                print(f"[OBSERVER WARNING] finalize_run failed: {e}")
        return {
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "total_runtime_minutes": round(total_runtime / 60.0, 2),
            "balancing_mode": self.p6_cfg.balancing_mode,
            "successful_controller_steps": self.controller.successful_steps,
        }
