"""
Phase 7 Day 34 Trainer: Direct Preference Optimization (DPO) (src/training/trainer_phase7_day34.py)

Dedicated trainer for Phase 7 Day 34 DPO:
- Optimizes policy model relative to an immutable reference model using pairwise preference data
- Evaluates implicit reward margins: Delta r = r(x, y_w) - r(x, y_l)
- Tracks preference accuracy: (r_w > r_l).float().mean()
- Monitors base language retention perplexity to guard against alignment tax and degradation
- Audits Sparse DeepSeekMoE routing entropy to prevent router collapse during preference tuning
- Checkpoint persistence adheres strictly to project single-best schema
"""

import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs.base import ModelConfig
from configs.phase7_day34_dpo import Phase7DPOConfig
from src.alignment.dpo import compute_completion_logps, dpo_loss
from src.alignment.trainer import audit_moe_routing
from src.data.phase7_day34_dpo_data import DPODataset, collate_dpo_batch
from src.model.phase7_day34_model import Phase7DPOModel
from src.training.checkpoint import CheckpointManager


class DPOTrainer:
    """
    Direct Preference Optimization (DPO) Trainer for Phase 7 Day 34.
    """

    def __init__(
        self,
        model: Phase7DPOModel,
        config: Phase7DPOConfig,
        train_dataset: Optional[DPODataset] = None,
        val_dataset: Optional[DPODataset] = None,
        base_val_loader: Optional[DataLoader] = None,
        tokenizer: Optional[Any] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        model_config: Optional[ModelConfig] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.base_val_loader = base_val_loader
        self.tokenizer = tokenizer
        self.checkpoint_manager = checkpoint_manager
        self.model_config = model_config

        # Device determination
        config_device = getattr(self.config, "device", None)
        if config_device is not None:
            self.device = torch.device(config_device)
        else:
            self.device = next(self.model.policy_model.parameters()).device

        self.model.to(self.device)

        # Mixed precision setup
        self.use_amp = getattr(self.config, "use_amp", True) and (self.device.type == "cuda")
        if self.use_amp:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))
            except Exception:
                self.scaler = torch.cuda.amp.GradScaler(enabled=(self.amp_dtype == torch.float16))
        else:
            self.amp_dtype = torch.float32
            self.scaler = None

        # Build optimizer strictly for trainable policy parameters with disjoint decay partitioning
        from src.training.optimizer_base import build_adamw_optimizer
        self.optimizer, self.optim_metadata = build_adamw_optimizer(
            model=self.model.policy_model,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            device_type=self.device.type,
        )
        if self.optim_metadata["total_params"] == 0:
            raise ValueError("No trainable parameters found in policy model!")

        # Dataloaders
        if self.train_dataset is not None:
            drop_last = len(self.train_dataset) >= self.config.micro_batch_size
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=True,
                collate_fn=lambda b: collate_dpo_batch(b, pad_token_id=self.config.pad_token_id),
                drop_last=drop_last,
            )
        else:
            self.train_loader = None

        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=False,
                collate_fn=lambda b: collate_dpo_batch(b, pad_token_id=self.config.pad_token_id),
                drop_last=False,
            )
        else:
            self.val_loader = None

        self.best_metric = -float("inf")  # Maximize preference accuracy or minimize loss
        self.best_loss = float("inf")
        self.step = 0

    def get_lr(self, step: int) -> float:
        """Linear warmup followed by cosine annealing schedule."""
        warmup_steps = max(5, int(self.config.max_steps * 0.1))
        if step < warmup_steps:
            return self.config.learning_rate * (step + 1) / warmup_steps
        if step > self.config.max_steps:
            return self.config.min_lr
        decay_ratio = (step - warmup_steps) / max(1, (self.config.max_steps - warmup_steps))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.config.min_lr + coeff * (self.config.learning_rate - self.config.min_lr)

    def evaluate_dpo(self, max_batches: Optional[int] = None) -> Dict[str, float]:
        """Evaluates DPO loss, preference accuracy, reward margins, and token lengths on validation data."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        batches = max_batches or self.config.eval_batches
        total_loss = 0.0
        total_accuracy = 0.0
        total_margin = 0.0
        total_chosen_reward = 0.0
        total_rejected_reward = 0.0
        total_chosen_tokens = 0.0
        total_rejected_tokens = 0.0
        total_correct = 0.0
        total_pairs = 0
        count = 0

        with torch.no_grad():
            for i, batch in enumerate(self.val_loader):
                if i >= batches:
                    break
                chosen_ids = batch["chosen_input_ids"].to(self.device)
                chosen_labels = batch["chosen_labels"].to(self.device)
                rejected_ids = batch["rejected_input_ids"].to(self.device)
                rejected_labels = batch["rejected_labels"].to(self.device)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    metrics = self.model.forward_dpo(
                        chosen_input_ids=chosen_ids,
                        chosen_labels=chosen_labels,
                        rejected_input_ids=rejected_ids,
                        rejected_labels=rejected_labels,
                        beta=self.config.beta,
                        label_smoothing=self.config.label_smoothing,
                        reference_free=self.config.reference_free,
                    )

                total_loss += metrics["loss"].item()
                total_accuracy += metrics["accuracy"].item()
                total_margin += metrics["reward_margins"].mean().item()
                total_chosen_reward += metrics["chosen_rewards"].mean().item()
                total_rejected_reward += metrics["rejected_rewards"].mean().item()
                total_correct += (metrics["reward_margins"] > 0).float().sum().item()
                total_pairs += metrics["reward_margins"].numel()
                if "chosen_token_count" in metrics and "rejected_token_count" in metrics:
                    total_chosen_tokens += metrics["chosen_token_count"].float().mean().item()
                    total_rejected_tokens += metrics["rejected_token_count"].float().mean().item()
                count += 1

        if count == 0:
            return {}

        val_acc = (total_correct / max(1, total_pairs)) if total_pairs > 0 else (total_accuracy / count)

        return {
            "val_dpo_loss": total_loss / count,
            "val_preference_accuracy": val_acc,
            "val_reward_margin": total_margin / count,
            "val_chosen_reward": total_chosen_reward / count,
            "val_rejected_reward": total_rejected_reward / count,
            "val_chosen_token_count": total_chosen_tokens / count,
            "val_rejected_token_count": total_rejected_tokens / count,
        }

    def evaluate_base_retention(self, max_batches: int = 10) -> Dict[str, float]:
        """Evaluates standard language modeling perplexity on pre-training validation data."""
        if self.base_val_loader is None:
            return {}

        self.model.policy_model.eval()
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for i, batch in enumerate(self.base_val_loader):
                if i >= max_batches:
                    break
                if isinstance(batch, (tuple, list)):
                    x, y = batch[0].to(self.device), batch[1].to(self.device)
                elif isinstance(batch, dict):
                    x_t = batch.get("input_ids", batch.get("x", None))
                    y_t = batch.get("labels", batch.get("targets", batch.get("y", None)))
                    if x_t is None or y_t is None:
                        continue
                    x, y = x_t.to(self.device), y_t.to(self.device)
                else:
                    continue

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    out = self.model.policy_model(x, targets=y)
                    if isinstance(out, tuple):
                        loss = out[1] if len(out) > 1 else None
                    elif hasattr(out, "loss"):
                        loss = out.loss
                    else:
                        loss = None

                if loss is not None and torch.isfinite(loss):
                    total_loss += loss.item()
                    count += 1

        if count == 0:
            return {}

        mean_loss = total_loss / count
        return {
            "base_val_loss": mean_loss,
            "base_val_ppl": math.exp(min(20.0, mean_loss)),
        }

    def train(
        self,
        log_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Executes full DPO training loop with gradient accumulation and telemetry."""
        if self.train_loader is None:
            raise ValueError("No train_dataset provided for training.")

        print("=" * 80)
        print(f"Starting Phase 7 Day 34 Direct Preference Optimization ({self.config.phase_tag})")
        print(f"Beta: {self.config.beta} | Micro-Batch: {self.config.micro_batch_size} | Accum: {self.config.grad_accum_steps}")
        print(f"Max Steps: {self.config.max_steps} | LR: {self.config.learning_rate:.2e} -> {self.config.min_lr:.2e}")
        print(f"Compute Device: {self.device}")
        print("=" * 80)

        train_iter = iter(self.train_loader)
        accum_steps = self.config.grad_accum_steps
        t0 = time.time()

        for step in range(self.config.max_steps):
            self.step = step
            self.model.policy_model.train()
            self.model.reference_model.eval()

            lr = self.get_lr(step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)

            step_loss = 0.0
            step_accuracy = 0.0
            step_margin = 0.0
            step_c_tokens = 0.0
            step_r_tokens = 0.0

            for micro_step in range(accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    batch = next(train_iter)

                chosen_ids = batch["chosen_input_ids"].to(self.device)
                chosen_labels = batch["chosen_labels"].to(self.device)
                rejected_ids = batch["rejected_input_ids"].to(self.device)
                rejected_labels = batch["rejected_labels"].to(self.device)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    metrics = self.model.forward_dpo(
                        chosen_input_ids=chosen_ids,
                        chosen_labels=chosen_labels,
                        rejected_input_ids=rejected_ids,
                        rejected_labels=rejected_labels,
                        beta=self.config.beta,
                        label_smoothing=self.config.label_smoothing,
                        reference_free=self.config.reference_free,
                    )
                    loss = metrics["loss"] / accum_steps

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_loss += metrics["loss"].item() / accum_steps
                step_accuracy += metrics["accuracy"].item() / accum_steps
                step_margin += metrics["reward_margins"].mean().item() / accum_steps
                if "chosen_token_count" in metrics and "rejected_token_count" in metrics:
                    step_c_tokens += metrics["chosen_token_count"].float().mean().item() / accum_steps
                    step_r_tokens += metrics["rejected_token_count"].float().mean().item() / accum_steps

            # Gradient clipping and optimizer stepping with optional AMP scaling
            trainable_params = [p for p in self.model.policy_model.parameters() if p.requires_grad]
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                self.optimizer.step()

            # Logging & telemetry
            log_interval = getattr(self.config, "log_interval_steps", 5)
            if (step + 1) % log_interval == 0 or step == 0:
                elapsed = time.time() - t0
                pairs_per_sec = ((step + 1) * self.config.micro_batch_size * accum_steps) / max(0.1, elapsed)
                vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

                print(
                    f"Step {step+1:4d}/{self.config.max_steps} | "
                    f"DPO Loss: {step_loss:6.4f} | "
                    f"Pref Acc: {step_accuracy*100:5.1f}% | "
                    f"Margin: {step_margin:+6.3f} | "
                    f"LR: {lr:.2e} | "
                    f"Grad: {grad_norm:5.2f} | "
                    f"{pairs_per_sec:4.1f} pairs/s"
                )

                if log_callback:
                    log_callback({
                        "step": step + 1,
                        "dpo_loss": step_loss,
                        "preference_accuracy": step_accuracy,
                        "reward_margin": step_margin,
                        "mean_chosen_tokens": step_c_tokens,
                        "mean_rejected_tokens": step_r_tokens,
                        "lr": lr,
                        "grad_norm": float(grad_norm),
                        "pairs_per_sec": pairs_per_sec,
                        "vram_mb": vram_mb,
                    })

            # Validation evaluation
            if (step + 1) % self.config.eval_interval_steps == 0 or (step + 1) == self.config.max_steps:
                val_metrics = self.evaluate_dpo()
                base_metrics = self.evaluate_base_retention()

                print("-" * 80)
                print(
                    f"[VAL EVAL Step {step+1}] DPO Loss: {val_metrics.get('val_dpo_loss', 0.0):.4f} | "
                    f"Pref Acc: {val_metrics.get('val_preference_accuracy', 0.0)*100:.1f}% | "
                    f"Margin: {val_metrics.get('val_reward_margin', 0.0):+.3f}"
                )
                if base_metrics:
                    print(
                        f"                Base LM NLL: {base_metrics.get('base_val_loss', 0.0):.4f} | "
                        f"Base PPL: {base_metrics.get('base_val_ppl', 0.0):.2f}"
                    )
                print("-" * 80)

                # Save single-best checkpoint with accuracy and loss tie-breaker
                acc = val_metrics.get("val_preference_accuracy", 0.0)
                loss_val = val_metrics.get("val_dpo_loss", float("inf"))
                is_better = (acc > self.best_metric) or (
                    math.isclose(acc, self.best_metric, abs_tol=1e-5) and loss_val < self.best_loss
                )
                if is_better:
                    self.best_metric = acc
                    self.best_loss = loss_val
                    meta = {
                        "step": step + 1,
                        "phase": self.config.phase_tag,
                        "preference_accuracy": acc,
                        "val_dpo_loss": loss_val,
                        "val_reward_margin": val_metrics.get("val_reward_margin", 0.0),
                        "val_chosen_token_count": val_metrics.get("val_chosen_token_count", 0.0),
                        "val_rejected_token_count": val_metrics.get("val_rejected_token_count", 0.0),
                        "base_val_ppl": base_metrics.get("base_val_ppl", None),
                        "beta": self.config.beta,
                    }
                    self.save_checkpoint(
                        val_loss=loss_val,
                        is_best=True,
                        metrics=meta,
                    )

        return {
            "best_preference_accuracy": self.best_metric,
            "final_step": self.step + 1,
        }

    def save_checkpoint(
        self,
        val_loss: float,
        is_best: bool = False,
        metrics: Optional[Dict[str, Any]] = None,
    ):
        """
        Saves checkpoints adhering to project schema:
        1. Full checkpoint via CheckpointManager (if configured).
        2. Lightweight LoRA adapter checkpoint (< 300 KB) if policy utilizes LoRA.
        """
        meta = {
            "step": self.step + 1,
            "phase": self.config.phase_tag,
            "val_dpo_loss": val_loss,
            **(metrics or {}),
        }

        if self.checkpoint_manager is not None:
            if hasattr(self.checkpoint_manager, "save_best") and is_best:
                self.checkpoint_manager.save_best(
                    model=self.model.policy_model,
                    optimizer=self.optimizer,
                    step=self.step + 1,
                    val_loss=val_loss,
                    phase_tag=self.config.phase_tag,
                    config=self.model_config,
                    scaler=self.scaler,
                    metadata=meta,
                )
            elif hasattr(self.checkpoint_manager, "save"):
                try:
                    self.checkpoint_manager.save(
                        phase_tag=self.config.phase_tag,
                        model=self.model.policy_model,
                        optimizer=self.optimizer,
                        config=self.model_config,
                        step=self.step + 1,
                        val_loss=val_loss,
                        tokens_processed=0,
                        elapsed_sec=0.0,
                        scaler=self.scaler,
                        metadata=meta,
                    )
                except TypeError:
                    self.checkpoint_manager.save(
                        model=self.model.policy_model,
                        optimizer=self.optimizer,
                        step=self.step + 1,
                        val_loss=val_loss,
                        metadata=meta,
                    )

        # Check if LoRA is active in policy model
        from src.alignment.lora import LoRALinear, save_lora_adapter
        has_lora = self.config.use_lora or any(isinstance(m, LoRALinear) for m in self.model.policy_model.modules())
        if has_lora and is_best:
            from configs.phase7_day33_lora import Phase7LoRAConfig
            lora_cfg = Phase7LoRAConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=self.config.lora_target_modules,
            )
            save_dir = Path("checkpoints") / self.config.phase_tag / "best"
            best_adapter_path = save_dir / "lora_adapter.pt"
            save_lora_adapter(
                model=self.model.policy_model,
                save_path=best_adapter_path,
                config=lora_cfg,
                metadata={
                    "step": self.step + 1,
                    "val_loss": val_loss,
                    "is_best": True,
                    **(metrics or {}),
                },
            )

    def audit_routing(self, max_sequences: int = 50) -> List[Dict[str, Any]]:
        """Audits sparse DeepSeekMoE routing entropy across validation sequences."""
        loader = self.val_loader or self.train_loader or self.base_val_loader
        if loader is None:
            return []
        return audit_moe_routing(
            model=self.model.policy_model,
            data_loader=loader,
            max_sequences=max_sequences,
            device=self.device,
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> str:
        """Generates completion for a prompt using the policy model."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer required for text generation.")

        from src.alignment.dataset import PromptTemplate
        template = PromptTemplate()
        formatted_prompt = template.format(prompt)

        if hasattr(self.tokenizer, "encode_ordinary"):
            tokens = self.tokenizer.encode_ordinary(formatted_prompt)
        else:
            tokens = self.tokenizer.encode(formatted_prompt)

        # Truncate prompt to fit within block_size budget allowing max_new_tokens
        max_prompt_tokens = max(1, self.config.block_size - max_new_tokens)
        if len(tokens) > max_prompt_tokens:
            tokens = tokens[-max_prompt_tokens:]

        x_in = torch.tensor([tokens], dtype=torch.long, device=self.device)
        self.model.policy_model.eval()

        with torch.no_grad():
            gen_tokens = self.model.policy_model.generate(
                x_in,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.config.eos_token_id,
            )

        gen_list = gen_tokens[0].tolist()
        prompt_len = len(tokens)
        new_tokens = gen_list[prompt_len:]
        if self.config.eos_token_id in new_tokens:
            eos_idx = new_tokens.index(self.config.eos_token_id)
            new_tokens = new_tokens[:eos_idx]
            gen_list = gen_list[:prompt_len] + new_tokens

        if hasattr(self.tokenizer, "decode"):
            return self.tokenizer.decode(gen_list)
        return str(gen_list)

    def overfit_tiny_batch(
        self,
        batch: Dict[str, torch.Tensor],
        target_accuracy: float = 1.0,
        max_steps: int = 150,
        lr: float = 0.01,
    ) -> Dict[str, Any]:
        """
        Overfits policy model on a tiny preference batch to verify gradient flow
        and preference optimization dynamics.
        """
        self.model.policy_model.train()
        self.model.reference_model.eval()

        chosen_ids = batch["chosen_input_ids"].to(self.device)
        chosen_labels = batch["chosen_labels"].to(self.device)
        rejected_ids = batch["rejected_input_ids"].to(self.device)
        rejected_labels = batch["rejected_labels"].to(self.device)

        trainable_params = [p for p in self.model.policy_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

        initial_loss = None
        final_accuracy = 0.0
        margin = 0.0
        final_loss = 0.0

        for s in range(max_steps):
            opt.zero_grad()
            metrics = self.model.forward_dpo(
                chosen_input_ids=chosen_ids,
                chosen_labels=chosen_labels,
                rejected_input_ids=rejected_ids,
                rejected_labels=rejected_labels,
                beta=self.config.beta,
            )
            loss = metrics["loss"]
            if initial_loss is None:
                initial_loss = loss.item()

            loss.backward()
            opt.step()

            final_loss = loss.item()
            final_accuracy = metrics["accuracy"].item()
            margin = metrics["reward_margins"].mean().item()
            if final_accuracy >= target_accuracy and margin > 0.1:
                return {
                    "converged": True,
                    "steps": s + 1,
                    "initial_loss": initial_loss,
                    "final_loss": final_loss,
                    "final_accuracy": final_accuracy,
                    "reward_margin": margin,
                }

        return {
            "converged": final_accuracy >= target_accuracy,
            "steps": max_steps,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "final_accuracy": final_accuracy,
            "reward_margin": margin,
        }


# Aliases for unified naming
TrainerPhase7Day34 = DPOTrainer
Phase7DPOTrainingConfig = Phase7DPOConfig
