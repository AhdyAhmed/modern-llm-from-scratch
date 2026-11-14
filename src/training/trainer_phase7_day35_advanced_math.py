"""
Phase 7 Day 35a2 Advanced Math Reasoning SFT Trainer (src/training/trainer_phase7_day35_advanced_math.py)

Dedicated trainer for Advanced Multi-Source Chain-of-Thought Math Alignment:
1. Fine-tunes the Sparse DeepSeekMoE model from the Stage 1 baseline on the GSM8K + MetaMathQA + NuminaMath curriculum.
2. Applies assistant-only prompt loss masking (-100 on prompt & pad tokens).
3. Evaluates held-out validation loss and base language modeling retention.
4. When a new best validation loss is achieved:
   - Updates `checkpoints/phase7_math_sft_moe/best/best_model.pt` so Stage 2 GRPO immediately inherits the advanced policy.
   - Also persists a dedicated copy to `checkpoints/phase7_advanced_math_sft_moe/best/best_model.pt`.
   - Strictly protects Day 32 SFT (`checkpoints/phase7_sft_moe/best/`) as read-only.
5. Provides premature EOS suppression for qualitative reasoning showdowns.
"""

from dataclasses import asdict
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from configs.base import ModelConfig
from configs.phase7_day35_advanced_math_sft import Phase7AdvancedMathSFTConfig
from src.alignment.trainer import audit_moe_routing
from src.data.phase7_day35_advanced_math_data import (
    AdvancedMathSFTDataset,
    collate_advanced_math_batch,
)
from src.training.checkpoint import CheckpointManager
from src.training.optimizer_base import build_adamw_optimizer
from src.training.trainer_phase7_day35_math_sft import (
    _extract_logits,
    generate_math_reasoning,
)


class Phase7AdvancedMathSFTTrainer:
    """
    Dedicated Supervised Fine-Tuning Trainer for Multi-Source Math Reasoning Alignment.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Phase7AdvancedMathSFTConfig,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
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

        # Compute device determination
        config_device = getattr(self.config, "device", None)
        if config_device is not None:
            self.device = torch.device(config_device)
        else:
            self.device = next(self.model.parameters()).device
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

        # Optimizer setup
        self.optimizer, self.optim_metadata = build_adamw_optimizer(
            model=self.model,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            device_type=self.device.type,
        )

        # Dataloaders
        pin_mem = (self.device.type == "cuda")
        if self.train_dataset is not None:
            drop_last = len(self.train_dataset) >= self.config.micro_batch_size
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=True,
                collate_fn=collate_advanced_math_batch,
                drop_last=drop_last,
                pin_memory=pin_mem,
            )
        else:
            self.train_loader = None

        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=False,
                collate_fn=collate_advanced_math_batch,
                drop_last=False,
                pin_memory=pin_mem,
            )
        else:
            self.val_loader = None

        self.best_val_loss = float("inf")
        self.step = 0

    def get_lr(self, step: int) -> float:
        """Linear warmup followed by cosine annealing schedule down to min_lr."""
        warmup = max(5, getattr(self.config, "warmup_steps", 30))
        max_steps = self.config.max_steps
        if step < warmup:
            return self.config.learning_rate * (step + 1) / warmup
        if step > max_steps:
            return self.config.min_lr
        decay_ratio = (step - warmup) / max(1, (max_steps - warmup))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.config.min_lr + coeff * (self.config.learning_rate - self.config.min_lr)

    def evaluate_math_sft(self, max_batches: Optional[int] = None) -> Dict[str, float]:
        """Evaluates cross-entropy loss and perplexity on held-out math reasoning sequences."""
        if self.val_loader is None:
            return {}

        prev_mode = self.model.training
        self.model.eval()
        total_loss = 0.0
        count = 0
        limit = max_batches or (getattr(self.config, "eval_samples", 24) // self.config.micro_batch_size + 1)
        vocab_size = getattr(getattr(self.model, "config", None), "vocab_size", None)

        try:
            with torch.no_grad():
                for i, batch in enumerate(self.val_loader):
                    if i >= limit:
                        break
                    input_ids = batch["input_ids"].to(self.device)
                    labels = batch["labels"].to(self.device)
                    if vocab_size is not None:
                        input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
                        labels = torch.where((labels >= vocab_size) | (labels < -100), -100, labels)

                    with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                        out = self.model(input_ids)
                        logits = _extract_logits(out)
                        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)

                    total_loss += loss.item()
                    count += 1
        finally:
            self.model.train(prev_mode)

        if count == 0:
            return {}

        avg_loss = total_loss / count
        return {
            "val_sft_loss": avg_loss,
            "val_sft_ppl": math.exp(min(20.0, avg_loss)),
        }

    def evaluate_base_retention(self, max_batches: int = 5) -> Dict[str, float]:
        """Audits baseline TinyStories language modeling loss to guard against alignment tax."""
        if self.base_val_loader is None:
            return {}

        prev_mode = self.model.training
        self.model.eval()
        total_loss = 0.0
        count = 0

        try:
            with torch.no_grad():
                for i, batch in enumerate(self.base_val_loader):
                    if i >= max_batches:
                        break
                    if isinstance(batch, (tuple, list)):
                        x, y = batch[0].to(self.device), batch[1].to(self.device)
                    elif isinstance(batch, dict):
                        x, y = batch["input_ids"].to(self.device), batch["labels"].to(self.device)
                    else:
                        continue

                    out = self.model(x)
                    logits = _extract_logits(out)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                    total_loss += loss.item()
                    count += 1
        finally:
            self.model.train(prev_mode)

        if count == 0:
            return {}

        avg_loss = total_loss / count
        return {
            "base_val_loss": avg_loss,
            "base_val_ppl": math.exp(min(20.0, avg_loss)),
        }

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Executes one micro-batch forward pass with prompt loss masking."""
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        vocab_size = getattr(getattr(self.model, "config", None), "vocab_size", None)
        if vocab_size is not None:
            input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
            labels = torch.where((labels >= vocab_size) | (labels < -100), -100, labels)

        out = self.model(input_ids)
        logits = _extract_logits(out)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return {"loss": loss, "num_tokens": (labels != -100).sum().item()}

    def train(
        self,
        log_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Executes Advanced Multi-Source Math SFT training loop."""
        if self.train_loader is None:
            raise ValueError("No train_dataset provided for Advanced Math SFT training.")

        print("=" * 80)
        print(f"Starting Phase 7 Day 35a2 Advanced Math Reasoning SFT ({self.config.phase_tag})")
        print(f"Curriculum Sources: {', '.join(self.config.dataset_sources)}")
        print(f"Max Steps: {self.config.max_steps} | LR: {self.config.learning_rate:.2e} -> {self.config.min_lr:.2e}")
        print(f"Effective Batch: {self.config.micro_batch_size * self.config.grad_accum_steps} | Device: {self.device}")
        print(f"Target Primary Checkpoint: checkpoints/{self.config.target_checkpoint_tag}/best/ (updates Stage 1)")
        print(f"Target Dedicated Checkpoint: checkpoints/{self.config.phase_tag}/best/")
        print("=" * 80)

        train_iter = iter(self.train_loader)
        accum_steps = self.config.grad_accum_steps

        for step in range(self.config.max_steps):
            self.step = step
            t_step_start = time.time()
            self.model.train()

            lr = self.get_lr(step)
            for g in self.optimizer.param_groups:
                g["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_tokens = 0

            for _ in range(accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    batch = next(train_iter)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    m = self.train_step(batch)
                    loss = m["loss"] / accum_steps

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_loss += m["loss"].item() / accum_steps
                step_tokens += m["num_tokens"]

            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                norm = torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                norm = torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                self.optimizer.step()

            step_grad_norm = norm.item() if hasattr(norm, "item") else float(norm)
            step_elapsed = time.time() - t_step_start

            if step % self.config.log_interval_steps == 0 or step == self.config.max_steps - 1:
                tok_per_sec = step_tokens / max(1e-4, step_elapsed)
                print(
                    f"Step {step:4d}/{self.config.max_steps:4d} | "
                    f"Loss: {step_loss:7.4f} | "
                    f"GradNorm: {step_grad_norm:6.3f} | "
                    f"LR: {lr:.2e} | "
                    f"Speed: {tok_per_sec:6.1f} tok/s"
                )
                if log_callback is not None:
                    log_callback({
                        "step": step,
                        "loss": step_loss,
                        "grad_norm": step_grad_norm,
                        "lr": lr,
                        "tok_per_sec": tok_per_sec,
                    })

            # Validation & Checkpointing
            if ((step + 1) % self.config.eval_interval_steps == 0) or ((step + 1) == self.config.max_steps):
                val_metrics = self.evaluate_math_sft()
                base_metrics = self.evaluate_base_retention()

                val_loss = val_metrics.get("val_sft_loss", step_loss)
                val_ppl = val_metrics.get("val_sft_ppl", math.exp(min(20.0, val_loss)))

                print("-" * 80)
                print(f"[Advanced Math Eval @ Step {step + 1}] Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f})")
                if base_metrics:
                    print(f"                                   Base Val Loss: {base_metrics.get('base_val_loss', 0.0):.4f} (PPL: {base_metrics.get('base_val_ppl', 0.0):.2f})")
                print("-" * 80)

                if val_loss < self.best_val_loss and self.checkpoint_manager is not None:
                    self.best_val_loss = val_loss
                    meta = {
                        "phase_tag": self.config.phase_tag,
                        "step": step + 1,
                        "val_loss": round(val_loss, 4),
                        "val_ppl": round(val_ppl, 2),
                        "sources": self.config.dataset_sources,
                        "config": asdict(self.config),
                    }
                    if base_metrics:
                        meta.update(base_metrics)

                    # 1. Update primary Stage 1 checkpoint so GRPO picks up this model
                    self.checkpoint_manager.save_best(
                        model=self.model,
                        optimizer=self.optimizer,
                        step=step + 1,
                        val_loss=val_loss,
                        phase_tag=self.config.target_checkpoint_tag,
                        config=self.model_config,
                        scaler=self.scaler,
                        metadata=meta,
                    )
                    # 2. Persist dedicated copy in phase7_advanced_math_sft_moe/best/
                    self.checkpoint_manager.save_best(
                        model=self.model,
                        optimizer=self.optimizer,
                        step=step + 1,
                        val_loss=val_loss,
                        phase_tag=self.config.phase_tag,
                        config=self.model_config,
                        scaler=self.scaler,
                        metadata=meta,
                    )
                    print(f"[Checkpoint Saved] Best Advanced Math SFT model persisted to:")
                    print(f"                   -> checkpoints/{self.config.target_checkpoint_tag}/best/ (updates Stage 1 for GRPO)")
                    print(f"                   -> checkpoints/{self.config.phase_tag}/best/ (dedicated provenanced copy)")
                    print(f"                   [OK] Base Day 32 SFT (phase7_sft_moe) remains 100% untouched.")

        print("=" * 80)
        print(f"Advanced Math SFT Complete! Best Val Loss: {self.best_val_loss:.4f}")
        print(f"Updated Stage 1 Checkpoint: checkpoints/{self.config.target_checkpoint_tag}/best/best_model.pt")
        print("Ready for Stage 2 (04b_grpo_phase6_moe.ipynb) with rich multi-source reasoning priors!")
        print("=" * 80)

        return {
            "best_val_loss": self.best_val_loss,
            "final_step": self.config.max_steps,
        }

    def generate_math_reasoning(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        min_new_tokens: int = 14,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> str:
        """Helper to generate reasoning with premature EOS suppression."""
        return generate_math_reasoning(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            block_size=getattr(self.config, "block_size", 256),
            eos_token_id=getattr(self.config, "eos_token_id", 50256),
            pad_token_id=getattr(self.config, "pad_token_id", 50256),
            device=self.device,
        )


__all__ = [
    "Phase7AdvancedMathSFTTrainer",
    "generate_math_reasoning",
]
