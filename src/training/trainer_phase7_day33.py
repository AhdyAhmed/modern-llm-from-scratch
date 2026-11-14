"""
Phase 7 Day 33 Trainer: LoRA Parameter-Efficient Fine-Tuning (src/training/trainer_phase7_day33.py)

Dedicated trainer for Phase 7 Day 33 LoRA comparison:
- Freezes base model parameters and optimizes strictly low-rank adapter parameters
- Memory-efficient optimizer states (orders of magnitude lower AdamW VRAM footprint)
- In-flight telemetry tracking adapter-only gradients and parameter efficiency
- Saves lightweight adapter checkpoints (< 2 MB) with base model provenance
- Seamless rank comparison across r in {4, 8, 16} under identical data & step budgets
"""

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs.base import ModelConfig
from configs.phase7_day33_lora import Phase7LoRAConfig
from src.alignment.dataset import SFTDataset, collate_sft_batch
from src.alignment.lora import (
    apply_lora_to_model,
    count_trainable_parameters,
    get_lora_state_dict,
    save_lora_adapter,
)
from src.alignment.trainer import SFTConfig, SFTTrainer, audit_moe_routing
from src.training.checkpoint import CheckpointManager


class LoRATrainer(SFTTrainer):
    """
    Specialized SFTTrainer for Phase 7 Day 33 Low-Rank Adaptation (LoRA).
    Ensures that only LoRA parameters are optimized and saved.
    """

    def __init__(
        self,
        model: nn.Module,
        lora_config: Phase7LoRAConfig,
        train_dataset: Optional[SFTDataset] = None,
        val_dataset: Optional[SFTDataset] = None,
        base_val_loader: Optional[DataLoader] = None,
        tokenizer: Optional[Any] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        model_config: Optional[ModelConfig] = None,
    ):
        self.lora_config = lora_config

        # Check if LoRA has already been applied, if not apply it
        from src.alignment.lora import LoRALinear
        has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
        if not has_lora:
            model, self.lora_stats = apply_lora_to_model(model, lora_config)
        else:
            self.lora_stats = count_trainable_parameters(model)

        # Map LoRAConfig to SFTConfig for base trainer initialization
        sft_equiv_config = SFTConfig(
            phase_tag=lora_config.phase_tag,
            base_phase_tag=lora_config.base_phase_tag,
            lr=lora_config.learning_rate,
            min_lr=lora_config.min_lr,
            weight_decay=lora_config.weight_decay,
            micro_batch_size=lora_config.micro_batch_size,
            grad_accum_steps=lora_config.grad_accum_steps,
            max_steps=lora_config.max_steps,
            eval_interval=lora_config.eval_interval_steps,
            eval_batches=lora_config.eval_batches,
            max_grad_norm=lora_config.max_grad_norm,
            block_size=lora_config.block_size,
            pad_token_id=lora_config.pad_token_id,
            eos_token_id=lora_config.eos_token_id,
            seed=lora_config.seed,
        )

        super().__init__(
            model=model,
            config=sft_equiv_config,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            base_val_loader=base_val_loader,
            tokenizer=tokenizer,
            checkpoint_manager=checkpoint_manager,
            model_config=model_config,
        )

        # Audit trainable parameter counts
        self.param_audit = count_trainable_parameters(self.model)
        assert self.param_audit["trainable_params"] > 0, "Error: No trainable parameters found in LoRA model!"

    def overfit_tiny_batch(
        self,
        batch: Dict[str, torch.Tensor],
        target_loss: float = 0.10,
        max_steps: int = 150,
        lr: float = 0.02,
    ) -> Dict[str, Any]:
        """
        Deterministic verification gate for LoRA: confirms that the LoRA adapter
        parameters optimize effectively on a tiny batch without gradient blockage.
        """
        self.model.train()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

        initial_loss = None
        final_loss = None

        for step in range(1, max_steps + 1):
            optimizer.zero_grad()
            _, loss = self.forward_step(batch)
            loss_val = loss.item()

            if initial_loss is None:
                initial_loss = loss_val

            loss.backward()
            optimizer.step()

            final_loss = loss_val
            if loss_val <= target_loss:
                return {
                    "converged": True,
                    "initial_loss": initial_loss,
                    "final_loss": final_loss,
                    "steps_taken": step,
                }

        return {
            "converged": final_loss <= target_loss,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "steps_taken": max_steps,
        }

    def save_checkpoint(
        self,
        val_loss: float,
        is_best: bool = False,
        metrics: Optional[Dict[str, float]] = None,
    ):
        """
        Saves both:
        1. Lightweight adapter-only checkpoint (< 2 MB)
        2. Full checkpoint via CheckpointManager if configured
        """
        if self.checkpoint_manager is not None:
            super().save_checkpoint(val_loss, is_best=is_best, metrics=metrics)

        save_dir = Path("checkpoints") / self.lora_config.phase_tag
        if is_best:
            best_adapter_path = save_dir / "best" / "lora_adapter.pt"
            save_lora_adapter(
                model=self.model,
                save_path=best_adapter_path,
                config=self.lora_config,
                metadata={
                    "step": self.step,
                    "val_loss": val_loss,
                    "val_ppl": round(float(2.71828 ** min(val_loss, 20.0)), 4),
                    "is_best": True,
                    **(metrics or {}),
                },
            )


# Parity aliases
Phase7LoRATrainingConfig = Phase7LoRAConfig
TrainerPhase7Day33 = LoRATrainer
TrainerPhase7LoRA = LoRATrainer

__all__ = [
    "Phase7LoRATrainingConfig",
    "TrainerPhase7Day33",
    "TrainerPhase7LoRA",
    "LoRATrainer",
]
