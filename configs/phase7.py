"""
Phase 7 Configuration: Post-Training Alignment & SFT (configs/phase7.py)

Task-specific alignment settings: Supervised Fine-Tuning with prompt loss masking,
held-out evaluation, and MoE routing health monitoring.
"""

from dataclasses import dataclass
from typing import Optional

from configs.base import ModelConfig


@dataclass
class Phase7AlignmentConfig:
    """Configuration for Phase 7 post-training alignment and SFT."""
    phase_tag: str = "phase7_sft_moe"
    base_phase_tag: str = "phase6_deepseek_moe"
    learning_rate: float = 5e-5
    min_lr: float = 1e-5
    weight_decay: float = 0.01
    micro_batch_size: int = 8
    grad_accum_steps: int = 2
    max_steps: int = 150
    eval_interval_steps: int = 25
    eval_batches: int = 10
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
