"""
Phase 7 Day 35a Configuration: Math Reasoning SFT Alignment (configs/phase7_day35_math_sft.py)

Task-specific alignment settings for Stage 1 Math SFT:
- Adapts 42.8M Sparse DeepSeekMoE base model from TinyStories narrative distribution
  to elementary arithmetic reasoning and structured tags (<think>...</think><answer>...</answer>).
- Trains on Hugging Face arithmetic reasoning datasets (ChilleD/SVAMP, openai/gsm8k).
- Applies assistant-only prompt loss masking (-100 on prompt & pad tokens).
- Saves best-performing checkpoint strictly to `checkpoints/phase7_math_sft_moe/best/`
  (completely isolated from Day 32 SFT in `checkpoints/phase7_sft_moe/best/`).
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class Phase7MathSFTConfig:
    """Configuration for Phase 7 Day 35a Math Reasoning SFT Alignment."""
    phase_tag: str = "phase7_math_sft_moe"
    base_phase_tag: str = "phase7_sft_moe"  # Initialized from Day 32 SFT (or phase6_deepseek_moe)

    # Dataset & Tokenization limits
    dataset_name: str = "ChilleD/SVAMP"
    max_train_prompts: int = 1500
    max_val_prompts: int = 200
    max_test_prompts: int = 200
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
    seed: int = 42
    use_cache: bool = True

    # Optimization hyper-parameters
    learning_rate: float = 5e-5  # SFT fine-tuning rate (accelerates domain transfer from stories to math)
    min_lr: float = 5e-6
    weight_decay: float = 0.01
    micro_batch_size: int = 4
    grad_accum_steps: int = 2  # Effective batch = 8
    max_steps: int = 300
    warmup_steps: int = 30
    eval_interval_steps: int = 25
    eval_samples: int = 20
    log_interval_steps: int = 10
    max_grad_norm: float = 1.0

    # Device & Precision
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True  # Automatic mixed precision on CUDA

    def __post_init__(self):
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
