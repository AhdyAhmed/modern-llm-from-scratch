"""
Phase 7 Day 35a2 Configuration: Advanced Multi-Source Math Reasoning SFT (configs/phase7_day35_advanced_math_sft.py)

Dedicated alignment configuration for Advanced Chain-of-Thought (CoT) Math Reasoning:
- Initializes from the Stage 1 baseline checkpoint: `checkpoints/phase7_math_sft_moe/best/best_model.pt`
- Curates a rich, balanced multi-dataset curriculum:
  1. `openai/gsm8k` (7,473 real human-authored grade school word problems)
  2. `meta-math/MetaMathQA` (395K diverse CoT re-phrasings and backward reasoning augmentations)
  3. `AI-MO/NuminaMath-CoT` (curated elementary arithmetic and algebra subset)
- Trains with assistant-only prompt loss masking (-100 on prompt and pad tokens).
- Overwrites `checkpoints/phase7_math_sft_moe/best/` upon reaching new best validation loss
  so Stage 2 (Pure GRPO) seamlessly inherits this superior multi-source reasoning policy.
- Strictly protects Day 32 Story SFT (`checkpoints/phase7_sft_moe/best/`) as read-only.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class Phase7AdvancedMathSFTConfig:
    """Configuration for Advanced Multi-Source Math Reasoning SFT Curriculum."""
    phase_tag: str = "phase7_advanced_math_sft_moe"
    base_phase_tag: str = "phase7_math_sft_moe"  # Initialized from Stage 1 SVAMP SFT checkpoint
    target_checkpoint_tag: str = "phase7_math_sft_moe"  # Updates Stage 1 checkpoint for GRPO ingestion

    # Multi-source dataset settings
    dataset_sources: List[str] = field(
        default_factory=lambda: ["openai/gsm8k", "meta-math/MetaMathQA", "AI-MO/NuminaMath-CoT"]
    )
    dataset_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "openai/gsm8k": 0.40,
            "meta-math/MetaMathQA": 0.40,
            "AI-MO/NuminaMath-CoT": 0.20,
        }
    )
    max_train_prompts: int = 3000
    max_val_prompts: int = 300
    max_test_prompts: int = 300
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
    seed: int = 42
    use_cache: bool = True

    # Optimization hyper-parameters
    learning_rate: float = 5e-5  # Fast domain alignment rate
    min_lr: float = 5e-6
    weight_decay: float = 0.01
    micro_batch_size: int = 4
    grad_accum_steps: int = 2  # Effective batch = 8
    max_steps: int = 350
    warmup_steps: int = 30
    eval_interval_steps: int = 25
    eval_samples: int = 24
    log_interval_steps: int = 10
    max_grad_norm: float = 1.0

    # Device & Precision
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
