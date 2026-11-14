"""
Phase 7 Day 35 Configuration: Group Relative Policy Optimization (GRPO) (configs/phase7_day35_grpo.py)

Task-specific alignment settings for Group Relative Policy Optimization (GRPO):
- G sampled rollouts per prompt with temperature T
- Deterministic answer verifier on grade-school arithmetic datasets (ChilleD/SVAMP & openai/gsm8k)
- Group advantage normalization with zero-variance degenerate group handling
- Clipped surrogate policy ratio with token-level reference KL penalty (DeepSeekMath GRPO)
- Theoretical Step-0 invariant: L_GRPO == 0.000000 +- 1e-6 when pi == old == ref
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch


@dataclass
class Phase7GRPOConfig:
    """Configuration for Phase 7 Day 35 Group Relative Policy Optimization (GRPO)."""
    phase_tag: str = "phase7_grpo_moe"
    base_phase_tag: str = "phase7_advanced_math_sft_moe"  # Initialized from Stage 1b Multi-Source CoT SFT (or Stage 1a phase7_math_sft_moe)
    stage1_phase_tag: str = "phase7_advanced_math_sft_moe"  # Stage 1 reference tag

    # GRPO objective & rollout parameters
    group_size: int = 4  # G rollouts sampled per prompt
    clip_eps: float = 0.2  # PPO/GRPO probability ratio clipping parameter
    beta: float = 0.04  # Reference policy KL penalty coefficient
    temperature: float = 1.0  # Sampling temperature for rollouts
    top_k: Optional[int] = None  # Optional top-k sampling limit
    top_p: Optional[float] = None  # Optional top-p nucleus threshold
    max_gen_tokens: int = 128  # Maximum generation budget per completion
    format_reward_weight: float = 0.1  # Bonus weight for structured reasoning tags (<think>...</think>)
    acc_reward_weight: float = 1.0  # Weight for deterministic numeric correctness
    use_reward_shaping: bool = True  # Smooth exploration reward shaping to break cold-start zero-variance lock
    min_variance_threshold: float = 1e-6  # Threshold below which group advantages are zeroed

    # Policy architecture mode: full fine-tuning or LoRA adaptation
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

    # Optimization hyper-parameters
    learning_rate: float = 5e-6  # Conservative learning rate for RL policy refinement
    min_lr: float = 5e-7
    weight_decay: float = 0.01
    micro_batch_size: int = 2  # 2 prompts per micro-batch = 8 rollouts per forward pass
    grad_accum_steps: int = 2  # Effective batch = 4 prompts = 16 rollouts
    max_steps: int = 150
    eval_interval_steps: int = 25
    eval_batches: int = 10
    log_interval_steps: int = 5
    max_grad_norm: float = 1.0

    # Stage 1: Math SFT Alignment (Pre-GRPO Warmup on HF dataset)
    stage1_sft_steps: int = 300  # Number of steps for Stage 1 Math SFT on Hugging Face dataset (meaningful impact on base model)
    stage1_sft_lr: float = 2e-5  # Stage 1 learning rate
    stage1_sft_batch_size: int = 4  # Micro-batch size for Stage 1 SFT
    stage1_eval_interval: int = 50  # Validation loss evaluation interval during Stage 1
    stage1_save_checkpoint: bool = True  # Save best Stage 1 model to checkpoints/phase7_math_sft_moe/best/
    stage1_load_if_exists: bool = True  # If Stage 1 checkpoint already exists, load it directly to save time

    # Backward compatibility aliases
    warmup_sft_steps: int = 300  # Number of SFT warmup steps on math solutions before GRPO
    warmup_sft_lr: float = 2e-5  # SFT warmup learning rate

    # Dataset & Tokenization limits
    dataset_name: str = "openai/gsm8k"
    eval_dataset_name: str = "ChilleD/SVAMP"
    max_train_prompts: int = 1500
    max_val_prompts: int = 200
    max_test_prompts: int = 200
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    reference_device: Optional[str] = None  # If specified, puts reference model on this device (e.g. 'cpu')
    use_amp: bool = True  # Automatic mixed precision on CUDA

    def __post_init__(self):
        if self.group_size < 2:
            raise ValueError(f"GRPO group_size must be >= 2, got {self.group_size}")
        if self.clip_eps <= 0.0:
            raise ValueError(f"clip_eps must be strictly positive, got {self.clip_eps}")
        if self.beta < 0.0:
            raise ValueError(f"beta must be non-negative, got {self.beta}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be strictly positive, got {self.temperature}")
        if self.max_gen_tokens < 1:
            raise ValueError(f"max_gen_tokens must be >= 1, got {self.max_gen_tokens}")
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        # Synchronize Stage 1 SFT steps aliases
        if self.warmup_sft_steps != 300 and self.stage1_sft_steps == 300:
            self.stage1_sft_steps = self.warmup_sft_steps
        elif self.stage1_sft_steps != 300 and self.warmup_sft_steps == 300:
            self.warmup_sft_steps = self.stage1_sft_steps
        if self.warmup_sft_lr != 2e-5 and self.stage1_sft_lr == 2e-5:
            self.stage1_sft_lr = self.warmup_sft_lr
        elif self.stage1_sft_lr != 2e-5 and self.warmup_sft_lr == 2e-5:
            self.warmup_sft_lr = self.stage1_sft_lr

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
