"""
Phase 7 Day 34 Configuration: Direct Preference Optimization (DPO) (configs/phase7_day34_dpo.py)

Task-specific alignment settings for Direct Preference Optimization (DPO):
- Pairs of (prompt, chosen, rejected) completions
- Reference-anchored implicit reward: r(x, y) = beta * log(pi(y|x) / pi_ref(y|x))
- DPO loss: -log(sigmoid(beta * (log(pi_w/ref_w) - log(pi_l/ref_l))))
- Mathematical step-0 invariant: L_DPO(pi = pi_ref) = ln(2) approx 0.693147
- Target dataset: tanquangduong/TinyStories_Preference (parquet, verified available)
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch
from configs.base import ModelConfig


@dataclass
class Phase7DPOConfig:
    """Configuration for Phase 7 Day 34 Direct Preference Optimization (DPO)."""
    phase_tag: str = "phase7_dpo_moe"
    base_phase_tag: str = "phase7_sft_moe"
    
    # DPO objective parameters
    beta: float = 0.1  # KL temperature penalty factor
    label_smoothing: float = 0.0  # Conservative DPO label smoothing parameter in [0.0, 0.5)
    reference_free: bool = False  # If True, trains without reference policy
    length_normalization: bool = False  # If True, normalizes sequence logps by completion length to mitigate length bias
    
    # Policy architecture mode: full fine-tuning or LoRA adaptation
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0  # 0.0 default for DPO to eliminate logp sampling noise
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    
    # Optimization hyper-parameters
    learning_rate: float = 5e-6  # Conservative learning rate for SFT policy refinement
    min_lr: float = 5e-7
    weight_decay: float = 0.01
    micro_batch_size: int = 4  # 4 pairs = 8 forward sequences
    grad_accum_steps: int = 4  # Effective batch = 16 pairs = 32 sequences
    max_steps: int = 150
    eval_interval_steps: int = 25
    eval_batches: int = 10
    log_interval_steps: int = 5
    max_grad_norm: float = 1.0
    
    # Dataset & Tokenization limits
    dataset_name: str = "tanquangduong/TinyStories_Preference"
    max_train_pairs: int = 2000
    max_val_pairs: int = 250
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    reference_device: Optional[str] = None  # If specified (e.g. 'cpu'), reference model is placed on this device
    use_amp: bool = True  # Automatic mixed precision on CUDA

    def __post_init__(self):
        if self.beta <= 0.0:
            raise ValueError(f"DPO beta must be strictly positive, got {self.beta}")
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError(f"DPO label_smoothing must be in [0.0, 0.5), got {self.label_smoothing}")
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
