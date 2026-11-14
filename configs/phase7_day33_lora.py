"""
Phase 7 Day 33 Configuration: LoRA Adapters vs Full SFT (configs/phase7_day33_lora.py)

Task-specific alignment settings for Low-Rank Adaptation (LoRA) comparison:
- Frozen base weights with W_effective = W0 + (alpha/r) * B @ A
- Sweep across ranks r in {4, 8, 16} under identical data & step budget (150 steps)
- Target modules default: attention projections ('q_proj', 'v_proj')
- Adapter-only gradient isolation and lightweight checkpointing
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from configs.base import ModelConfig


@dataclass
class Phase7LoRAConfig:
    """Configuration for Phase 7 Day 33 Low-Rank Adaptation (LoRA)."""
    phase_tag: str = "phase7_lora_moe"
    base_phase_tag: str = "phase6_deepseek_moe"
    
    # LoRA hyper-parameters
    r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    
    # Training hyper-parameters (matched to Day 32 budget)
    learning_rate: float = 2e-4
    min_lr: float = 2e-5
    weight_decay: float = 0.0
    micro_batch_size: int = 8
    grad_accum_steps: int = 2
    max_steps: int = 150
    eval_interval_steps: int = 25
    eval_batches: int = 10
    max_grad_norm: float = 1.0
    
    # Tokenization & Sequence limits
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
    seed: int = 42

    @property
    def scaling(self) -> float:
        """LoRA scaling factor alpha / r."""
        return self.lora_alpha / self.r if self.r > 0 else 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_lora_sweep_configs(
    base_phase_tag: str = "phase6_deepseek_moe",
    ranks: Optional[List[int]] = None,
) -> Dict[int, Phase7LoRAConfig]:
    """
    Produces standardized LoRA configurations for rank sweep r in {4, 8, 16}.
    Maintains constant alpha = 16.0 or matched scaling alpha = 2*r.
    """
    if ranks is None:
        ranks = [4, 8, 16]
    configs = {}
    for r in ranks:
        configs[r] = Phase7LoRAConfig(
            phase_tag=f"phase7_lora_moe_r{r}",
            base_phase_tag=base_phase_tag,
            r=r,
            lora_alpha=16.0,
            learning_rate=2e-4,
            max_steps=150,
        )
    return configs
