"""
Phase 7 Configuration Hub: Post-Training Alignment & Reasoning (configs/phase7.py)

Modular aggregation of Phase 7 configurations distributed by day:
- Day 32: configs/phase7_day32_sft.py (Supervised Fine-Tuning with prompt masking)
- Day 33: configs/phase7_day33_lora.py (LoRA adapters vs full SFT comparison)
- Day 34: configs/phase7_day34_dpo.py (Direct Preference Optimization - DPO)
- Day 35: configs/phase7_day35_grpo.py (Group Relative Policy Optimization - GRPO)
- Day 36: configs/phase7_day36_capstone.py (Capstone Showdown & Multi-Track Handoff)
"""

from configs.phase7_day32_sft import Phase7AlignmentConfig, Phase7SFTConfig
from configs.phase7_day33_lora import Phase7LoRAConfig, get_lora_sweep_configs
from configs.phase7_day34_dpo import Phase7DPOConfig
from configs.phase7_day35_grpo import Phase7GRPOConfig
from configs.phase7_day36_capstone import (
    Phase7CapstoneConfig,
    get_capstone_default_config,
    get_capstone_test_config,
)

__all__ = [
    # Day 32 SFT
    "Phase7SFTConfig",
    "Phase7AlignmentConfig",
    # Day 33 LoRA
    "Phase7LoRAConfig",
    "get_lora_sweep_configs",
    # Day 34 DPO
    "Phase7DPOConfig",
    # Day 35 GRPO
    "Phase7GRPOConfig",
    # Day 36 Capstone
    "Phase7CapstoneConfig",
    "get_capstone_default_config",
    "get_capstone_test_config",
]
