"""
Phase 7 Model Hub: Post-Training Alignment & Reasoning (src/model/phase7_model.py)

Modular aggregation of Phase 7 model extensions distributed by day:
- Day 32: src/model/phase7_day32_model.py (Phase7SFTModel for full SFT with prompt masking)
- Day 33: src/model/phase7_day33_model.py (Phase7LoRAModel for LoRA adapters vs full SFT)
- Day 34: src/model/phase7_day34_model.py (Phase7DPOModel for Direct Preference Optimization)
- Day 35: src/model/phase7_day35_model.py (Phase7GRPOModel for Group Relative Policy Optimization)
- Day 36: src/model/phase7_day36_model.py (Phase7CapstoneModel for unified multi-track qualification)
"""

from src.model.phase7_day32_model import Phase7SFTModel
from src.model.phase7_day33_model import Phase7LoRAModel, build_phase7_lora_model
from src.model.phase7_day34_model import Phase7DPOModel, build_phase7_dpo_model
from src.model.phase7_day35_model import Phase7GRPOModel, build_phase7_grpo_model
from src.model.phase7_day36_model import Phase7CapstoneModel, build_phase7_capstone_model

__all__ = [
    # Day 32 SFT
    "Phase7SFTModel",
    # Day 33 LoRA
    "Phase7LoRAModel",
    "build_phase7_lora_model",
    # Day 34 DPO
    "Phase7DPOModel",
    "build_phase7_dpo_model",
    # Day 35 GRPO
    "Phase7GRPOModel",
    "build_phase7_grpo_model",
    # Day 36 Capstone
    "Phase7CapstoneModel",
    "build_phase7_capstone_model",
]
