"""
Phase 7 Day 32 Trainer: Supervised Fine-Tuning (src/training/trainer_phase7_day32.py)

Dedicated trainer for Phase 7 Day 32 SFT:
- Assistant-only loss optimization with prompt loss masking (labels=-100)
- Single-best validation checkpointing adhering to project schema
- Pre-training distribution stability and MoE routing entropy auditing
"""

from src.alignment.dataset import PromptTemplate, SFTDataset, SFTExample
from src.alignment.trainer import SFTConfig, SFTTrainer, audit_moe_routing

# Parity aliases
Phase7Day32Config = SFTConfig
TrainerPhase7Day32 = SFTTrainer

__all__ = [
    "Phase7Day32Config",
    "TrainerPhase7Day32",
    "SFTConfig",
    "SFTTrainer",
    "audit_moe_routing",
]
