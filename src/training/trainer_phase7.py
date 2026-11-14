"""
Phase 7 Alignment Trainer Hub (src/training/trainer_phase7.py)

Modular aggregation of Phase 7 trainers distributed by day:
- Day 32: src/training/trainer_phase7_day32.py (SFTTrainer for full SFT with prompt masking)
- Day 33: src/training/trainer_phase7_day33.py (LoRATrainer for low-rank adapter optimization)
- Day 34: src/training/trainer_phase7_day34.py (DPOTrainer for direct preference optimization)
- Day 35: src/training/trainer_phase7_day35.py (GRPOTrainer for group relative policy optimization)
"""

from src.training.trainer_phase7_day32 import (
    Phase7Day32Config,
    SFTConfig,
    SFTTrainer,
    TrainerPhase7Day32,
    audit_moe_routing,
)
from src.training.trainer_phase7_day33 import (
    LoRATrainer,
    Phase7LoRATrainingConfig,
    TrainerPhase7Day33,
    TrainerPhase7LoRA,
)
from src.training.trainer_phase7_day34 import (
    DPOTrainer,
    Phase7DPOTrainingConfig,
    TrainerPhase7Day34,
)
from src.training.trainer_phase7_day35 import (
    GRPOTrainer,
    Phase7GRPOTrainingConfig,
    TrainerPhase7Day35,
)

# Parity aliases across Phase 7
Phase7TrainingConfig = SFTConfig
TrainerPhase7 = SFTTrainer

__all__ = [
    # Day 32 SFT
    "Phase7TrainingConfig",
    "Phase7Day32Config",
    "TrainerPhase7",
    "SFTConfig",
    "SFTTrainer",
    "TrainerPhase7Day32",
    "audit_moe_routing",
    # Day 33 LoRA
    "LoRATrainer",
    "Phase7LoRATrainingConfig",
    "TrainerPhase7Day33",
    "TrainerPhase7LoRA",
    # Day 34 DPO
    "DPOTrainer",
    "Phase7DPOTrainingConfig",
    "TrainerPhase7Day34",
    # Day 35 GRPO
    "GRPOTrainer",
    "Phase7GRPOTrainingConfig",
    "TrainerPhase7Day35",
]
