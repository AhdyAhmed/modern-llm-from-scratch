"""
Phase 7 Alignment Trainer Hub (src/training/trainer_phase7.py)

Modular aggregation of Phase 7 trainers distributed by day:
- Day 32: src/training/trainer_phase7_day32.py (SFTTrainer for full SFT with prompt masking)
- Day 33: src/training/trainer_phase7_day33.py (LoRATrainer for low-rank adapter optimization)
- Day 34: src/training/trainer_phase7_day34.py (DPOTrainer for direct preference optimization)
- Day 35: src/training/trainer_phase7_day35.py (GRPOTrainer for group relative policy optimization)
- Day 36: src/training/trainer_phase7_day36.py (CapstoneBenchmarkRunner / TrainerPhase7Day36)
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
from src.training.trainer_phase7_day36 import (
    CapstoneBenchmarkRunner,
    CapstoneTrainer,
    Phase7Day36Config,
    TrainerPhase7Day36,
)

# Parity aliases across Phase 7
Phase7TrainingConfig = SFTConfig
TrainerPhase7 = SFTTrainer

__all__ = [
    # Day 32 SFT
    "Phase7TrainingConfig",
    "Phase7Day32Config",
    "TrainerPhase7",
    "TrainerPhase7Day32",
    "SFTConfig",
    "SFTTrainer",
    "audit_moe_routing",
    # Day 33 LoRA
    "Phase7LoRATrainingConfig",
    "TrainerPhase7Day33",
    "TrainerPhase7LoRA",
    "LoRATrainer",
    # Day 34 DPO
    "Phase7DPOTrainingConfig",
    "TrainerPhase7Day34",
    "DPOTrainer",
    # Day 35 GRPO
    "Phase7GRPOTrainingConfig",
    "TrainerPhase7Day35",
    "GRPOTrainer",
    # Day 36 Capstone
    "Phase7Day36Config",
    "TrainerPhase7Day36",
    "CapstoneTrainer",
    "CapstoneBenchmarkRunner",
]
