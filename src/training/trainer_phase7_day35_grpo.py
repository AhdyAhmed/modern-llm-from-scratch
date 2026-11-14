"""
Phase 7 Day 35 GRPO Trainer Alias (src/training/trainer_phase7_day35_grpo.py)

Exposes GRPOTrainer, Phase7GRPOTrainingConfig, and TrainerPhase7Day35 for compatibility
with modular day naming standards.
"""

from src.training.trainer_phase7_day35 import (
    GRPOTrainer,
    Phase7GRPOTrainingConfig,
    TrainerPhase7Day35,
    TrainerPhase7GRPO,
)

__all__ = [
    "GRPOTrainer",
    "Phase7GRPOTrainingConfig",
    "TrainerPhase7Day35",
    "TrainerPhase7GRPO",
]
