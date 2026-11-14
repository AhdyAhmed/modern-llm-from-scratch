"""
Phase 2 End-to-End Training & Resuming Orchestrator (src/training/train.py)

Provides backward-compatible entry points for Phase 2 training.
Delegates to `src/training/trainer_phase2.py` and central `BaseTrainer`.
"""

from src.training.trainer_phase2 import (
    Phase2TrainingConfig,
    TrainerPhase2,
    run_phase_experiment,
)

# Export Trainer alias for legacy imports
Trainer = TrainerPhase2

__all__ = ["Trainer", "TrainerPhase2", "Phase2TrainingConfig", "run_phase_experiment"]
