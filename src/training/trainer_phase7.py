"""
Phase 7 Alignment Trainer (src/training/trainer_phase7.py)

Provides architectural parity with earlier pre-training trainers:
- TrainerPhase3 (src/training/trainer_phase3.py)
- TrainerPhase4 (src/training/trainer_phase4.py)
- TrainerPhase6 (src/training/trainer_phase6.py)
- TrainerPhase7 (src/training/trainer_phase7.py)

Exposes `TrainerPhase7` and `Phase7TrainingConfig`, wrapping the post-training
alignment subsystem in `src/alignment/trainer.py` (supporting prompt loss masking,
assistant supervision, held-out evaluation, and MoE routing audits).
"""

from typing import Any, Dict, List, Optional, Union
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.alignment.dataset import PromptTemplate, SFTDataset, SFTExample
from src.alignment.trainer import SFTConfig, SFTTrainer, audit_moe_routing

# Parity aliases across all training phases
Phase7TrainingConfig = SFTConfig
TrainerPhase7 = SFTTrainer

__all__ = [
    "Phase7TrainingConfig",
    "TrainerPhase7",
    "SFTConfig",
    "SFTTrainer",
    "audit_moe_routing",
]
