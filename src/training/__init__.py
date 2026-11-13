"""
Training & Telemetry Package (src/training/__init__.py)

Exposes:
- `Trainer`: High-level training loop coordinator with time-budgeting and resume
- `CheckpointManager`: Structured checkpoint organizer and phase dependency resolver
- `run_phase_experiment`: Milestone runner compatible with Colab runner notebooks
- `configure_optimizers`: 2D weight decay decoupled optimizer factory
- `get_cosine_lr`: Cosine annealing learning rate function with warmup
- `CosineWarmupScheduler`: Stateful learning rate scheduler
- `ExperimentObserver`: Automated empirical metrics logger and report generator
"""

from src.training.adaptive_vram import (
    format_vram_banner,
    get_adaptive_alignment_config,
    get_adaptive_inference_config,
    get_adaptive_vram_config,
    inspect_hardware_vram,
)
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer import configure_optimizers
from src.training.optimizer_phase3 import configure_optimizers_phase3, is_fused_adamw_supported
from src.training.optimizer_phase4 import configure_optimizers_phase4
from src.training.scheduler import CosineWarmupScheduler, get_cosine_lr
from src.training.train import Trainer, run_phase_experiment
from src.training.trainer_phase3 import Phase3TrainingConfig, TrainerPhase3
from src.training.trainer_phase4 import Phase4TrainingConfig, TrainerPhase4
from src.training.trainer_phase6 import Phase6TrainingConfig, TrainerPhase6
from src.training.optimizer_phase6 import configure_optimizers_phase6

__all__ = [
    "Trainer",
    "TrainerPhase3",
    "Phase3TrainingConfig",
    "TrainerPhase4",
    "Phase4TrainingConfig",
    "TrainerPhase6",
    "Phase6TrainingConfig",
    "configure_optimizers_phase6",
    "CheckpointManager",
    "run_phase_experiment",
    "configure_optimizers",
    "configure_optimizers_phase3",
    "configure_optimizers_phase4",
    "is_fused_adamw_supported",
    "get_cosine_lr",
    "CosineWarmupScheduler",
    "ExperimentObserver",
    "get_adaptive_vram_config",
    "get_adaptive_inference_config",
    "format_vram_banner",
    "inspect_hardware_vram",
]
