"""
Training & Telemetry Package (src/training/__init__.py)

Central exports for training infrastructure across all project phases:
- BaseTrainer & BaseTrainingConfig: Central foundation
- TrainerPhase2 (Trainer)
- TrainerPhase3 & Phase3TrainingConfig
- TrainerPhase4 & Phase4TrainingConfig
- TrainerPhase6 & Phase6TrainingConfig
- TrainerPhase7 & Phase7TrainingConfig
"""

from src.training.adaptive_vram import (
    format_vram_banner,
    get_adaptive_alignment_config,
    get_adaptive_inference_config,
    get_adaptive_vram_config,
    inspect_hardware_vram,
)
from src.training.base_trainer import BaseTrainer, BaseTrainingConfig
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer import configure_optimizers
from src.training.optimizer_base import (
    build_adamw_optimizer,
    is_fused_adamw_supported,
    partition_parameter_groups,
)
from src.training.optimizer_phase3 import configure_optimizers_phase3
from src.training.optimizer_phase4 import configure_optimizers_phase4
from src.training.optimizer_phase6 import configure_optimizers_phase6
from src.training.scheduler import CosineWarmupScheduler, get_cosine_lr
from src.training.train import Trainer, run_phase_experiment
from src.training.trainer_phase2 import Phase2TrainingConfig, TrainerPhase2
from src.training.trainer_phase3 import Phase3TrainingConfig, TrainerPhase3
from src.training.trainer_phase4 import Phase4TrainingConfig, TrainerPhase4
from src.training.trainer_phase6 import Phase6TrainingConfig, TrainerPhase6
from src.training.trainer_phase7 import (
    LoRATrainer,
    Phase7Day32Config,
    Phase7LoRATrainingConfig,
    Phase7TrainingConfig,
    TrainerPhase7,
    TrainerPhase7Day32,
    TrainerPhase7Day33,
    TrainerPhase7LoRA,
    audit_moe_routing,
)

__all__ = [
    "BaseTrainer",
    "BaseTrainingConfig",
    "Trainer",
    "TrainerPhase2",
    "Phase2TrainingConfig",
    "TrainerPhase3",
    "Phase3TrainingConfig",
    "TrainerPhase4",
    "Phase4TrainingConfig",
    "TrainerPhase6",
    "Phase6TrainingConfig",
    "TrainerPhase7",
    "TrainerPhase7Day32",
    "TrainerPhase7Day33",
    "TrainerPhase7LoRA",
    "LoRATrainer",
    "Phase7TrainingConfig",
    "Phase7Day32Config",
    "Phase7LoRATrainingConfig",
    "audit_moe_routing",
    "configure_optimizers",
    "configure_optimizers_phase3",
    "configure_optimizers_phase4",
    "configure_optimizers_phase6",
    "is_fused_adamw_supported",
    "partition_parameter_groups",
    "build_adamw_optimizer",
    "CheckpointManager",
    "run_phase_experiment",
    "get_cosine_lr",
    "CosineWarmupScheduler",
    "ExperimentObserver",
    "get_adaptive_vram_config",
    "get_adaptive_inference_config",
    "format_vram_banner",
    "inspect_hardware_vram",
]
