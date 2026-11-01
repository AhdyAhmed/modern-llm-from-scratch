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

from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer import configure_optimizers
from src.training.scheduler import CosineWarmupScheduler, get_cosine_lr
from src.training.train import Trainer, run_phase_experiment

__all__ = [
    "Trainer",
    "CheckpointManager",
    "run_phase_experiment",
    "configure_optimizers",
    "get_cosine_lr",
    "CosineWarmupScheduler",
    "ExperimentObserver",
]
