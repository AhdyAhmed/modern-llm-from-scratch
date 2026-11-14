"""
Phase 3 Optimizer Configuration & Parameter Grouping (src/training/optimizer_phase3.py)

Phase-specific extensions for Era 2 Training Dynamics:
- Exposes `get_parameter_groups_phase3` and `configure_optimizers_phase3`.
- Inherits shared parameter partitioning and fused AdamW detection from central `optimizer_base.py`.
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from src.training.optimizer_base import (
    build_adamw_optimizer,
    is_fused_adamw_supported,
    partition_parameter_groups,
)


def get_parameter_groups_phase3(
    model: nn.Module, weight_decay: float = 0.1
) -> Tuple[List[Dict], Dict[str, int]]:
    """Partitions model parameters into disjoint groups via central optimizer base."""
    return partition_parameter_groups(model, weight_decay=weight_decay)


def configure_optimizers_phase3(
    model: nn.Module,
    weight_decay: float = 0.1,
    learning_rate: float = 6e-4,
    betas: Tuple[float, float] = (0.9, 0.95),
    fused: bool = True,
    device_type: str = "cuda",
) -> Tuple[torch.optim.Optimizer, Dict]:
    """Constructs Phase 3 AdamW optimizer using central optimizer base."""
    return build_adamw_optimizer(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
        fused=fused,
        device_type=device_type,
    )
