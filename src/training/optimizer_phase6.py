"""
Phase 6 Optimizer Configuration (src/training/optimizer_phase6.py)

Phase-specific extensions for Era 4 Sparse DeepSeekMoE Architecture:
- Disjoint partitioning ensuring router projections and expert weights are properly decayed,
  while non-gradient registered buffers (such as dynamic expert bias) are excluded.
- Inherits shared partitioning and fused kernel binding from central `optimizer_base.py`.
"""

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from src.training.optimizer_base import (
    build_adamw_optimizer,
    is_fused_adamw_supported,
    partition_parameter_groups,
)


def get_parameter_groups_phase6(
    model: nn.Module,
    weight_decay: float = 0.1,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Partitions Sparse DeepSeekMoE parameters via central optimizer base."""
    return partition_parameter_groups(model, weight_decay=weight_decay)


def configure_optimizers_phase6(
    model: nn.Module,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
    device_type: str = "cuda",
) -> Tuple[torch.optim.AdamW, Dict[str, Any]]:
    """Constructs Sparse DeepSeekMoE AdamW optimizer using central optimizer base."""
    return build_adamw_optimizer(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        fused=fused,
        device_type=device_type,
    )
