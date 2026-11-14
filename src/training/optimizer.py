"""
Phase 2 Optimizer Configuration (src/training/optimizer.py)

Constructs the Phase 2 baseline AdamW optimizer using central parameter partitioning.
Preserves legacy API signature for backward compatibility.
"""

from typing import Tuple

import torch
import torch.nn as nn

from src.training.optimizer_base import (
    build_adamw_optimizer,
    is_fused_adamw_supported,
    partition_parameter_groups,
)


def configure_optimizers(
    model: nn.Module,
    weight_decay: float = 0.1,
    learning_rate: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.95),
    fused: bool = True,
) -> torch.optim.Optimizer:
    """
    Decouples 2D weight matrices (linear layers, embeddings) from 1D biases and normalizations.
    Delegates to central optimizer infrastructure.
    """
    device_type = "cuda" if next(model.parameters()).is_cuda else "cpu"
    optimizer, _ = build_adamw_optimizer(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
        fused=fused,
        device_type=device_type,
    )
    return optimizer
