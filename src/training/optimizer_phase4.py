"""
Phase 4 Optimizer Configuration & Parameter Grouping (src/training/optimizer_phase4.py)

Key features for Era 3 Modern Dense Architecture:
- Strict disjoint parameter partitioning: 2D+ tensors (decay) vs 1D tensors (RMSNorm / bias non-decayed).
- Preserves full compatibility with RMSNorm, RoPE, SwiGLU, and QK-Norm modules.
- Runtime dynamic detection of PyTorch Fused AdamW kernel support.
- Hardware capability auditing (CUDA availability, fused kernel compatibility).
- Preserves Phase 2 and Phase 3 optimizers completely untouched.
"""

import inspect
from typing import Dict, List, Set, Tuple

import torch
import torch.nn as nn

from src.training.optimizer_phase3 import is_fused_adamw_supported, get_parameter_groups_phase3


def get_parameter_groups_phase4(
    model: nn.Module, weight_decay: float = 0.1
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Partitions Modern Dense model parameters into disjoint groups:
    - 2D+ weight matrices (decayed by weight_decay)
    - 1D biases and RMSNorm / LayerNorm scale parameters (0.0 decay)

    Validates that:
    1. Every trainable parameter is assigned to exactly one group.
    2. Zero intersection between decay and no-decay parameter sets.
    """
    return get_parameter_groups_phase3(model, weight_decay=weight_decay)


def configure_optimizers_phase4(
    model: nn.Module,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
    device_type: str = "cuda",
) -> Tuple[torch.optim.AdamW, Dict[str, any]]:
    """
    Constructs an AdamW optimizer tailored for Era 3 Modern Dense models:
    - Applies disjoint parameter grouping (preserving RMSNorm scale parameters).
    - Enables PyTorch's native C++/CUDA fused AdamW kernel if available and requested.
    - Returns optimizer and telemetry metadata.
    """
    param_groups, group_stats = get_parameter_groups_phase4(model, weight_decay=weight_decay)

    # Auditing fused AdamW compatibility
    fused_available = is_fused_adamw_supported()
    use_fused = fused and fused_available and (device_type == "cuda")

    extra_args = {}
    if use_fused:
        extra_args["fused"] = True

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=learning_rate,
        betas=betas,
        eps=eps,
        **extra_args,
    )

    metadata = {
        "fused_requested": fused,
        "fused_available": fused_available,
        "fused_enabled": use_fused,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "betas": betas,
        **group_stats,
    }

    return optimizer, metadata
