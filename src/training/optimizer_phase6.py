"""
Phase 6 Optimizer Configuration & Parameter Grouping (src/training/optimizer_phase6.py)

Key features for Era 4 Sparse DeepSeekMoE Architecture:
- Disjoint parameter partitioning:
  - 2D+ matrices: decayed (attention Q/K/V/O, shared/routed SwiGLU expert weights, router projection).
  - 1D parameters: non-decayed (RMSNorm scales, QK-Norm scales, 1D biases).
  - Non-gradient registered buffers (such as dynamic expert_bias) are excluded from optimizer groups.
- Zero intersection assertion between decay and no-decay parameter sets.
- Dynamic PyTorch fused AdamW kernel capability detection and hardware auditing.
- Preserves full compatibility with earlier phase optimizers.
"""

import inspect
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.nn as nn

from src.training.optimizer_phase3 import is_fused_adamw_supported, get_parameter_groups_phase3


def get_parameter_groups_phase6(
    model: nn.Module,
    weight_decay: float = 0.1,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Partitions Sparse MoE model parameters into disjoint decay and no-decay groups:
    - Decayed: 2D+ weight matrices (attention projections, SwiGLU expert weights, router weights)
    - Non-decayed: 1D tensors (RMSNorm / LayerNorm scale parameters, QK-Norm scale vectors)
    """
    return get_parameter_groups_phase3(model, weight_decay=weight_decay)


def configure_optimizers_phase6(
    model: nn.Module,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
    device_type: str = "cuda",
) -> Tuple[torch.optim.AdamW, Dict[str, Any]]:
    """
    Constructs an AdamW optimizer tailored for Era 4 Sparse DeepSeekMoE:
    - Applies strict disjoint parameter grouping.
    - Enables fused AdamW kernel if available and requested on CUDA.
    - Returns initialized optimizer and telemetry metadata.
    """
    param_groups, group_stats = get_parameter_groups_phase6(model, weight_decay=weight_decay)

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
        "fused_active": use_fused,
        "decay_params_count": group_stats["num_decay_params"],
        "no_decay_params_count": group_stats["num_nodecay_params"],
        "total_params": group_stats["num_decay_params"] + group_stats["num_nodecay_params"],
        "decay_weight": weight_decay,
        "learning_rate": learning_rate,
    }

    return optimizer, metadata
