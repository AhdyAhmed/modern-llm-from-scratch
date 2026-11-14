"""
Central Optimizer Infrastructure (src/training/optimizer_base.py)

Provides shared parameter partitioning, hardware auditing, and AdamW construction
across all training phases. Implements strict disjoint parameter grouping
(2D+ matrices decayed, 1D biases and normalizations non-decayed).
"""

import inspect
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn


def is_fused_adamw_supported() -> bool:
    """
    Determines if PyTorch's fused AdamW implementation is available and supported
    on the current system.
    """
    if not torch.cuda.is_available():
        return False
    try:
        sig = inspect.signature(torch.optim.AdamW.__init__)
        return "fused" in sig.parameters
    except Exception:
        return False


def partition_parameter_groups(
    model: nn.Module,
    weight_decay: float = 0.1,
    extra_no_decay_names: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Partitions model parameters into strictly disjoint groups:
    - Decayed: 2D+ weight matrices (linear projections, embedding tables, expert matrices)
    - Non-decayed: 1D tensors (LayerNorm/RMSNorm scale parameters, QK-Norm scales, biases)

    Validates:
    1. Every trainable parameter is assigned to exactly one group.
    2. Zero intersection between decay and no-decay parameter sets.
    """
    decay_params: List[nn.Parameter] = []
    nodecay_params: List[nn.Parameter] = []
    decay_names: Set[str] = set()
    nodecay_names: Set[str] = set()

    extra_no_decay = extra_no_decay_names or set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in extra_no_decay or param.dim() < 2:
            nodecay_params.append(param)
            nodecay_names.add(name)
        else:
            decay_params.append(param)
            decay_names.add(name)

    # Invariant checks
    inter = decay_names.intersection(nodecay_names)
    assert len(inter) == 0, f"Disjoint group violation: parameters found in both groups: {inter}"

    all_trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assigned = decay_names.union(nodecay_names)
    assert all_trainable == assigned, (
        f"Missing parameters in partitioning: {all_trainable - assigned}"
    )

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    stats = {
        "num_decay_params": sum(p.numel() for p in decay_params),
        "num_nodecay_params": sum(p.numel() for p in nodecay_params),
        "count_decay_tensors": len(decay_params),
        "count_nodecay_tensors": len(nodecay_params),
    }

    return optim_groups, stats


def build_adamw_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool = True,
    device_type: str = "cuda",
    extra_no_decay_names: Optional[Set[str]] = None,
) -> Tuple[torch.optim.AdamW, Dict[str, Any]]:
    """
    Unified AdamW factory for all project phases:
    - Performs strict disjoint parameter partitioning
    - Dynamically detects and binds PyTorch C++/CUDA fused AdamW kernel
    - Collects comprehensive parameter telemetry metadata
    """
    param_groups, group_stats = partition_parameter_groups(
        model, weight_decay=weight_decay, extra_no_decay_names=extra_no_decay_names
    )

    fused_available = is_fused_adamw_supported()
    use_fused = fused and fused_available and (device_type == "cuda")

    extra_args: Dict[str, Any] = {}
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
        "is_fused": use_fused,
        "fused_supported_on_device": fused_available,
        "fused_requested": fused,
        "fused_available": fused_available,
        "fused_enabled": use_fused,
        "fused_active": use_fused,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "betas": betas,
        "decay_params_count": group_stats["num_decay_params"],
        "no_decay_params_count": group_stats["num_nodecay_params"],
        "total_params": group_stats["num_decay_params"] + group_stats["num_nodecay_params"],
        **group_stats,
    }

    return optimizer, metadata
