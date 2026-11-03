"""
Phase 3 Optimizer Configuration & Parameter Grouping (src/training/optimizer_phase3.py)

Key upgrades for Era 2 (Phase 3):
- Strict disjoint parameter partitioning: 2D+ tensors (decay) vs 1D tensors (no-decay).
- Dynamic runtime detection of PyTorch Fused AdamW kernel support.
- Hardware capability auditing (CUDA availability, fused kernel compatibility).
- Preserves Phase 2's `src/training/optimizer.py` completely untouched.
"""

import inspect
from typing import Dict, List, Set, Tuple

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


def get_parameter_groups_phase3(
    model: nn.Module, weight_decay: float = 0.1
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Partitions model parameters into disjoint groups:
    - 2D+ weight matrices (decayed)
    - 1D biases and normalization parameters (non-decayed)

    Validates that:
    1. Every trainable parameter is assigned to exactly one group.
    2. No parameter is omitted or duplicated.
    """
    decay_params: List[nn.Parameter] = []
    nodecay_params: List[nn.Parameter] = []
    decay_names: Set[str] = set()
    nodecay_names: Set[str] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
            decay_names.add(name)
        else:
            nodecay_params.append(param)
            nodecay_names.add(name)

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


def configure_optimizers_phase3(
    model: nn.Module,
    weight_decay: float = 0.1,
    learning_rate: float = 6e-4,
    betas: Tuple[float, float] = (0.9, 0.95),
    fused: bool = True,
) -> Tuple[torch.optim.Optimizer, Dict]:
    """
    Constructs the Phase 3 AdamW optimizer with verified parameter groups and
    fused kernel support.

    Returns:
        (optimizer, audit_metadata)
    """
    optim_groups, stats = get_parameter_groups_phase3(model, weight_decay=weight_decay)

    can_fuse = fused and is_fused_adamw_supported()
    extra_args = {"fused": True} if can_fuse else {}

    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_args
    )

    audit_info = {
        "is_fused": can_fuse,
        "fused_requested": fused,
        "fused_supported_on_device": is_fused_adamw_supported(),
        "stats": stats,
    }

    return optimizer, audit_info
