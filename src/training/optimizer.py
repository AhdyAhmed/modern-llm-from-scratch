"""
Optimizer Configuration & Parameter Grouping (src/training/optimizer.py)

Separates 2D weight matrices (which undergo weight decay) from 1D biases and
normalization scales (which do not receive weight decay), matching GPT-2/GPT-3 best practices.
"""

from typing import Tuple

import torch
import torch.nn as nn


def configure_optimizers(
    model: nn.Module,
    weight_decay: float = 0.1,
    learning_rate: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.95),
    fused: bool = True,
) -> torch.optim.Optimizer:
    """
    Decouples 2D weight matrices (linear layers, embeddings) from 1D biases and normalizations.
    Applies fused AdamW kernel if supported by current PyTorch and CUDA runtime.
    """
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

    # Any parameter that is 2D or greater gets weight decay
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    # Biases and 1D normalization weights (LayerNorm/RMSNorm scale) do not decay
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    use_fused = fused and torch.cuda.is_available() and hasattr(torch.optim.AdamW, "fused")
    extra_args = {"fused": True} if use_fused else {}

    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_args
    )
    return optimizer
