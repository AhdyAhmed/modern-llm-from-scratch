"""
Learning Rate Schedulers (src/training/scheduler.py)

Implements:
- `get_cosine_lr`: Linear warmup followed by Cosine Annealing decay function
- `CosineWarmupScheduler`: Stateful learning rate scheduler wrapper
"""

import math
from typing import Optional


def get_cosine_lr(
    it: int,
    warmup_iters: int,
    lr_decay_iters: int,
    max_lr: float,
    min_lr: Optional[float] = None,
) -> float:
    """
    Computes learning rate with linear warmup and cosine decay.
    1. Linear warmup: lr increases linearly from 0 to max_lr for it < warmup_iters.
    2. Cosine decay: lr decays smoothly towards min_lr for warmup_iters <= it <= lr_decay_iters.
    3. Beyond lr_decay_iters: lr stays flat at min_lr.
    """
    if min_lr is None:
        min_lr = max_lr * 0.1

    # 1. Linear warmup
    if it < warmup_iters:
        return max_lr * (it + 1) / max(1, warmup_iters)

    # 2. Minimum LR floor
    if it > lr_decay_iters:
        return min_lr

    # 3. Cosine decay in between
    decay_ratio = (it - warmup_iters) / max(1, (lr_decay_iters - warmup_iters))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


class CosineWarmupScheduler:
    """Stateful wrapper for linear warmup and cosine annealing learning rate scheduling."""

    def __init__(
        self,
        optimizer,
        warmup_iters: int,
        lr_decay_iters: int,
        max_lr: float,
        min_lr: Optional[float] = None,
    ):
        self.optimizer = optimizer
        self.warmup_iters = warmup_iters
        self.lr_decay_iters = lr_decay_iters
        self.max_lr = max_lr
        self.min_lr = min_lr if min_lr is not None else max_lr * 0.1
        self.current_step = 0

    def step(self, step: Optional[int] = None) -> float:
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1

        lr = get_cosine_lr(
            self.current_step,
            self.warmup_iters,
            self.lr_decay_iters,
            self.max_lr,
            self.min_lr,
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr
