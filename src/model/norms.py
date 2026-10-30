"""
Normalization Layers (src/model/norms.py)

Implements:
- `RMSNorm`: Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)
- `LayerNorm`: Standard layer normalization with optional mean centering and bias
- `build_norm`: Factory function resolving norm layer based on `ModelConfig`
"""

from typing import Optional

import torch
import torch.nn as nn

from src.config import ModelConfig


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Normalizes activations strictly by their root-mean-square without mean-centering
    or bias offset, reducing memory reduction overhead while maintaining or improving
    training stability. Computes in float32 for high numerical accuracy.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (self.weight * x_normed).to(input_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"


class LayerNorm(nn.Module):
    """Standard Layer Normalization with optional learnable bias (GPT-1 / GPT-2 style)."""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = False):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=eps, elementwise_affine=True)
        if not bias and self.ln.bias is not None:
            # Drop bias parameter if requested for modern architectures
            self.ln.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


def build_norm(config: ModelConfig, dim: Optional[int] = None) -> nn.Module:
    """Builds normalization module according to ModelConfig specifications."""
    d = dim or config.n_embd
    if config.norm_type == "rmsnorm":
        return RMSNorm(d)
    return nn.LayerNorm(d, bias=config.bias)
