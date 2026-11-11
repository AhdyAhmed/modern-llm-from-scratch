"""
Post-Training INT8 Weight-Only Quantization Engine (src/inference/quantization.py)

Implements:
1. `INT8Linear`: Symmetric per-output-channel INT8 weight-only quantized linear layer.
   - Weights stored as int8 [-128, 127] with float32 per-channel scale factors.
   - Zero-scale clamping protection (clamp to 1e-8).
   - On-the-fly dequantized floating GEMM for numerical precision.
2. `quantize_model_int8`: Non-destructively clones and quantizes target linear projections
   while preserving critical layers (embeddings, norms, lm_head) in high-precision floating point.
3. Memory Footprint Auditing: Exact byte-level compression ratio and storage tracking.
4. Quantized Serialization: Save and load quantized model weights and scale metadata.
"""

import copy
import json
import math
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


class INT8Linear(nn.Module):
    """
    Per-Output-Channel Symmetric INT8 Weight-Only Linear Layer.

    Quantization formula:
        scale = max(|W|, dim=-1) / 127.0  (clamped to >= 1e-8)
        W_q = clamp(round(W / scale), -128, 127).to(torch.int8)

    Dequantization forward:
        W_deq = W_q.to(x.dtype) * scale.unsqueeze(1)
        y = F.linear(x, W_deq, bias)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Preallocated buffers: int8 weights and float32 scale factors
        self.register_buffer(
            "weight_q",
            torch.zeros((out_features, in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scales",
            torch.ones((out_features,), dtype=torch.float32, device=device),
        )

        if bias:
            self.bias = nn.Parameter(
                torch.zeros((out_features,), dtype=dtype or torch.float32, device=device)
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(
        cls,
        float_linear: nn.Linear,
        scale_dtype: torch.dtype = torch.float32,
    ) -> "INT8Linear":
        """Quantizes an existing floating-point nn.Linear into an INT8Linear module."""
        out_features, in_features = float_linear.weight.shape
        has_bias = float_linear.bias is not None
        device = float_linear.weight.device

        int8_layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=has_bias,
            device=device,
        )

        with torch.no_grad():
            w_float = float_linear.weight.detach().float()
            # Symmetric per-output-channel scaling
            max_val = torch.max(torch.abs(w_float), dim=-1).values
            scales = torch.clamp(max_val / 127.0, min=1e-8).to(scale_dtype)

            # Quantize & clamp to signed 8-bit integer range [-128, 127]
            w_scaled = w_float / scales.unsqueeze(1)
            w_q = torch.clamp(torch.round(w_scaled), -128, 127).to(torch.int8)

            int8_layer.weight_q.copy_(w_q)
            int8_layer.scales.copy_(scales)

            if has_bias:
                int8_layer.bias.copy_(float_linear.bias.detach())

        return int8_layer

    def dequantize(self, target_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstructs the dequantized floating-point weight matrix."""
        return self.weight_q.to(target_dtype) * self.scales.unsqueeze(1).to(target_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamic dequantization to match activation dtype
        w_deq = self.dequantize(target_dtype=x.dtype)
        return F.linear(x, w_deq, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, dtype=int8"
        )


def quantize_model_int8(
    model: nn.Module,
    excluded_names: Optional[Set[str]] = None,
    scale_dtype: torch.dtype = torch.float32,
    copy_model: bool = True,
) -> nn.Module:
    """
    Transforms target linear projections in the model into INT8Linear layers.

    Ensures strict non-destructive isolation:
    - Operates on a deep-copied model if copy_model=True.
    - Leaves embeddings, norms, and optionally lm_head untouched.
    """
    if copy_model:
        model = copy.deepcopy(model)

    if excluded_names is None:
        excluded_names = {"wte", "wpe", "lm_head", "ln_1", "ln_2", "ln_f", "q_norm", "k_norm"}

    def _replace_linear_recursive(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            short_name = name

            if isinstance(child, nn.Linear):
                # Check exclusion filters
                if short_name in excluded_names or full_name in excluded_names:
                    continue
                # Replace with INT8Linear
                int8_layer = INT8Linear.from_float(child, scale_dtype=scale_dtype)
                setattr(module, name, int8_layer)
            else:
                _replace_linear_recursive(child, full_name)

    _replace_linear_recursive(model)
    return model


def get_model_quantization_stats(
    float_model: nn.Module,
    quantized_model: nn.Module,
) -> Dict[str, Union[int, float]]:
    """Calculates comprehensive parameter memory footprint and compression ratios."""
    def _count_bytes(m: nn.Module) -> Tuple[int, int]:
        total_bytes = 0
        total_params = 0
        for p in m.parameters():
            total_params += p.numel()
            total_bytes += p.numel() * p.element_size()
        for b in m.buffers():
            total_params += b.numel()
            total_bytes += b.numel() * b.element_size()
        return total_params, total_bytes

    f_params, f_bytes = _count_bytes(float_model)
    q_params, q_bytes = _count_bytes(quantized_model)

    compression_ratio = f_bytes / max(1, q_bytes)
    savings_pct = (1.0 - (q_bytes / max(1, f_bytes))) * 100.0

    return {
        "float_model_params": f_params,
        "float_model_bytes": f_bytes,
        "float_model_mb": round(f_bytes / (1024 * 1024), 2),
        "quantized_model_bytes": q_bytes,
        "quantized_model_mb": round(q_bytes / (1024 * 1024), 2),
        "compression_ratio": round(compression_ratio, 2),
        "memory_savings_pct": round(savings_pct, 2),
    }


def compute_quantization_error(
    float_model: nn.Module,
    quantized_model: nn.Module,
) -> Dict[str, float]:
    """Calculates maximum and mean absolute weight reconstruction error across quantized layers."""
    max_err = 0.0
    sum_err = 0.0
    total_weights = 0

    f_dict = dict(float_model.named_modules())
    for name, q_mod in quantized_model.named_modules():
        if isinstance(q_mod, INT8Linear) and name in f_dict:
            f_mod = f_dict[name]
            w_orig = f_mod.weight.detach().float()
            w_deq = q_mod.dequantize(torch.float32)
            diff = (w_orig - w_deq).abs()

            curr_max = diff.max().item()
            if curr_max > max_err:
                max_err = curr_max
            sum_err += diff.sum().item()
            total_weights += diff.numel()

    mean_err = sum_err / max(1, total_weights)
    return {
        "max_abs_error": max_err,
        "mean_abs_error": mean_err,
    }
