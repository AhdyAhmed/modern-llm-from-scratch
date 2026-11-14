"""
Phase 7 Day 33: Low-Rank Adaptation (LoRA) Subsystem (src/alignment/lora.py)

Mathematical Foundation (Hu et al., 2021):
Given a frozen pre-trained weight matrix W0 in R^(d_out x d_in), LoRA decomposes
the weight update into two low-rank matrices:
    W_effective = W0 + Delta W = W0 + (alpha / r) * B @ A
where:
    A in R^(r x d_in) is initialized with Kaiming uniform N(0, sigma^2)
    B in R^(d_out x r) is initialized strictly with ZEROS (Delta W = 0 at step 0)
    alpha is a constant scaling hyperparameter (scaling = alpha / r)
    r << min(d_in, d_out) is the intrinsic rank constraint (e.g. 4, 8, 16)

Guarantees:
1. Exact Initial Logit Parity: Because B = 0 at initialization, Delta W = 0,
   ensuring the model with LoRA produces bitwise/mathematically identical output to base model.
2. Adapter-Only Gradient Isolation: Base weights remain strictly frozen (requires_grad = False).
   Only adapter matrices A and B receive backward gradients.
3. Parameter Efficiency: Adapting attention projections (q_proj, v_proj) yields < 0.5% trainable parameters.
4. Merge/Unmerge Parity & Double-Merge Protection: Supports zero-overhead inference merging
   with explicit state tracking and unmerge recovery.
5. Lightweight Adapter Checkpointing: Saves only adapter parameters (< 2 MB) with base model provenance.
"""

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.phase7_day33_lora import Phase7LoRAConfig


class LoRALinear(nn.Module):
    """
    LoRA-augmented Linear layer replacing or wrapping nn.Linear.
    
    Freezes original base weight W0 and learns low-rank decomposition:
        h = x @ W0^T + (alpha / r) * (dropout(x) @ A^T) @ B^T + bias
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = (lora_alpha / r) if r > 0 else 1.0
        self.is_merged = False

        # Frozen base pre-trained parameters
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, device=device, dtype=dtype),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

        # Trainable LoRA adapter parameters
        if r > 0:
            self.lora_A = nn.Parameter(
                torch.empty(r, in_features, device=device, dtype=dtype),
                requires_grad=True,
            )
            self.lora_B = nn.Parameter(
                torch.empty(out_features, r, device=device, dtype=dtype),
                requires_grad=True,
            )
            self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
            self.reset_lora_parameters()
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.lora_dropout = nn.Identity()

    def reset_lora_parameters(self):
        """
        Initializes LoRA matrices:
        - A: Kaiming uniform (standard variance initialization)
        - B: strictly ZEROS (ensures Delta W = 0 initially)
        """
        if self.r > 0 and hasattr(self, "lora_A") and self.lora_A is not None:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ) -> "LoRALinear":
        """
        Constructs a LoRALinear from an existing nn.Linear module,
        copying its pre-trained weights and freezing them.
        """
        has_bias = linear.bias is not None
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=has_bias,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        layer.weight.data.copy_(linear.weight.data)
        layer.weight.requires_grad = False
        if has_bias:
            layer.bias.data.copy_(linear.bias.data)
            layer.bias.requires_grad = False
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward computation with low-rank adaptation.
        If merged, performs single standard linear pass with zero adapter overhead.
        """
        if self.is_merged or self.r == 0:
            return F.linear(x, self.weight, self.bias)

        # 1. Base forward with frozen weights
        base_out = F.linear(x, self.weight, self.bias)

        # 2. LoRA delta forward: (dropout(x) @ A^T) @ B^T * scaling
        dropout_x = self.lora_dropout(x)
        # F.linear(x, lora_A) computes dropout_x @ lora_A^T -> shape (..., r)
        h_lora = F.linear(dropout_x, self.lora_A)
        # F.linear(h_lora, lora_B) computes h_lora @ lora_B^T -> shape (..., out_features)
        lora_delta = F.linear(h_lora, self.lora_B) * self.scaling

        return base_out + lora_delta

    def merge(self):
        """
        Merges LoRA weights into base weights for zero-overhead deployment:
            W0 <- W0 + (alpha / r) * B @ A
        Raises RuntimeError if already merged.
        """
        if self.is_merged:
            raise RuntimeError("LoRA weights are already merged. Cannot call merge() multiple times.")
        if self.r > 0:
            # (out_features, r) @ (r, in_features) -> (out_features, in_features)
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data.add_(delta_w)
            self.is_merged = True

    def unmerge(self):
        """
        Unmerges LoRA weights from base weights, restoring original W0:
            W0 <- W0 - (alpha / r) * B @ A
        Raises RuntimeError if not merged.
        """
        if not self.is_merged:
            raise RuntimeError("LoRA weights are not merged. Cannot call unmerge() on an unmerged layer.")
        if self.r > 0:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data.sub_(delta_w)
            self.is_merged = False

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, lora_alpha={self.lora_alpha}, scaling={self.scaling:.4f}, "
            f"merged={self.is_merged}"
        )


def count_trainable_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    Computes total parameters, trainable parameters, and trainable percentage.
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    pct = (trainable_params / total_params * 100.0) if total_params > 0 else 0.0
    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "percent_trainable": pct,
    }


def apply_lora_to_model(
    model: nn.Module,
    config: Phase7LoRAConfig,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Applies LoRA to the target modules of an existing model:
    1. Freezes all existing parameters in model (requires_grad = False).
    2. Replaces nn.Linear modules matching target_modules with LoRALinear.
    3. Leaves only LoRA matrices (lora_A, lora_B) trainable.
    4. Audits and returns parameter counts and adapted layer names.
    """
    target_set = set(config.target_modules)
    adapted_layers = []

    # Step 1: Freeze all existing parameters
    for p in model.parameters():
        p.requires_grad = False

    # Step 2: Recursively replace target linear layers
    def _replace_layers(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            
            # Check if this child's name matches any target module
            matches = any(t == name or full_name.endswith(f".{t}") or t in full_name for t in target_set)
            
            if isinstance(child, nn.Linear) and matches:
                lora_layer = LoRALinear.from_linear(
                    child,
                    r=config.r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                )
                setattr(parent, name, lora_layer)
                adapted_layers.append(full_name)
            else:
                _replace_layers(child, full_name)

    _replace_layers(model)

    param_stats = count_trainable_parameters(model)
    stats = {
        "adapted_layers": adapted_layers,
        "num_adapted_layers": len(adapted_layers),
        "rank": config.r,
        "alpha": config.lora_alpha,
        **param_stats,
    }
    return model, stats


def merge_lora_weights(model: nn.Module):
    """Merges all LoRALinear layers across the model."""
    merged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            merged_count += 1
    return merged_count


def unmerge_lora_weights(model: nn.Module):
    """Unmerges all LoRALinear layers across the model."""
    unmerged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
            unmerged_count += 1
    return unmerged_count


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Extracts strictly the LoRA adapter parameters from a model.
    Only includes keys matching 'lora_A' and 'lora_B'.
    """
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def save_lora_adapter(
    model: nn.Module,
    save_path: Union[str, Path],
    config: Phase7LoRAConfig,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Saves a lightweight adapter checkpoint (< 2 MB) containing:
    - Adapter weights (lora_A, lora_B)
    - LoRA configuration
    - Metadata and provenance (base model phase, training steps, loss)
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    adapter_state = get_lora_state_dict(model)
    payload = {
        "adapter_state_dict": adapter_state,
        "lora_config": config.to_dict() if hasattr(config, "to_dict") else asdict(config),
        "metadata": metadata or {},
        "base_phase_tag": config.base_phase_tag,
        "num_adapter_params": sum(p.numel() for p in adapter_state.values()),
    }
    torch.save(payload, save_path)
    return save_path


def load_lora_adapter(
    model: nn.Module,
    adapter_path: Union[str, Path],
    strict: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Loads adapter weights from disk into model.
    If model has not yet had LoRA applied, applies it using the saved configuration.
    """
    adapter_path = Path(adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter checkpoint not found at: {adapter_path}")

    checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=False)
    adapter_state = checkpoint["adapter_state_dict"]
    config_dict = checkpoint.get("lora_config", {})

    # Check if LoRA layers exist in model
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        # Reconstruct LoRAConfig and apply
        lora_cfg = Phase7LoRAConfig(
            r=config_dict.get("r", 8),
            lora_alpha=config_dict.get("lora_alpha", 16.0),
            lora_dropout=config_dict.get("lora_dropout", 0.0),
            target_modules=config_dict.get("target_modules", ["q_proj", "v_proj"]),
            base_phase_tag=checkpoint.get("base_phase_tag", "phase6_deepseek_moe"),
        )
        model, _ = apply_lora_to_model(model, lora_cfg)

    # Load adapter parameters
    model_state = model.state_dict()
    loaded_keys = []
    for k, v in adapter_state.items():
        if k in model_state:
            model_state[k].copy_(v)
            loaded_keys.append(k)
        elif strict:
            raise KeyError(f"Key {k} from adapter checkpoint not found in target model.")

    return model, {
        "loaded_keys": len(loaded_keys),
        "metadata": checkpoint.get("metadata", {}),
        "lora_config": config_dict,
    }
