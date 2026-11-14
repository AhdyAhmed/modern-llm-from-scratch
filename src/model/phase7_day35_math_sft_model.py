"""
Phase 7 Day 35a Math Reasoning SFT Model (src/model/phase7_day35_math_sft_model.py)

Builds and initializes the Sparse DeepSeekMoE architecture for Stage 1 Math SFT.
Resolves base checkpoints from Day 32 SFT (`checkpoints/phase7_sft_moe/best/best_model.pt`)
or Phase 6 Base (`checkpoints/phase6_deepseek_moe/best/best_model.pt`).
"""

import copy
import inspect
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn

from configs.base import ModelConfig
from configs.phase7_day35_math_sft import Phase7MathSFTConfig
from src.model.phase6_model import Phase6MoEModel
from src.model.phase7_day35_model import _extract_state_dict, _safe_load_checkpoint


def build_phase7_math_sft_model(
    model_config: ModelConfig,
    sft_config: Optional[Phase7MathSFTConfig] = None,
    base_checkpoint_path: Optional[Union[str, Path]] = None,
) -> nn.Module:
    """
    Instantiates the Sparse DeepSeekMoE model for Stage 1 Math SFT alignment.
    Automatically detects and harmonizes expert intermediate dimensions (e.g. iso-compute 341)
    directly from the base checkpoint state dict to prevent parameter size mismatches.
    """
    cfg = copy.deepcopy(model_config)
    sd = None

    if base_checkpoint_path is not None:
        p = Path(base_checkpoint_path)
        if p.exists():
            print(f"[Model Loader] Initializing Math SFT model from base checkpoint: {p}")
            raw = _safe_load_checkpoint(p, map_location="cpu")
            sd = _extract_state_dict(raw)

            # 1. First inspect saved config if serialized in checkpoint payload
            saved_cfg = (
                raw.get("meta", {}).get("config", raw.get("config", None))
                if isinstance(raw, dict)
                else None
            )
            if isinstance(saved_cfg, ModelConfig):
                cfg = copy.deepcopy(saved_cfg)
            elif isinstance(saved_cfg, dict):
                valid_keys = {k for k in inspect.signature(ModelConfig).parameters.keys()}
                filtered = {k: v for k, v in saved_cfg.items() if k in valid_keys}
                cfg = ModelConfig(**filtered)

            # 2. Crucial: Ground-truth tensor shape verification against checkpoint weights
            if sd is not None:
                for k, v in sd.items():
                    if "shared_experts.0.w_gate.weight" in k or "routed_experts.0.w_gate.weight" in k:
                        ckpt_dim = v.shape[0]  # e.g. 341 (iso-compute) or 576 (unconstrained)
                        if getattr(cfg, "expert_hidden_dim", None) != ckpt_dim:
                            print(f"[Model Loader] Adapting expert_hidden_dim from {getattr(cfg, 'expert_hidden_dim', None)} -> {ckpt_dim} to match base checkpoint weights.")
                            cfg.expert_hidden_dim = ckpt_dim
                            cfg.moe_expert_dim = ckpt_dim
                        break
        else:
            print(f"[Model Loader] Warning: Checkpoint path '{p}' not found. Initializing with default config.")

    # Instantiate model strictly with harmonized architectural dimensions
    model = Phase6MoEModel(cfg)

    if sd is not None:
        model.load_state_dict(sd, strict=False)
        print("[Model Loader] Base weights restored successfully into Math SFT policy.")

    return model


__all__ = ["build_phase7_math_sft_model"]
