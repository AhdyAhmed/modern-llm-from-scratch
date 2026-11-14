"""
Phase 7 Day 33 Model: LoRA Parameter-Efficient Alignment Model (src/model/phase7_day33_model.py)

Phase-specific extensions for Phase 7 Day 33 LoRA:
- Integrates Low-Rank Adaptation (LoRA) into Sparse DeepSeekMoE architecture
- Keeps base parameters strictly frozen with zero gradient updates
- Injects low-rank adapters W = W0 + (alpha/r) * B @ A into target attention/MoE modules
- Zero initial logit divergence guaranteed by zero-initialized B matrix
- Fast inference deployment via in-place weight merging and unmerging
- Lightweight adapter state-dict persistence (< 2 MB)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from configs.base import ModelConfig
from configs.phase7_day33_lora import Phase7LoRAConfig
from src.model.phase6_model import Phase6MoEModel


class Phase7LoRAModel(Phase6MoEModel):
    """
    Phase 7 Day 33 Parameter-Efficient Fine-Tuning Model.
    Wraps Phase6MoEModel with frozen base weights and trainable low-rank adapters.
    """

    def __init__(
        self,
        config: ModelConfig,
        lora_config: Optional[Phase7LoRAConfig] = None,
    ):
        super().__init__(config)
        self.lora_config = lora_config or Phase7LoRAConfig()
        self.lora_stats: Dict[str, Any] = {}
        
        # Apply LoRA adaptation
        self.apply_lora(self.lora_config)

    def apply_lora(self, lora_config: Phase7LoRAConfig):
        """Applies LoRA transformation across target modules and freezes base weights."""
        from src.alignment.lora import apply_lora_to_model
        self.lora_config = lora_config
        _, self.lora_stats = apply_lora_to_model(self, lora_config)

    def forward_sft(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for instruction tuning with prompt loss masking:
        returns (logits, masked_assistant_loss).
        """
        logits, loss, _ = self.forward(input_ids, targets=labels)
        return logits, loss

    def merge_lora(self) -> int:
        """Merges LoRA weights into base linear layers for zero-overhead inference."""
        from src.alignment.lora import merge_lora_weights
        return merge_lora_weights(self)

    def unmerge_lora(self) -> int:
        """Unmerges LoRA weights from base linear layers, restoring original W0."""
        from src.alignment.lora import unmerge_lora_weights
        return unmerge_lora_weights(self)

    def get_trainable_param_stats(self) -> Dict[str, Any]:
        """Audits trainable vs frozen parameter fractions."""
        from src.alignment.lora import count_trainable_parameters
        return count_trainable_parameters(self)

    def save_adapter(
        self,
        save_path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Saves adapter-only weights checkpoint (< 2 MB)."""
        from src.alignment.lora import save_lora_adapter
        return save_lora_adapter(self, save_path, self.lora_config, metadata)

    def load_adapter(
        self,
        adapter_path: Union[str, Path],
        strict: bool = True,
    ) -> Dict[str, Any]:
        """Loads adapter-only weights into model."""
        from src.alignment.lora import load_lora_adapter
        _, info = load_lora_adapter(self, adapter_path, strict=strict)
        return info


def build_phase7_lora_model(
    model_config: ModelConfig,
    lora_config: Optional[Phase7LoRAConfig] = None,
    base_checkpoint_path: Optional[Union[str, Path]] = None,
) -> Phase7LoRAModel:
    """
    Factory to construct Phase7LoRAModel, optionally loading pre-trained base weights
    before applying LoRA adapters.
    """
    lora_cfg = lora_config or Phase7LoRAConfig()
    
    # Instantiate base architecture
    model = Phase7LoRAModel(model_config, lora_config=lora_cfg)
    
    if base_checkpoint_path is not None:
        base_path = Path(base_checkpoint_path)
        if base_path.exists():
            ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict, strict=False)
            model.apply_lora(lora_cfg)

    return model
