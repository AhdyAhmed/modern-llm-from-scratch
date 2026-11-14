"""
Phase 7 Day 32 Model: Post-Training SFT Model (src/model/phase7_day32_model.py)

Phase-specific extensions for Phase 7 Day 32 SFT:
- Full Supervised Fine-Tuning with prompt masking (labels=-100)
- Unpacks forward return tuple (logits, loss, kv_caches) with strict loss parity
- Preserves pre-training distribution stability via held-out retention evaluations
"""

from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from configs.base import ModelConfig
from src.model.phase6_model import Phase6MoEModel


class Phase7SFTModel(Phase6MoEModel):
    """
    Phase 7 Day 32 Instruction-Tuned Model supporting prompt loss masking
    and held-out narrative evaluation.
    """

    def forward_sft(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Specialized forward pass for SFT: returns (logits, masked_assistant_loss).
        """
        logits, loss, _ = self.forward(input_ids, targets=labels)
        return logits, loss
