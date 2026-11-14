"""
Phase 7 Day 36 Model Subsystem: Capstone Multi-Model Wrapper (src/model/phase7_day36_model.py)

Unified model wrapper for evaluating, benchmarking, and generating qualitative completions
across any Phase 1-7 checkpoint:
- Wraps BaseGPTModel, Phase4ModernDense, Phase6MoEModel, SFT, LoRA, DPO, and GRPO models
- Exposes structured generate() with KV cache, deterministic temperature/top-k, and nucleus top-p controls
- Implements prompt evaluation and response generation contracts
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import ModelConfig
from src.model.base import BaseGPTModel
from src.model.phase6_model import Phase6MoEModel


class Phase7CapstoneModel(nn.Module):
    """Unified evaluation model wrapper for Day 36 Capstone Showdown."""

    def __init__(self, base_model: nn.Module, model_tag: str = "phase7_capstone"):
        super().__init__()
        self.base_model = base_model
        self.model_tag = model_tag

    @property
    def config(self) -> Any:
        """Exposes base_model config directly if available."""
        return getattr(self.base_model, "config", None)

    @property
    def block_size(self) -> int:
        """Resolves sequence context length limit."""
        cfg = getattr(self.base_model, "config", None)
        return getattr(cfg, "block_size", getattr(self.base_model, "block_size", 1024))

    @property
    def vocab_size(self) -> int:
        """Resolves vocabulary size."""
        cfg = getattr(self.base_model, "config", None)
        return getattr(cfg, "vocab_size", getattr(self.base_model, "vocab_size", 50257))

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Any]] = None,
        start_pos: int = 0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Any]]]]:
        """Forwards call directly to underlying model preserving API return contracts."""
        return self.base_model(idx, targets=targets, kv_caches=kv_caches, start_pos=start_pos)

    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        use_kv_cache: bool = True,
        eos_token_id: Optional[int] = 50256,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Standard LLM generation method forwarding to generate_completion."""
        return self.generate_completion(
            prompt_tokens=idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            use_kv_cache=use_kv_cache,
            eos_token_id=eos_token_id,
            **kwargs,
        )

    @torch.no_grad()
    def generate_completion(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        use_kv_cache: bool = True,
        eos_token_id: Optional[int] = 50256,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Generates autoregressive completion given a prompt tensor of shape (1, T) or (B, T).
        Handles KV-cached generation if supported, with robust fallback decoding loop.
        """
        self.eval()
        was_1d = (prompt_tokens.dim() == 1)
        if was_1d:
            prompt_tokens = prompt_tokens.unsqueeze(0)
        idx = prompt_tokens.clone()

        if hasattr(self.base_model, "generate"):
            try:
                res = self.base_model.generate(
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    use_kv_cache=use_kv_cache,
                    eos_token_id=eos_token_id,
                )
                if was_1d and res.size(0) == 1:
                    res = res.squeeze(0)
                return res
            except Exception:
                pass

        # Fallback manual autoregressive decoding loop
        block_size = self.block_size
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            res = self.base_model(idx_cond)
            logits = res[0] if isinstance(res, (tuple, list)) else res
            logits = logits[:, -1, :]

            if temperature > 0:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = torch.zeros_like(sorted_indices_to_remove).scatter_(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float("Inf")
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)

            idx = torch.cat((idx, idx_next), dim=1)
            if eos_token_id is not None and (idx_next == eos_token_id).all():
                break

        if was_1d and idx.size(0) == 1:
            idx = idx.squeeze(0)
        return idx

    def get_parameter_summary(self) -> Dict[str, Any]:
        """Returns parameter count audit for the wrapped model."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model_tag": self.model_tag,
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": (trainable / max(1, total)) * 100.0,
        }


def build_phase7_capstone_model(
    config: Optional[ModelConfig] = None,
    base_model: Optional[nn.Module] = None,
    model_tag: str = "phase7_capstone",
) -> Phase7CapstoneModel:
    """Factory builder for Phase7CapstoneModel."""
    if base_model is None:
        if config is None:
            raise ValueError("Must provide either base_model or config.")
        base_model = Phase6MoEModel(config)
    return Phase7CapstoneModel(base_model=base_model, model_tag=model_tag)
