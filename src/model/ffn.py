"""
Feed-Forward Networks & Sparse Mixture-of-Experts (src/model/ffn.py)

Implements:
- `GELUMLP`: Era 1 & 2 standard 2-layer GELU Feed-Forward Network ($4d$ hidden dim)
- `SwiGLUFFN`: Era 3 & 4 gated SwiGLU Feed-Forward Network ($\approx \frac{8}{3}d$ hidden dim)
- `SparseMoEFFN`: Era 4 DeepSeekMoE-style Sparse MoE with shared + routed SwiGLU experts
  and auxiliary-loss-free dynamic router bias updates
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


class GELUMLP(nn.Module):
    """
    Era 1 & Era 2 Standard 2-Layer GELU Feed-Forward Network.
    Maps d -> 4d -> d with approximate tanh GELU activation.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class SwiGLUFFN(nn.Module):
    """
    Era 3 & Era 4 Gated SwiGLU Feed-Forward Network (Shazeer, 2020).
    Computes: down(silu(gate(x)) * up(x)).
    Intermediate dimension scaled to ~8/3 d, rounded to multiple of 64 for Tensor Core alignment.
    """

    def __init__(self, config: ModelConfig, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim is None:
            raw_dim = int(2 * (4 * config.n_embd) / 3)
            hidden_dim = 64 * ((raw_dim + 63) // 64)
        self.hidden_dim = hidden_dim
        self.w_gate = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SparseMoEFFN(nn.Module):
    """
    Era 4 DeepSeekMoE-Style Sparse Mixture-of-Experts.

    Features:
    - Shared Experts: always-active SwiGLU experts capturing domain-invariant representations
    - Routed Experts: fine-grained SwiGLU experts selected via Top-K gating
    - Auxiliary-Loss-Free Dynamic Router Bias: maintains running moving average of expert usage
      and adjusts router bias b_i without computing auxiliary loss or distorting language
      modeling task gradients (DeepSeek-V3 style)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_routed = config.num_routed_experts
        self.top_k = config.num_experts_per_tok
        self.bias_update_rate = config.router_bias_update_rate
        expert_hidden = max(64, int(config.n_embd * 1.5))

        self.shared_experts = nn.ModuleList(
            [SwiGLUFFN(config, hidden_dim=expert_hidden) for _ in range(config.num_shared_experts)]
        )
        self.routed_experts = nn.ModuleList(
            [SwiGLUFFN(config, hidden_dim=expert_hidden) for _ in range(self.num_routed)]
        )
        self.router = nn.Linear(config.n_embd, self.num_routed, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.num_routed))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.view(-1, C)

        # 1. Compute shared experts output
        shared_out = sum(exp(x_flat) for exp in self.shared_experts)

        # 2. Router logits and raw probabilities
        logits = self.router(x_flat)
        scores = torch.sigmoid(logits)

        # 3. Top-K selection using dynamic non-gradient bias term
        biased_scores = scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)

        # 4. Gating weights use unbiased scores so gradients are clean
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)

        # 5. Online dynamic bias update (auxiliary-loss-free balancing)
        if self.training and self.bias_update_rate > 0:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.view(-1), minlength=self.num_routed).float()
                avg_count = counts.mean()
                self.expert_bias += self.bias_update_rate * torch.sign(avg_count - counts)

        # 6. Dispatch and combine routed experts
        routed_out = torch.zeros_like(x_flat)
        for k_pos in range(self.top_k):
            exp_ids = topk_idx[:, k_pos]
            weights = topk_weights[:, k_pos].unsqueeze(-1)
            for e_idx, expert in enumerate(self.routed_experts):
                mask = exp_ids == e_idx
                if mask.any():
                    routed_out[mask] += weights[mask] * expert(x_flat[mask])

        return (shared_out + routed_out).view(B, T, C)
