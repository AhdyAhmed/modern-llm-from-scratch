"""
Positional Encodings (src/model/positional.py)

Implements:
- `LearnedPositionalEmbedding`: Absolute lookup table (GPT-1, GPT-2, GPT-3)
- `SinusoidalPositionalEmbedding`: Fixed frequency sinusoids (Vaswani et al., 2017)
- `precompute_rope_cos_sin` & `apply_rope`: Rotary Position Embeddings (Su et al., 2021)
- `precompute_ntk_rope_cos_sin`: NTK-Aware RoPE scaling for sequence length extrapolation
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    """Learned absolute positional embedding table (Era 1 / Era 2)."""

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        self.wpe = nn.Embedding(block_size, n_embd)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        return self.wpe(pos)


class SinusoidalPositionalEmbedding(nn.Module):
    """Non-parametric sinusoidal positional embeddings (Vaswani et al., 2017)."""

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        pe = torch.zeros(block_size, n_embd)
        position = torch.arange(0, block_size, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, n_embd, 2).float() * (-math.log(10000.0) / n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        seq_len = x.size(1)
        return self.pe[:, start_pos : start_pos + seq_len, :]


def precompute_rope_cos_sin(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute standard Rotary Position Embedding (RoPE) cos and sin tables.
    Returns shapes: (1, 1, max_seq_len, head_dim)
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, head_dim)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def precompute_ntk_rope_cos_sin(
    head_dim: int,
    max_seq_len: int,
    alpha: float = 2.0,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NTK-Aware RoPE scaling for extending context length without fine-tuning:
    theta_scaled = theta * (alpha ** (head_dim / (head_dim - 2)))
    """
    base_scaled = theta * (alpha ** (head_dim / (head_dim - 2)))
    return precompute_rope_cos_sin(head_dim, max_seq_len, theta=base_scaled, device=device)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dimensions of the input tensor."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies rotary position embeddings to query and key tensors.
    q: (B, H_q, T, D)
    k: (B, H_kv, T, D)
    cos, sin: (1, 1, max_T, D)
    start_pos: current offset in sequence (crucial for KV cached decoding)
    """
    seq_len = q.size(2)
    cos_slice = cos[:, :, start_pos : start_pos + seq_len, :].to(q.dtype)
    sin_slice = sin[:, :, start_pos : start_pos + seq_len, :].to(q.dtype)
    q_rot = (q * cos_slice) + (rotate_half(q) * sin_slice)
    k_rot = (k * cos_slice) + (rotate_half(k) * sin_slice)
    return q_rot, k_rot
