"""
Causal Attention Mechanisms (src/model/attention.py)

Implements:
- `CausalAttention`: Unified attention module supporting:
  * Multi-Head Attention (MHA, Vaswani et al., 2017)
  * Grouped-Query Attention (GQA, Ainslie et al., 2023)
  * Multi-Query Attention (MQA, Shazeer, 2019)
  * FlashAttention / SDPA kernel dispatch vs. explicit causal matrix fallback
  * QK-Norm for high-learning-rate stability
  * Rotary Position Embeddings (RoPE)
  * Autoregressive KV Caching for O(1) step generation
- `online_softmax_attention`: Educational pure-PyTorch tiled online-softmax kernel
"""

import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.model.norms import build_norm
from src.model.positional import apply_rope


def online_softmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size_q: int = 64,
    block_size_kv: int = 64,
) -> torch.Tensor:
    """
    Educational reference implementation of IO-aware Tiled Online Softmax Attention
    (FlashAttention concept, Dao et al., 2022).
    Computes exact attention without materializing the full (T x T) attention matrix.
    q: (B, H, T_q, D)
    k: (B, H, T_k, D)
    v: (B, H, T_k, D)
    """
    B, H, T_q, D = q.shape
    T_k = k.shape[2]
    scale = 1.0 / math.sqrt(D)

    out = torch.zeros_like(q)
    # Online stats per query row: running maximum and running sum of exponentials
    m = torch.full((B, H, T_q, 1), -float("inf"), device=q.device, dtype=q.dtype)
    l = torch.zeros((B, H, T_q, 1), device=q.device, dtype=q.dtype)

    num_blocks_q = math.ceil(T_q / block_size_q)
    num_blocks_kv = math.ceil(T_k / block_size_kv)

    for i in range(num_blocks_q):
        q_start = i * block_size_q
        q_end = min(q_start + block_size_q, T_q)
        q_tile = q[:, :, q_start:q_end, :]  # (B, H, Bq, D)
        m_tile = m[:, :, q_start:q_end, :]
        l_tile = l[:, :, q_start:q_end, :]
        out_tile = torch.zeros_like(q_tile)

        for j in range(num_blocks_kv):
            k_start = j * block_size_kv
            k_end = min(k_start + block_size_kv, T_k)

            # Causal check: skip KV blocks strictly ahead of Q block
            if k_start > q_end:
                continue

            k_tile = k[:, :, k_start:k_end, :]  # (B, H, Bkv, D)
            v_tile = v[:, :, k_start:k_end, :]  # (B, H, Bkv, D)

            # Local raw dot-product scores
            s_tile = torch.matmul(q_tile, k_tile.transpose(-2, -1)) * scale  # (B, H, Bq, Bkv)

            # Apply causal mask if on the diagonal
            if k_end > q_start:
                q_indices = torch.arange(q_start, q_end, device=q.device).unsqueeze(1)
                k_indices = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
                mask = q_indices >= k_indices
                s_tile = torch.where(mask, s_tile, torch.tensor(-float("inf"), dtype=s_tile.dtype))

            # Online Softmax update
            m_prev = m_tile
            m_curr = torch.maximum(m_prev, s_tile.max(dim=-1, keepdim=True).values)
            exp_prev = torch.exp(m_prev - m_curr)
            exp_curr = torch.exp(s_tile - m_curr)

            l_curr = exp_prev * l_tile + exp_curr.sum(dim=-1, keepdim=True)

            out_tile = exp_prev * out_tile + torch.matmul(exp_curr, v_tile)
            m_tile = m_curr
            l_tile = l_curr

        out[:, :, q_start:q_end, :] = out_tile / torch.clamp(l_tile, min=1e-6)

    return out


class CausalAttention(nn.Module):
    """
    Unified Causal Attention module supporting MHA, MQA, GQA, RoPE, QK-Norm,
    PyTorch FlashAttention SDPA, and stateful KV Caching.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0

        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.num_queries_per_kv = config.num_queries_per_kv
        self.head_dim = config.head_dim
        self.use_flash_sdp = config.use_flash_sdp
        self.pos_encoding = config.pos_encoding
        self.dropout = config.dropout

        # Projections: Q projects to n_head heads, K and V project to n_kv_head heads
        self.q_proj = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # Optional QK-Norm
        self.q_norm = build_norm(config, self.head_dim) if config.use_qk_norm else None
        self.k_norm = build_norm(config, self.head_dim) if config.use_qk_norm else None

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Fallback explicit causal mask buffer
        if not self.use_flash_sdp:
            self.register_buffer(
                "causal_mask",
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                ),
                persistent=False,
            )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[Any] = None,
        start_pos: int = 0,
        layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        B, T, C = x.size()

        # Project and reshape into heads: (B, H, T, D)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Optional QK-Norm
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Apply Rotary Position Embeddings
        if self.pos_encoding == "rope" and rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q, k = apply_rope(q, k, cos, sin, start_pos=start_pos)

        # Append to KV cache if provided
        if kv_cache is not None:
            if hasattr(kv_cache, "update"):
                # Preallocated contiguous cache (StaticKVCache)
                k, v = kv_cache.update(layer_idx, k, v, start_pos)
                new_kv_cache = kv_cache
            else:
                # Legacy tuple (k_prev, v_prev)
                k_prev, v_prev = kv_cache
                k = torch.cat([k_prev, k], dim=2)
                v = torch.cat([v_prev, v], dim=2)
                new_kv_cache = (k, v)
        else:
            new_kv_cache = (k, v)

        # Broadcast KV heads for GQA / MQA if num_queries_per_kv > 1
        if self.num_queries_per_kv > 1:
            k_expanded = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v_expanded = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        else:
            k_expanded, v_expanded = k, v

        T_k = k.size(2)

        # Attention computation
        if kv_cache is not None and start_pos > 0 and T > 1:
            # Chunked multi-token decode: build non-square offset-aware causal mask
            q_pos = start_pos + torch.arange(T, device=x.device).unsqueeze(1)  # [T, 1]
            k_pos = torch.arange(T_k, device=x.device).unsqueeze(0)            # [1, T_k]
            chunk_mask = (q_pos >= k_pos).unsqueeze(0).unsqueeze(0)           # [1, 1, T, T_k]

            if self.use_flash_sdp:
                y = F.scaled_dot_product_attention(
                    q,
                    k_expanded,
                    v_expanded,
                    attn_mask=chunk_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            else:
                att = (q @ k_expanded.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                att = att.masked_fill(~chunk_mask, float("-inf"))
                att = F.softmax(att, dim=-1)
                att = self.attn_dropout(att)
                y = att @ v_expanded
        elif self.use_flash_sdp:
            # Single-token decode attends to all available keys (is_causal=False)
            # Prefill (start_pos == 0, T > 1) uses causal mask
            is_causal = (kv_cache is None or start_pos == 0) and T > 1
            y = F.scaled_dot_product_attention(
                q,
                k_expanded,
                v_expanded,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
            )
        else:
            att = (q @ k_expanded.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if kv_cache is None or start_pos == 0:
                att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v_expanded

        # Reassemble output
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, new_kv_cache
