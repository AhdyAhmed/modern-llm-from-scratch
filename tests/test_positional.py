import torch
from src.model.positional import (
    LearnedPositionalEmbedding,
    SinusoidalPositionalEmbedding,
    apply_rope,
    precompute_ntk_rope_cos_sin,
    precompute_rope_cos_sin,
)


def test_learned_and_sinusoidal():
    block_size = 32
    n_embd = 64
    wpe = LearnedPositionalEmbedding(block_size, n_embd)
    pos = torch.arange(10)
    out1 = wpe(pos)
    assert out1.shape == (10, n_embd)

    sin_pe = SinusoidalPositionalEmbedding(block_size, n_embd)
    x = torch.zeros(2, 10, n_embd)
    out2 = sin_pe(x)
    assert out2.shape == (1, 10, n_embd)


def test_rope_precomputation_and_apply():
    head_dim = 16
    max_seq_len = 64
    cos, sin = precompute_rope_cos_sin(head_dim, max_seq_len)
    assert cos.shape == (1, 1, max_seq_len, head_dim)
    assert sin.shape == (1, 1, max_seq_len, head_dim)

    # Apply to q, k
    B, H, T, D = 2, 4, 10, head_dim
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    q_rot, k_rot = apply_rope(q, k, cos, sin, start_pos=0)
    assert q_rot.shape == (B, H, T, D)
    assert k_rot.shape == (B, H, T, D)

    # Offset RoPE (KV cache decode step)
    q_step = torch.randn(B, H, 1, D)
    k_step = torch.randn(B, H, 1, D)
    q_step_rot, k_step_rot = apply_rope(q_step, k_step, cos, sin, start_pos=10)
    assert q_step_rot.shape == (B, H, 1, D)
    assert k_step_rot.shape == (B, H, 1, D)


def test_ntk_rope():
    cos, sin = precompute_ntk_rope_cos_sin(head_dim=16, max_seq_len=64, alpha=2.0)
    assert cos.shape == (1, 1, 64, 16)
