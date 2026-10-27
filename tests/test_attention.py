import torch
from src.config import ModelConfig
from src.model.attention import CausalAttention, online_softmax_attention
from src.model.positional import precompute_rope_cos_sin


def test_causal_attention_shapes_and_gqa():
    # GQA: 4 query heads, 2 KV heads
    cfg = ModelConfig(
        n_embd=64,
        n_head=4,
        n_kv_head=2,
        block_size=32,
        use_flash_sdp=False,
    )
    attn = CausalAttention(cfg)
    x = torch.randn(2, 8, 64)
    out, cache = attn(x)
    assert out.shape == (2, 8, 64)
    assert cache[0].shape == (2, 2, 8, 16)  # K cache: (B, H_kv, T, D)


def test_causal_attention_kv_caching():
    cfg = ModelConfig(
        n_embd=64,
        n_head=2,
        n_kv_head=2,
        block_size=32,
        pos_encoding="rope",
        use_flash_sdp=True,
    )
    attn = CausalAttention(cfg)
    cos, sin = precompute_rope_cos_sin(cfg.head_dim, 64)

    # Prefill 5 tokens
    x_prefill = torch.randn(1, 5, 64)
    out_prefill, cache = attn(x_prefill, rope_cos_sin=(cos, sin), start_pos=0)
    assert out_prefill.shape == (1, 5, 64)
    assert cache[0].shape == (1, 2, 5, 32)

    # Decode 1 token
    x_step = torch.randn(1, 1, 64)
    out_step, new_cache = attn(x_step, rope_cos_sin=(cos, sin), kv_cache=cache, start_pos=5)
    assert out_step.shape == (1, 1, 64)
    assert new_cache[0].shape == (1, 2, 6, 32)


def test_online_softmax_attention_numerical_stability():
    B, H, T, D = 1, 2, 8, 16
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    out = online_softmax_attention(q, k, v, block_size_q=4, block_size_kv=4)
    assert out.shape == (B, H, T, D)
    assert not torch.isnan(out).any()
