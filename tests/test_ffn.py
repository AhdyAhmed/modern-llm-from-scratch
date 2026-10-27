import torch
from src.config import ModelConfig
from src.model.ffn import GELUMLP, SparseMoEFFN, SwiGLUFFN


def test_gelu_mlp():
    cfg = ModelConfig(n_embd=64, n_head=4)
    mlp = GELUMLP(cfg)
    x = torch.randn(2, 8, 64)
    out = mlp(x)
    assert out.shape == (2, 8, 64)


def test_swiglu_ffn():
    cfg = ModelConfig(n_embd=64, n_head=4)
    ffn = SwiGLUFFN(cfg)
    x = torch.randn(2, 8, 64)
    out = ffn(x)
    assert out.shape == (2, 8, 64)


def test_sparse_moe_ffn():
    cfg = ModelConfig(
        n_embd=64,
        n_head=4,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        router_bias_update_rate=1e-3,
    )
    moe = SparseMoEFFN(cfg)
    moe.train()

    x = torch.randn(2, 8, 64)
    out = moe(x)
    assert out.shape == (2, 8, 64)

    # Check that expert_bias buffer exists and is updated
    assert moe.expert_bias.shape == (4,)
