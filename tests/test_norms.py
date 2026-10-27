import torch
from src.config import ModelConfig
from src.model.norms import LayerNorm, RMSNorm, build_norm


def test_rmsnorm_forward_and_backward():
    dim = 64
    norm = RMSNorm(dim=dim)
    x = torch.randn(2, 10, dim, requires_grad=True)
    out = norm(x)

    assert out.shape == (2, 10, dim)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert norm.weight.grad is not None


def test_build_norm():
    cfg_ln = ModelConfig(norm_type="layernorm", n_embd=64, n_head=4)
    norm1 = build_norm(cfg_ln)
    assert isinstance(norm1, torch.nn.LayerNorm)

    cfg_rms = ModelConfig(norm_type="rmsnorm", n_embd=64, n_head=4)
    norm2 = build_norm(cfg_rms)
    assert isinstance(norm2, RMSNorm)
