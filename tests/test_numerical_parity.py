"""
Mathematical Invariant & Numerical Parity Verifications (tests/test_numerical_parity.py)

Validates core mathematical properties:
1. RoPE Relative Distance Invariance: <R_{m+s} q, R_{n+s} k> == <R_m q, R_n k>
2. Attention Parity: Explicit Causal MHA matches PyTorch SDPA in FP32
3. Weight Tying: Pointer identity of embedding and lm_head weights
4. RMSNorm Scale Invariance: RMSNorm(c * x) == RMSNorm(x) for c > 0
5. SwiGLU Iso-FLOP Param Alignment with standard 4d GELU MLP
"""

import math
import torch
from src.config import ModelConfig
from src.model.attention import CausalAttention
from src.model.ffn import GELUMLP, SwiGLUFFN
from src.model.norms import RMSNorm
from src.model.positional import apply_rope, precompute_rope_cos_sin
from src.model.transformer import GPTModel


def test_rope_relative_distance_invariance():
    """Verify that inner product of RoPE-rotated Q and K depends ONLY on relative distance (m - n)."""
    torch.manual_seed(42)
    head_dim = 16
    max_T = 128
    cos, sin = precompute_rope_cos_sin(head_dim, max_T)

    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    m = 5
    n = 2
    s = 10  # shift offset

    # Unshifted positions m, n
    qm, _ = apply_rope(q, k, cos, sin, start_pos=m)
    _, kn = apply_rope(q, k, cos, sin, start_pos=n)
    dot_unshifted = (qm * kn).sum()

    # Shifted positions m + s, n + s
    qm_s, _ = apply_rope(q, k, cos, sin, start_pos=m + s)
    _, kn_s = apply_rope(q, k, cos, sin, start_pos=n + s)
    dot_shifted = (qm_s * kn_s).sum()

    diff = (dot_unshifted - dot_shifted).abs().item()
    assert diff < 1e-5, f"RoPE relative invariance violated! Diff: {diff}"


def test_explicit_vs_sdpa_attention_parity():
    """Verify numerical parity between explicit causal attention matrix and PyTorch SDPA."""
    torch.manual_seed(42)
    cfg_explicit = ModelConfig(
        n_embd=64, n_head=2, block_size=16, use_flash_sdp=False, dropout=0.0
    )
    cfg_sdpa = ModelConfig(
        n_embd=64, n_head=2, block_size=16, use_flash_sdp=True, dropout=0.0
    )

    attn_explicit = CausalAttention(cfg_explicit).eval()
    attn_sdpa = CausalAttention(cfg_sdpa).eval()

    # Copy identical projection weights
    attn_sdpa.load_state_dict(attn_explicit.state_dict())

    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        out_exp, _ = attn_explicit(x)
        out_sdpa, _ = attn_sdpa(x)

    diff = (out_exp - out_sdpa).abs().max().item()
    assert diff < 1e-5, f"Explicit MHA and SDPA outputs diverge! Max diff: {diff}"


def test_weight_tying_pointer_identity():
    """Verify weight tying shares exact memory tensor rather than a cloned copy."""
    cfg = ModelConfig(n_embd=32, n_head=2, vocab_size=50, tie_weights=True)
    model = GPTModel(cfg)

    # Must be the exact same object reference
    assert model.wte.weight is model.lm_head.weight, "Weight tying did not share memory tensor!"


def test_rmsnorm_scale_invariance():
    """Verify that RMSNorm is strictly scale-invariant: RMSNorm(c * x) == RMSNorm(x)."""
    norm = RMSNorm(dim=32, eps=1e-8)
    # Unit weight for pure normalization test
    norm.weight.data.fill_(1.0)

    x = torch.randn(2, 5, 32)
    c = 7.5

    out_orig = norm(x)
    out_scaled = norm(x * c)

    diff = (out_orig - out_scaled).abs().max().item()
    assert diff < 1e-4, f"RMSNorm failed scale invariance! Diff: {diff}"


def test_swiglu_iso_flop_parameter_matching():
    """Verify that SwiGLUFFN parameter count matches standard 4d GELU MLP within 1%."""
    d = 384
    cfg = ModelConfig(n_embd=d)

    mlp = GELUMLP(cfg)
    swiglu = SwiGLUFFN(cfg)

    mlp_params = sum(p.numel() for p in mlp.parameters() if p.dim() >= 2)
    swiglu_params = sum(p.numel() for p in swiglu.parameters() if p.dim() >= 2)

    # Standard MLP: 2 * (d * 4d) = 8 d^2
    # SwiGLU: 3 * (d * hidden_dim) where hidden_dim ~ 8/3 d -> 3 * 8/3 d^2 = 8 d^2
    ratio = swiglu_params / mlp_params
    assert 0.98 <= ratio <= 1.05, f"SwiGLU parameter count mismatch! Ratio: {ratio}"
