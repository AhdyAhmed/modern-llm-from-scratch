"""
Causal Attention Gradient Isolation Test (tests/test_causal_leakage.py)

Strictly verifies that future tokens (t > t0) do not leak information into earlier tokens (t <= t0).
If the causal mask is implemented correctly, the gradient of loss(t0) with respect to input(t > t0)
must be IDENTICALLY ZERO.
"""

import torch
from src.config import get_tiny_test_config
from src.model.attention import CausalAttention
from src.model.transformer import GPTModel


def test_causal_attention_gradient_isolation():
    """Verify that in CausalAttention, token t0 does not receive gradients from tokens > t0."""
    cfg = get_tiny_test_config(n_embd=32, n_head=2, block_size=16, use_flash_sdp=False)
    attn = CausalAttention(cfg)

    B, T, C = 1, 8, 32
    x = torch.randn(B, T, C, requires_grad=True)

    out, _ = attn(x)

    # Compute scalar loss strictly from position t0 = 3
    t0 = 3
    loss = out[:, t0, :].sum()
    loss.backward()

    # Past and current positions (0..t0) should have non-zero gradients
    assert not torch.all(x.grad[:, : t0 + 1, :] == 0), "Past tokens should have non-zero gradients"

    # Future positions (t0+1..T-1) must have EXACTLY ZERO gradient
    future_grads = x.grad[:, t0 + 1 :, :]
    max_leakage = future_grads.abs().max().item()
    assert max_leakage == 0.0, f"Future position leakage detected! Max gradient: {max_leakage}"


def test_gpt_model_gradient_isolation():
    """Verify end-to-end causal isolation in full GPTModel (embedding, attention, blocks, residual, norm)."""
    cfg = get_tiny_test_config(
        vocab_size=50,
        n_embd=32,
        n_head=2,
        n_layer=2,
        block_size=16,
        pos_encoding="rope",
        use_flash_sdp=False,
    )
    model = GPTModel(cfg)

    B, T = 1, 8
    idx = torch.randint(0, 50, (B, T))

    # Hook input embeddings
    embeds = model.wte(idx)
    embeds.retain_grad()

    # Manual forward through remaining layers
    x = embeds
    rope_cos_sin = (model.rope_cos, model.rope_sin) if cfg.pos_encoding == "rope" else None
    for block in model.blocks:
        x, _ = block(x, rope_cos_sin=rope_cos_sin)
    x = model.ln_f(x)
    logits = model.lm_head(x)

    t0 = 3
    loss = logits[:, t0, :].sum()
    loss.backward()

    future_embed_grads = embeds.grad[:, t0 + 1 :, :]
    max_leakage = future_embed_grads.abs().max().item()
    assert max_leakage == 0.0, (
        f"End-to-end future leakage detected in GPTModel! Max gradient: {max_leakage}"
    )
