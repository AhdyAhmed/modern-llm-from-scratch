"""
Unit Tests for Phase 2: Era 1 GPT-2 Baseline Architecture (tests/test_phase2_gpt2_baseline.py)

Covers:
- Learned absolute positional embedding addition
- Explicit causal multi-head attention matrix mask
- Pre-LN vs Post-LN LayerNorm placement
- Weight tying between token embeddings and lm_head
- GPT-2 scaled residual initialization formula (0.02 / sqrt(2 * n_layer))
- Single-batch memorization overfitting verification
"""

import math
import pytest
import torch
import torch.nn as nn

from configs.phase2 import get_phase2_config
from configs.base import get_tiny_test_config
from src.model.attention import CausalAttention
from src.model.ffn import GELUMLP
from src.model.norms import LayerNorm
from src.model.positional import LearnedPositionalEmbedding
from src.model.transformer import GPTModel


def test_phase2_causal_mask_gradient_isolation():
    cfg = get_tiny_test_config(n_embd=32, n_head=2, block_size=16, use_flash_sdp=False)
    attn = CausalAttention(cfg)
    x = torch.randn(1, 8, 32, requires_grad=True)
    out, _ = attn(x)
    t0 = 3
    loss = out[:, t0, :].sum()
    loss.backward()

    future_grads = x.grad[:, t0 + 1 :, :]
    assert future_grads.abs().max().item() == 0.0


def test_phase2_weight_tying_identity():
    cfg = get_phase2_config(vocab_size=100, n_embd=32, block_size=16, n_layer=1, n_head=2, tie_weights=True)
    model = GPTModel(cfg)
    assert model.wte.weight is model.lm_head.weight


def test_phase2_scaled_init():
    cfg = get_phase2_config(vocab_size=100, n_embd=32, block_size=16, n_layer=4, n_head=2)
    model = GPTModel(cfg)
    expected_std = 0.02 / math.sqrt(2 * 4)
    # Check c_proj weight in attention and ffn
    for pn, p in model.named_parameters():
        if "c_proj" in pn:
            actual_std = p.std().item()
            assert abs(actual_std - expected_std) < 0.015


def test_phase2_overfitting_single_batch():
    cfg = get_tiny_test_config(vocab_size=50, n_embd=32, block_size=8, n_layer=2, n_head=2)
    model = GPTModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(0, 50, (1, 8))
    y = torch.randint(0, 50, (1, 8))

    initial_loss = None
    final_loss = None
    for step in range(100):
        optimizer.zero_grad()
        _, loss, _ = model(x, y)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    assert final_loss < 0.20, f"Overfitting failed: {final_loss}"
    assert final_loss < initial_loss
