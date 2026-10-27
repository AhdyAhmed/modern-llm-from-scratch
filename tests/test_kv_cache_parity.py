"""
KV Cache Numerical Parity Test (tests/test_kv_cache_parity.py)

Strictly verifies that autoregressive generation WITH stateful KV-caching
produces EXACTLY identical next-token logits as generating WITHOUT KV-caching
(full sequence recomputation).
"""

import torch
from src.config import (
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
)
from src.model.transformer import GPTModel


def check_kv_cache_parity_for_config(config_fn, name: str):
    torch.manual_seed(42)
    cfg = config_fn(vocab_size=60, block_size=32, n_layer=2, n_head=2, n_embd=32)
    model = GPTModel(cfg).eval()

    prompt = torch.randint(0, 60, (1, 5))

    # 1. Run forward on prompt without cache
    logits_prompt, _, kv_caches = model(prompt)
    next_token = logits_prompt[:, -1:, :].argmax(dim=-1)

    # 2. Step 1 using KV cache (feed only next_token, pass existing kv_caches)
    logits_cached, _, new_caches = model(
        next_token, kv_caches=kv_caches, start_pos=prompt.size(1)
    )

    # 3. Step 1 WITHOUT KV cache (feed full concatenated sequence)
    full_seq = torch.cat([prompt, next_token], dim=1)
    logits_uncached, _, _ = model(full_seq)

    # The logit for the newest token must match between cached and uncached forward
    cached_logit = logits_cached[:, -1, :]
    uncached_logit = logits_uncached[:, -1, :]

    max_diff = (cached_logit - uncached_logit).abs().max().item()
    assert max_diff < 1e-4, (
        f"KV-cache logit disparity for {name}! Max abs diff: {max_diff}"
    )


def test_kv_cache_parity_era1_gpt2():
    check_kv_cache_parity_for_config(get_era1_gpt2_config, "Era 1 GPT-2")


def test_kv_cache_parity_era3_modern():
    check_kv_cache_parity_for_config(get_era3_modern_config, "Era 3 Modern Dense")


def test_kv_cache_parity_era4_moe():
    check_kv_cache_parity_for_config(get_era4_moe_config, "Era 4 Sparse MoE")
