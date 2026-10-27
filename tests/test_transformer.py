import torch
from src.config import (
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)
from src.model.transformer import GPTBlock, GPTModel


def test_gpt_block_pre_and_post_ln():
    cfg_pre = get_tiny_test_config(norm_pos="pre")
    block_pre = GPTBlock(cfg_pre)
    x = torch.randn(2, 8, cfg_pre.n_embd)
    out_pre, _ = block_pre(x)
    assert out_pre.shape == (2, 8, cfg_pre.n_embd)

    cfg_post = get_tiny_test_config(norm_pos="post")
    block_post = GPTBlock(cfg_post)
    out_post, _ = block_post(x)
    assert out_post.shape == (2, 8, cfg_post.n_embd)


def test_gpt_model_forward_backward_all_eras():
    configs = [
        ("Era 1 GPT-2", get_era1_gpt2_config(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_embd=64)),
        ("Era 3 Modern Dense", get_era3_modern_config(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=64)),
        ("Era 4 Sparse MoE", get_era4_moe_config(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=64, num_routed_experts=4)),
    ]

    for name, cfg in configs:
        model = GPTModel(cfg)
        x = torch.randint(0, 100, (2, 16))
        y = torch.randint(0, 100, (2, 16))
        logits, loss, caches = model(x, y)

        assert logits.shape == (2, 16, 100), f"Failed for {name}"
        assert loss is not None, f"Loss is None for {name}"
        assert len(caches) == cfg.n_layer

        loss.backward()

        # Test generation with KV cache and Top-P nucleus sampling
        prompt = x[:1, :4]
        gen = model.generate(prompt, max_new_tokens=4, top_k=20, top_p=0.9, use_kv_cache=True)
        assert gen.shape == (1, 8), f"Generation shape mismatch for {name}"
