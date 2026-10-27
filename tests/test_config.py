import pytest
from src.config import (
    ModelConfig,
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)


def test_model_config_defaults():
    cfg = ModelConfig()
    assert cfg.vocab_size == 50304
    assert cfg.block_size == 512
    assert cfg.n_layer == 6
    assert cfg.n_head == 6
    assert cfg.n_kv_head == 6  # Auto-defaulted to n_head
    assert cfg.head_dim == 384 // 6
    assert cfg.num_queries_per_kv == 1


def test_model_config_auto_n_kv_head():
    # If user specifies n_head=4 without n_kv_head, it should default cleanly to 4
    cfg = ModelConfig(n_embd=64, n_head=4)
    assert cfg.n_kv_head == 4
    assert cfg.head_dim == 16
    assert cfg.num_queries_per_kv == 1


def test_model_config_assertions():
    with pytest.raises(AssertionError):
        # n_embd not divisible by n_head
        ModelConfig(n_embd=65, n_head=4)

    with pytest.raises(AssertionError):
        # n_head not divisible by n_kv_head
        ModelConfig(n_embd=64, n_head=4, n_kv_head=3)

    with pytest.raises(AssertionError):
        ModelConfig(norm_type="unknown_norm")


def test_era_presets():
    era1 = get_era1_gpt2_config(vocab_size=1000)
    assert era1.norm_type == "layernorm"
    assert era1.pos_encoding == "learned"
    assert era1.ffn_type == "gelu"
    assert not era1.use_flash_sdp

    era3 = get_era3_modern_config(vocab_size=1000)
    assert era3.norm_type == "rmsnorm"
    assert era3.pos_encoding == "rope"
    assert era3.ffn_type == "swiglu"
    assert era3.n_kv_head == 2
    assert era3.use_qk_norm
    assert era3.use_flash_sdp

    era4 = get_era4_moe_config(vocab_size=1000)
    assert era4.ffn_type == "moe"
    assert era4.num_routed_experts == 8
    assert era4.num_experts_per_tok == 2
    assert era4.num_shared_experts == 1

    tiny = get_tiny_test_config()
    assert tiny.vocab_size == 65
    assert tiny.block_size == 32
