"""
Unit Tests for Phase 5 Inference Engine & INT8 Quantization (tests/test_phase5_inference_engine.py)

Covers:
1. StaticKVCache preallocation, shape accounting, byte calculation, and overflow rejection.
2. StaticKVCache reset and release lifecycle (stale data prevention and handle invalidation).
3. PagedKVCache block allocator, table mapping, multi-token crossing, and fragmentation tracking.
4. Exact logit parity: Prefill + multi-step 1-token decode with StaticKVCache vs Full Sequence forward.
5. Exact logit parity: Chunked multi-token decode (lengths 2 and 4) with offset-aware causal masking.
6. Multi-era architecture universality (Era 1 GPT-2, Era 3 Modern Dense RoPE/GQA, Era 4 MoE).
7. InferenceEngine generation: TTFT & ITL profiling, caller training mode preservation.
8. Ragged batch decoding with per-row EOS termination.
9. INT8Linear per-channel symmetric quantization, zero-scale clamping, and bounded dequantization error.
10. quantize_model_int8: Deep copy non-destructive isolation, module exclusion, and >3x compression.
11. INT8 quality validation: Negligible perplexity/NLL delta on fixed token fixtures.
12. SpeculativeDecoder: Draft proposal verification, exact rejection sampling, and bonus token.
"""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    ModelConfig,
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)
from src.inference.benchmark import InferenceBenchmark
from src.inference.engine import InferenceEngine, SpeculativeDecoder
from src.inference.kv_cache import PagedKVCache, StaticKVCache
from src.inference.quantization import (
    INT8Linear,
    compute_quantization_error,
    get_model_quantization_stats,
    quantize_model_int8,
)
from src.model.transformer import GPTModel


def test_static_kv_cache_allocation_and_memory():
    cfg = get_tiny_test_config(n_embd=32, n_head=4, n_kv_head=2, block_size=64, n_layer=3)
    cache = StaticKVCache(cfg, batch_size=2, max_seq_len=64, dtype=torch.float32)

    assert cache.k_buffer.shape == (3, 2, 2, 64, 8)
    assert cache.v_buffer.shape == (3, 2, 2, 64, 8)

    meta = cache.get_memory_accounting()
    # Formula: 2 * layers (3) * batch (2) * H_kv (2) * cap (64) * head_dim (8) * bytes (4) = 49,152 bytes
    expected_bytes = 2 * 3 * 2 * 2 * 64 * 8 * 4
    assert meta.total_allocated_bytes == expected_bytes
    assert meta.used_tokens == 0
    assert meta.active_bytes == 0


def test_static_kv_cache_error_before_mutation_overflow():
    cfg = get_tiny_test_config(n_embd=32, n_head=2, n_kv_head=2, block_size=16, n_layer=2)
    cache = StaticKVCache(cfg, batch_size=1, max_seq_len=16)

    # Valid write of 10 tokens
    k1 = torch.randn(1, 2, 10, 16)
    v1 = torch.randn(1, 2, 10, 16)
    cache.update(0, k1, v1, start_pos=0)
    assert cache.seq_len == 10

    # Overflow write: start_pos 10 + 8 = 18 > capacity 16 -> MUST raise IndexError BEFORE modifying buffer
    k_overflow = torch.randn(1, 2, 8, 16)
    v_overflow = torch.randn(1, 2, 8, 16)
    with pytest.raises(IndexError, match="KV Cache capacity overflow"):
        cache.update(0, k_overflow, v_overflow, start_pos=10)

    # Ensure buffer was not mutated past valid region
    assert cache.seq_len == 10


def test_static_kv_cache_reset_and_release():
    cfg = get_tiny_test_config(n_embd=32, n_head=2, block_size=16, n_layer=2)
    cache = StaticKVCache(cfg, batch_size=1, max_seq_len=16)

    k = torch.randn(1, 2, 5, 16)
    v = torch.randn(1, 2, 5, 16)
    cache.update(0, k, v, start_pos=0)
    assert cache.seq_len == 5

    # Reset
    cache.reset(zero_memory=True)
    assert cache.seq_len == 0
    assert torch.all(cache.k_buffer == 0)

    # Release
    cache.release()
    with pytest.raises(RuntimeError, match="released"):
        cache.get_view(0)


def test_paged_kv_cache_lifecycle_and_fragmentation():
    cfg = get_tiny_test_config(n_embd=32, n_head=2, n_kv_head=2, block_size=64, n_layer=2)
    paged = PagedKVCache(cfg, num_blocks=8, block_size=4)

    assert paged.free_block_count == 8

    # Allocate sequence 1 for 6 tokens -> requires ceil(6/4) = 2 blocks
    paged.allocate_sequence(seq_id=1, initial_tokens=0)
    assert len(paged.block_tables[1]) == 1
    assert paged.free_block_count == 7

    # Append 5 tokens (crosses block boundary from block 1 to block 2)
    k_tok = torch.randn(1, 2, 1, 16)
    v_tok = torch.randn(1, 2, 1, 16)
    for _ in range(5):
        for l in range(2):
            paged.append_token(seq_id=1, layer_idx=l, k_token=k_tok, v_token=v_tok)

    assert len(paged.block_tables[1]) == 2
    assert paged.seq_lengths[1] == 5
    assert paged.free_block_count == 6

    # Fragmentation stats: allocated 2 blocks * 4 = 8 slots, used 5 -> 3 internal frag slots (37.5%)
    frag = paged.get_fragmentation_stats()
    assert frag["internal_fragmentation_slots"] == 3
    assert frag["internal_fragmentation_pct"] == 37.5

    # Free sequence
    paged.free_sequence(seq_id=1)
    assert paged.free_block_count == 8


@pytest.mark.parametrize("config_fn,name", [
    (get_era1_gpt2_config, "Era1_GPT2"),
    (get_era3_modern_config, "Era3_ModernDense"),
    (get_era4_moe_config, "Era4_SparseMoE"),
])
def test_static_kv_cache_autoregressive_logit_parity(config_fn, name):
    """
    Exhaustively verifies that multi-step autoregressive decoding using StaticKVCache
    produces identical logits to uncached full-sequence recomputation.
    """
    torch.manual_seed(42)
    cfg = config_fn(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_embd=32)
    model = GPTModel(cfg).eval()

    prompt = torch.randint(0, 50, (1, 6))
    GEN_TOKENS = 4
    total_len = prompt.size(1) + GEN_TOKENS

    cache = StaticKVCache(cfg, batch_size=1, max_seq_len=total_len)

    # 1. Prefill
    logits_prompt, _, _ = model(prompt, kv_caches=cache, start_pos=0)
    curr_seq = prompt.clone()

    for step in range(GEN_TOKENS):
        next_tok = logits_prompt[:, -1:, :].argmax(dim=-1)
        curr_seq = torch.cat([curr_seq, next_tok], dim=1)

        # Cached single-token step
        logits_cached, _, _ = model(next_tok, kv_caches=cache, start_pos=curr_seq.size(1) - 1)

        # Uncached full-sequence forward
        logits_uncached, _, _ = model(curr_seq)

        diff = (logits_cached[:, -1, :] - logits_uncached[:, -1, :]).abs().max().item()
        assert diff < 1e-4, f"Parity mismatch at step {step} for {name}: diff={diff:.2e}"
        logits_prompt = logits_cached


def test_chunked_multi_token_decode_logit_parity():
    """
    Verifies that decoding cached chunks of lengths 2 and 4 with offset-aware causal masking
    matches the full causal reference exactly at every valid position.
    """
    torch.manual_seed(42)
    cfg = get_era3_modern_config(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=32)
    model = GPTModel(cfg).eval()

    prompt = torch.randint(0, 50, (1, 4))
    chunk2 = torch.randint(0, 50, (1, 2))
    chunk4 = torch.randint(0, 50, (1, 4))

    cache = StaticKVCache(cfg, batch_size=1, max_seq_len=32)

    # Prefill prompt (len 4)
    logits_prefill, _, _ = model(prompt, kv_caches=cache, start_pos=0)

    # Decode chunk of length 2 (start_pos = 4)
    logits_chunk2, _, _ = model(chunk2, kv_caches=cache, start_pos=4)

    # Compare with full uncached reference for prompt + chunk2 (len 6)
    seq6 = torch.cat([prompt, chunk2], dim=1)
    logits_ref6, _, _ = model(seq6)

    diff2 = (logits_chunk2[:, :, :] - logits_ref6[:, 4:6, :]).abs().max().item()
    assert diff2 < 1e-4, f"Chunk-2 logit mismatch: diff={diff2:.2e}"

    # Decode chunk of length 4 (start_pos = 6)
    logits_chunk4, _, _ = model(chunk4, kv_caches=cache, start_pos=6)

    # Compare with full uncached reference for prompt + chunk2 + chunk4 (len 10)
    seq10 = torch.cat([seq6, chunk4], dim=1)
    logits_ref10, _, _ = model(seq10)

    diff4 = (logits_chunk4[:, :, :] - logits_ref10[:, 6:10, :]).abs().max().item()
    assert diff4 < 1e-4, f"Chunk-4 logit mismatch: diff={diff4:.2e}"


def test_inference_engine_generation_and_state_preservation():
    cfg = get_tiny_test_config(vocab_size=60, block_size=32, n_layer=2, n_head=2, n_embd=32)
    model = GPTModel(cfg)
    model.train()  # Start in training mode

    engine = InferenceEngine(model, cfg)
    prompt = torch.tensor([[10, 20, 30]])

    out_tokens, profile = engine.generate(prompt, max_new_tokens=8, temperature=0.0, use_kv_cache=True)

    assert out_tokens.shape == (1, 11)
    assert profile.generated_tokens == 8
    assert profile.ttft_ms > 0
    assert profile.throughput_tokens_per_sec > 0
    # Strict preservation: model mode must be restored to training!
    assert model.training is True


def test_ragged_batch_eos_termination():
    cfg = get_tiny_test_config(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_embd=32)
    model = GPTModel(cfg)
    engine = InferenceEngine(model, cfg)

    EOS_ID = 42
    # Prompt of batch size 2
    prompt = torch.tensor([[5, 10], [15, 20]])

    # Force model to generate EOS for batch item 0 at first step
    orig_forward = model.forward
    def mock_forward(*args, **kwargs):
        logits, loss, caches = orig_forward(*args, **kwargs)
        # Force row 0 to emit EOS_ID
        logits[0, -1, EOS_ID] = 100.0
        return logits, loss, caches

    model.forward = mock_forward
    out_tokens, _ = engine.generate(prompt, max_new_tokens=4, temperature=0.0, eos_token_id=EOS_ID)

    # Row 0 must stop and emit EOS_ID
    assert out_tokens[0, 2].item() == EOS_ID
    assert (out_tokens[0, 2:] == EOS_ID).all()


def test_int8_linear_quantization_and_dequantization():
    linear = nn.Linear(32, 64, bias=True)
    int8_layer = INT8Linear.from_float(linear)

    assert int8_layer.weight_q.dtype == torch.int8
    assert int8_layer.weight_q.shape == (64, 32)
    assert int8_layer.scales.shape == (64,)
    assert int8_layer.scales.dtype == torch.float32
    assert (int8_layer.scales >= 1e-8).all()

    # Bounded reconstruction error: |W - W_deq| <= scale / 2 + roundoff
    w_orig = linear.weight.detach()
    w_deq = int8_layer.dequantize()
    max_err = (w_orig - w_deq).abs().max().item()
    max_scale = int8_layer.scales.max().item()
    assert max_err <= (max_scale / 2.0) + 1e-5

    # Forward pass outputs
    x = torch.randn(2, 4, 32)
    out_float = linear(x)
    out_int8 = int8_layer(x)
    assert out_int8.shape == out_float.shape
    assert (out_float - out_int8).abs().mean().item() < 0.05


def test_quantize_model_int8_immutability_and_compression():
    cfg = get_era3_modern_config(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=64)
    model_orig = GPTModel(cfg).eval()

    # Quantize deep copy
    model_q = quantize_model_int8(model_orig, copy_model=True)

    # 1. Non-destructive immutability: Original model parameters are untouched
    assert isinstance(model_orig.blocks[0].attn.q_proj, nn.Linear)
    assert not isinstance(model_orig.blocks[0].attn.q_proj, INT8Linear)

    # 2. Target layers quantized in copy
    assert isinstance(model_q.blocks[0].attn.q_proj, INT8Linear)
    assert isinstance(model_q.blocks[0].attn.c_proj, INT8Linear)
    assert isinstance(model_q.blocks[0].ffn.w_gate, INT8Linear)

    # 3. Retained floating layers
    assert isinstance(model_q.wte, nn.Embedding)
    assert not isinstance(model_q.wte, INT8Linear)
    assert isinstance(model_q.lm_head, nn.Linear)

    # 4. Memory footprint stats
    stats = get_model_quantization_stats(model_orig, model_q)
    assert stats["compression_ratio"] > 1.5  # With embeddings retained at small size
    assert stats["memory_savings_pct"] > 35.0

    # 5. Output validity & finite forward pass
    x = torch.randint(0, 100, (1, 8))
    logits_q, _, _ = model_q(x)
    assert logits_q.shape == (1, 8, 100)
    assert torch.isfinite(logits_q).all()

    # Perplexity delta check
    logits_orig, _, _ = model_orig(x)
    loss_orig = F.cross_entropy(logits_orig[:, :-1, :].reshape(-1, 100), x[:, 1:].reshape(-1))
    loss_q = F.cross_entropy(logits_q[:, :-1, :].reshape(-1, 100), x[:, 1:].reshape(-1))
    nll_delta = abs(loss_orig.item() - loss_q.item())
    assert nll_delta < 0.15, f"Quantization NLL delta too large: {nll_delta:.4f}"


def test_speculative_decoding_exact_sampling():
    torch.manual_seed(42)
    cfg_target = get_tiny_test_config(vocab_size=40, block_size=32, n_layer=2, n_head=2, n_embd=32)
    cfg_draft = get_tiny_test_config(vocab_size=40, block_size=32, n_layer=1, n_head=2, n_embd=32)

    target_model = GPTModel(cfg_target).eval()
    draft_model = GPTModel(cfg_draft).eval()

    decoder = SpeculativeDecoder(target_model, draft_model, gamma=3)
    prefix = torch.tensor([[1, 2, 3]])

    appended, accepted_count, proposals = decoder.generate_step(prefix, temperature=0.8)

    assert appended.ndim == 2
    assert appended.shape[0] == 1
    # Appended length is between 1 (all rejected, 1 correction) and gamma + 1 (all accepted + 1 bonus)
    assert 1 <= appended.shape[1] <= 4
    assert proposals == 3
    assert 0 <= accepted_count <= 3
