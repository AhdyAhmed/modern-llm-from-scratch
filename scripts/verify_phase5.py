"""
Phase 5 Pre-Flight Verification Script (scripts/verify_phase5.py)

Performs comprehensive diagnostic checks on Phase 5 High-Speed Inference Engine & INT8 Quantization:
1. StaticKVCache preallocation, contiguous shape accounting, and byte-level memory tracking.
2. Error-before-mutation overflow boundary enforcement (rejects overflow prior to buffer write).
3. StaticKVCache reset & release lifecycle (zero stale data leakage and released handle safety).
4. PagedKVCache block allocation, virtual table mapping, and internal fragmentation accounting.
5. Autoregressive KV-cache logit parity: prefill + multi-step 1-token decode vs uncached full sequence.
6. Chunked multi-token decode logit parity (lengths 2 and 4) with offset-aware non-square causal masking.
7. Architecture universality: exact cached parity across Era 1 (GPT-2), Era 3 (Modern Dense), and Era 4 (MoE).
8. INT8Linear symmetric per-channel quantization, positive scale clamping, and bounded dequantization error.
9. Whole-model non-destructive quantization: module exclusion, deep copy isolation, and <0.15 NLL delta.
10. End-to-end inference benchmark battery: Uncached vs StaticKVCache vs INT8 Quantized throughput scorecard.
"""

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


class Phase5Verifier:
    def __init__(self):
        self.passes = 0
        self.total = 0

    def record(self, name: str, passed: bool, detail: str, duration_ms: float):
        self.total += 1
        status = "[ PASS ]" if passed else "[ FAIL ]"
        if passed:
            self.passes += 1
        print(f"{status} | {name:<52} ({duration_ms:6.1f}ms)")
        print(f"         +-- {detail}")
        if not passed:
            print(f"         >>> ERROR: Verification invariant violated!")

    def verify_all(self) -> bool:
        print("=" * 82)
        print("   gpt-from-scratch: PHASE 5 (INFERENCE ENGINE & INT8 QUANTIZATION) PRE-FLIGHT SUITE")
        print("   Auditing StaticKVCache, Chunked Decoding, INT8 Quantization, & Non-Destructive Parity")
        print("=" * 82)

        # 1. StaticKVCache Preallocation & Memory Accounting
        t0 = time.perf_counter()
        cfg_mem = get_tiny_test_config(n_embd=32, n_head=4, n_kv_head=2, block_size=64, n_layer=3)
        cache_mem = StaticKVCache(cfg_mem, batch_size=2, max_seq_len=64, dtype=torch.float32)
        meta = cache_mem.get_memory_accounting()
        expected_bytes = 2 * 3 * 2 * 2 * 64 * 8 * 4
        ok_mem = (
            cache_mem.k_buffer.shape == (3, 2, 2, 64, 8)
            and cache_mem.v_buffer.shape == (3, 2, 2, 64, 8)
            and meta.total_allocated_bytes == expected_bytes
        )
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "StaticKVCache Preallocation & Memory Accounting",
            ok_mem,
            f"Buffer: (3, 2, 2, 64, 8), Allocated: {meta.total_allocated_bytes:,} bytes, formula exact",
            d_ms,
        )

        # 2. Error-Before-Mutation Overflow Enforcement
        t0 = time.perf_counter()
        cfg_over = get_tiny_test_config(n_embd=32, n_head=2, n_kv_head=2, block_size=16, n_layer=2)
        cache_over = StaticKVCache(cfg_over, batch_size=1, max_seq_len=16)
        k_init = torch.randn(1, 2, 10, 16)
        v_init = torch.randn(1, 2, 10, 16)
        cache_over.update(0, k_init, v_init, start_pos=0)
        overflow_caught = False
        try:
            cache_over.update(0, torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16), start_pos=10)
        except IndexError:
            overflow_caught = True
        ok_over = overflow_caught and cache_over.seq_len == 10
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "Error-Before-Mutation Overflow Policy",
            ok_over,
            "10+8 > 16 rejected with IndexError BEFORE mutating active buffer (seq_len remains 10)",
            d_ms,
        )

        # 3. Reset and Release Lifecycle
        t0 = time.perf_counter()
        cfg_life = get_tiny_test_config(n_embd=32, n_head=2, block_size=16, n_layer=2)
        cache_life = StaticKVCache(cfg_life, batch_size=1, max_seq_len=16)
        cache_life.update(0, torch.randn(1, 2, 5, 16), torch.randn(1, 2, 5, 16), start_pos=0)
        cache_life.reset(zero_memory=True)
        reset_ok = cache_life.seq_len == 0 and torch.all(cache_life.k_buffer == 0)
        cache_life.release()
        released_caught = False
        try:
            cache_life.get_view(0)
        except RuntimeError:
            released_caught = True
        ok_life = reset_ok and released_caught
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "StaticKVCache Reset & Release Lifecycle",
            ok_life,
            "Memory zeroed on reset (stale data masked), subsequent ops raise RuntimeError",
            d_ms,
        )

        # 4. PagedKVCache Block Allocation & Fragmentation
        t0 = time.perf_counter()
        paged = PagedKVCache(cfg_mem, num_blocks=8, block_size=4)
        paged.allocate_sequence(seq_id=1, initial_tokens=0)
        k_tok = torch.randn(1, cfg_mem.n_kv_head, 1, cfg_mem.head_dim)
        v_tok = torch.randn(1, cfg_mem.n_kv_head, 1, cfg_mem.head_dim)
        for _ in range(5):
            for l in range(3):
                paged.append_token(seq_id=1, layer_idx=l, k_token=k_tok, v_token=v_tok)
        frag = paged.get_fragmentation_stats()
        ok_paged = (
            len(paged.block_tables[1]) == 2
            and paged.seq_lengths[1] == 5
            and frag["internal_fragmentation_slots"] == 3
        )
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "PagedKVCache Block Allocator & Fragmentation",
            ok_paged,
            f"Sequence spanned 2 physical blocks (5 tokens), internal fragmentation: {frag['internal_fragmentation_pct']}%",
            d_ms,
        )

        # 5. Multi-Step Autoregressive Logit Parity
        t0 = time.perf_counter()
        torch.manual_seed(42)
        cfg_parity = get_era3_modern_config(vocab_size=50, block_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=32)
        model_parity = GPTModel(cfg_parity).eval()
        prompt = torch.randint(0, 50, (1, 6))
        cache_p = StaticKVCache(cfg_parity, batch_size=1, max_seq_len=16)

        logits_prompt, _, _ = model_parity(prompt, kv_caches=cache_p, start_pos=0)
        curr_seq = prompt.clone()
        max_parity_diff = 0.0
        for _ in range(4):
            nxt = logits_prompt[:, -1:, :].argmax(dim=-1)
            curr_seq = torch.cat([curr_seq, nxt], dim=1)
            logits_c, _, _ = model_parity(nxt, kv_caches=cache_p, start_pos=curr_seq.size(1) - 1)
            logits_u, _, _ = model_parity(curr_seq)
            d = (logits_c[:, -1, :] - logits_u[:, -1, :]).abs().max().item()
            max_parity_diff = max(max_parity_diff, d)
            logits_prompt = logits_c

        ok_parity = max_parity_diff < 1e-4
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "Autoregressive KV-Cache Logit Parity (4 Decode Steps)",
            ok_parity,
            f"Max abs logit diff vs uncached: {max_parity_diff:.2e} < 1e-4",
            d_ms,
        )

        # 6. Chunked Multi-Token Decode Parity (Lengths 2 & 4)
        t0 = time.perf_counter()
        torch.manual_seed(42)
        cache_chk = StaticKVCache(cfg_parity, batch_size=1, max_seq_len=32)
        p_chk = torch.randint(0, 50, (1, 4))
        chk2 = torch.randint(0, 50, (1, 2))
        chk4 = torch.randint(0, 50, (1, 4))

        model_parity(p_chk, kv_caches=cache_chk, start_pos=0)
        logits_chk2, _, _ = model_parity(chk2, kv_caches=cache_chk, start_pos=4)
        ref_seq6 = torch.cat([p_chk, chk2], dim=1)
        logits_ref6, _, _ = model_parity(ref_seq6)
        diff_chk2 = (logits_chk2[:, :, :] - logits_ref6[:, 4:6, :]).abs().max().item()

        logits_chk4, _, _ = model_parity(chk4, kv_caches=cache_chk, start_pos=6)
        ref_seq10 = torch.cat([ref_seq6, chk4], dim=1)
        logits_ref10, _, _ = model_parity(ref_seq10)
        diff_chk4 = (logits_chk4[:, :, :] - logits_ref10[:, 6:10, :]).abs().max().item()

        ok_chunk = diff_chk2 < 1e-4 and diff_chk4 < 1e-4
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "Chunked Multi-Token Decode (Offset-Aware Mask)",
            ok_chunk,
            f"Chunk-2 diff: {diff_chk2:.2e}, Chunk-4 diff: {diff_chk4:.2e} < 1e-4",
            d_ms,
        )

        # 7. Architecture Universality (Era 1, Era 3, Era 4)
        t0 = time.perf_counter()
        eras = [
            ("Era 1 (GPT-2)", get_era1_gpt2_config),
            ("Era 3 (Modern Dense)", get_era3_modern_config),
            ("Era 4 (Sparse MoE)", get_era4_moe_config),
        ]
        era_diffs = []
        for era_name, era_fn in eras:
            cfg_e = era_fn(vocab_size=40, block_size=16, n_layer=2, n_head=2, n_embd=32)
            m_e = GPTModel(cfg_e).eval()
            p_e = torch.randint(0, 40, (1, 3))
            c_e = StaticKVCache(cfg_e, batch_size=1, max_seq_len=8)
            lp, _, _ = m_e(p_e, kv_caches=c_e, start_pos=0)
            nxt_e = lp[:, -1:, :].argmax(dim=-1)
            lc, _, _ = m_e(nxt_e, kv_caches=c_e, start_pos=3)
            lu, _, _ = m_e(torch.cat([p_e, nxt_e], dim=1))
            era_diffs.append((lc[:, -1, :] - lu[:, -1, :]).abs().max().item())

        max_era_diff = max(era_diffs)
        ok_era = max_era_diff < 1e-4
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "Multi-Era Architecture Compatibility",
            ok_era,
            f"Era 1, 3, and 4 verified (max disparity across eras: {max_era_diff:.2e} < 1e-4)",
            d_ms,
        )

        # 8. INT8Linear Quantization & Bound
        t0 = time.perf_counter()
        lin = nn.Linear(32, 64, bias=True)
        int8_l = INT8Linear.from_float(lin)
        w_orig = lin.weight.detach()
        w_deq = int8_l.dequantize()
        max_err = (w_orig - w_deq).abs().max().item()
        max_scale = int8_l.scales.max().item()
        ok_int8 = (
            int8_l.weight_q.dtype == torch.int8
            and (int8_l.scales >= 1e-8).all()
            and max_err <= (max_scale / 2.0) + 1e-5
        )
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "INT8Linear Symmetric Per-Channel Quantization",
            ok_int8,
            f"Signed int8 [-128, 127], scales > 0, reconstruction bound: {max_err:.4f} <= scale/2",
            d_ms,
        )

        # 9. Non-Destructive Whole-Model Quantization & NLL Delta
        t0 = time.perf_counter()
        cfg_q = get_era3_modern_config(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_kv_head=2, n_embd=64)
        m_float = GPTModel(cfg_q).eval()
        m_int8 = quantize_model_int8(m_float, copy_model=True)
        stats = get_model_quantization_stats(m_float, m_int8)

        x_test = torch.randint(0, 100, (1, 16))
        logits_fl, _, _ = m_float(x_test)
        logits_q8, _, _ = m_int8(x_test)
        loss_fl = F.cross_entropy(logits_fl[:, :-1, :].reshape(-1, 100), x_test[:, 1:].reshape(-1))
        loss_q8 = F.cross_entropy(logits_q8[:, :-1, :].reshape(-1, 100), x_test[:, 1:].reshape(-1))
        nll_delta = abs(loss_fl.item() - loss_q8.item())

        ok_mod = (
            isinstance(m_float.blocks[0].attn.q_proj, nn.Linear)  # Source untouched
            and isinstance(m_int8.blocks[0].attn.q_proj, INT8Linear)
            and isinstance(m_int8.wte, nn.Embedding)  # Retained float
            and nll_delta < 0.15
        )
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "Non-Destructive Model Quantization & NLL Delta",
            ok_mod,
            f"Original model immutable, INT8 compression: {stats['compression_ratio']}x, NLL delta: {nll_delta:.4f} < 0.15",
            d_ms,
        )

        # 10. End-to-End Inference Benchmark Battery
        t0 = time.perf_counter()
        bench = InferenceBenchmark(m_float, cfg_q, device=torch.device("cpu"))
        bench_results = bench.run_suite(prompt_len=8, new_tokens=16, warmup_runs=1, test_runs=2)
        cached_res = next(r for r in bench_results if "StaticKVCache" in r.mode and "INT8" not in r.mode)
        ok_bench = len(bench_results) == 3 and cached_res.throughput_tok_per_sec > 0
        d_ms = (time.perf_counter() - t0) * 1000
        self.record(
            "Inference Benchmark Battery & Scorecard",
            ok_bench,
            f"Benchmarked 3 modes: Cached throughput = {cached_res.throughput_tok_per_sec} tok/s, ITL = {cached_res.itl_median_ms}ms",
            d_ms,
        )

        print("-" * 82)
        print(f"RESULTS: {self.passes}/{self.total} PHASE 5 VERIFICATION CHECKS PASSED.")
        print("-" * 82)
        return self.passes == self.total


if __name__ == "__main__":
    verifier = Phase5Verifier()
    success = verifier.verify_all()
    sys.exit(0 if success else 1)
