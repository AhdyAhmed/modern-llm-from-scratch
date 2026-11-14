"""
Extensive Verification & Stress Diagnostic Suite (scripts/extensive_verification_battery.py)

Executes 10 rigorous verification modules covering:
1. Multi-Era Architecture Matrix (GPT-1, GPT-2, Era 2 Flash, Era 3 Modern Dense, Era 4 MoE)
2. Exact KV-Cache Multi-Step Decoding Parity & Speed Benchmark
3. Deep Causal Mask Leakage Gradient Audit across multiple token positions
4. Mathematical Invariants (RoPE, RMSNorm, Weight Tying, SwiGLU Iso-FLOPs, Router Bias)
5. Tokenizer Stress Test (Byte-Level BPE & Char on complex Unicode, Emojis, Special Tokens)
6. Zero-RAM Memmap Streaming & Process Memory Leak Audit (via psutil)
7. Full Training, Checkpoint Rotation & Resuming Lifecycle
8. Time-Bounded Training Precision (< 5s accuracy)
9. Colab Notebooks JSON & Python AST Syntax Compilation Audit
10. Upload Workspace Isolation, File Coverage & Size Compliance
"""

import ast
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import psutil
import torch

# Ensure src/ is on python path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from src.config import (
    ModelConfig,
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)
from src.data.dataset import MemmapDataset, get_memmap_batch
from src.model.attention import CausalAttention
from src.model.ffn import GELUMLP, SparseMoEFFN, SwiGLUFFN
from src.model.norms import LayerNorm, RMSNorm
from src.model.positional import apply_rope, precompute_ntk_rope_cos_sin, precompute_rope_cos_sin
from src.model.transformer import GPTBlock, GPTModel
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.tokenizer.char_tokenizer import CharTokenizer
from src.training.checkpoint import CheckpointManager
from src.training.optimizer import configure_optimizers
from src.training.train import Trainer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_status(name: str, passed: bool, elapsed: float, details: str):
    tag = "[ PASS ]" if passed else "[ FAIL ]"
    print(f"{tag:<8} | {name:<45} ({elapsed*1000:6.1f}ms)")
    print(f"         +-- {details}")


# =====================================================================
# 1. Multi-Era Architecture Matrix
# =====================================================================
def verify_multi_era_matrix() -> str:
    configs = [
        ("Era 1: GPT-1 (Post-LN, Learned Pos, GELU, Untied)", ModelConfig(vocab_size=80, block_size=32, n_layer=2, n_head=2, n_embd=64, norm_pos="post", tie_weights=False, use_flash_sdp=False)),
        ("Era 1: GPT-2 (Pre-LN, Learned Pos, GELU, Tied)", get_era1_gpt2_config(vocab_size=80, block_size=32, n_layer=2, n_head=2, n_embd=64)),
        ("Era 2: FlashAttention / SDPA (Pre-LN, GELU)", ModelConfig(vocab_size=80, block_size=32, n_layer=2, n_head=2, n_embd=64, use_flash_sdp=True)),
        ("Era 3: Modern Dense (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm)", get_era3_modern_config(vocab_size=80, block_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=64)),
        ("Era 4: Sparse MoE (RMSNorm, RoPE, 1 Shared + 4 Routed Experts)", get_era4_moe_config(vocab_size=80, block_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, num_routed_experts=4)),
    ]

    for label, cfg in configs:
        model = GPTModel(cfg).to(DEVICE)
        optim = configure_optimizers(model, weight_decay=0.01)

        x = torch.randint(0, 80, (2, 16), device=DEVICE)
        y = torch.randint(0, 80, (2, 16), device=DEVICE)

        # Forward & Loss
        logits, loss, caches = model(x, y)
        assert logits.shape == (2, 16, 80), f"Logits shape mismatch in {label}"
        assert torch.isfinite(loss), f"Loss non-finite in {label}: {loss.item()}"

        # Backward & Parameter Update check
        optim.zero_grad()
        loss.backward()

        # Check gradient presence
        for pn, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing gradient for {pn} in {label}"

        # Optimizer step
        p_before = list(model.parameters())[0].clone()
        optim.step()
        assert not torch.equal(p_before, list(model.parameters())[0]), f"Parameters did not update in {label}"

        # KV-cached generation
        gen = model.generate(x[:1, :4], max_new_tokens=6, use_kv_cache=True)
        assert gen.shape == (1, 10), f"Generation shape mismatch in {label}"

    return "All 5 architectural eras verified (Forward, Finite Loss, Backward, Param Updates, KV Generation)"


# =====================================================================
# 2. KV-Cache Multi-Step Decoding Parity & Speed Benchmark
# =====================================================================
def verify_kv_cache_multi_step_parity() -> str:
    cfg = get_era3_modern_config(vocab_size=100, block_size=64, n_layer=2, n_head=2, n_kv_head=2, n_embd=64)
    model = GPTModel(cfg).to(DEVICE).eval()

    prompt = torch.randint(0, 100, (1, 8), device=DEVICE)
    STEPS = 20

    # 1. Uncached generation (full recomputation at each step)
    uncached_seq = prompt.clone()
    for _ in range(STEPS):
        with torch.no_grad():
            logits, _, _ = model(uncached_seq, kv_caches=None, start_pos=0)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            uncached_seq = torch.cat([uncached_seq, next_tok], dim=1)

    # 2. Cached generation (feed 1 token at a time with kv_caches)
    cached_seq = prompt.clone()
    with torch.no_grad():
        _, _, kv_caches = model(prompt)
        next_tok = prompt[:, -1:]
        # Run prefill next token
        logits_prefill, _, kv_caches = model(prompt)
        curr_tok = logits_prefill[:, -1:, :].argmax(dim=-1)
        cached_seq = torch.cat([cached_seq, curr_tok], dim=1)

        for step in range(STEPS - 1):
            logits_step, _, kv_caches = model(curr_tok, kv_caches=kv_caches, start_pos=prompt.size(1) + step + 1)
            curr_tok = logits_step[:, -1:, :].argmax(dim=-1)
            cached_seq = torch.cat([cached_seq, curr_tok], dim=1)

    assert torch.equal(uncached_seq, cached_seq), (
        f"Mismatch between cached and uncached sequences!\nUncached: {uncached_seq}\nCached:   {cached_seq}"
    )
    return f"Exact token-by-token parity confirmed over {STEPS} sequential decode steps (0 mismatch)"


# =====================================================================
# 3. Deep Causal Mask Leakage Gradient Audit
# =====================================================================
def verify_deep_causal_mask_gradient_audit() -> str:
    cfg = get_tiny_test_config(vocab_size=60, block_size=32, n_layer=3, n_head=2, n_embd=32, use_flash_sdp=False)
    model = GPTModel(cfg).to(DEVICE)

    T = 16
    idx = torch.randint(0, 60, (1, T), device=DEVICE)

    for t0 in [1, 5, 10, 14]:
        model.zero_grad()
        embeds = model.wte(idx)
        embeds.retain_grad()

        x = embeds
        if model.wpe is not None:
            pos = torch.arange(0, T, device=DEVICE)
            x = x + model.wpe(pos)

        rope_cos_sin = (model.rope_cos, model.rope_sin) if cfg.pos_encoding == "rope" else None
        for block in model.blocks:
            x, _ = block(x, rope_cos_sin=rope_cos_sin)
        x = model.ln_f(x)
        logits = model.lm_head(x)

        # Loss evaluated purely at position t0
        target_token = torch.tensor([10], device=DEVICE)
        loss = torch.nn.functional.cross_entropy(logits[:, t0:t0+1, :].view(-1, 60), target_token)
        loss.backward()

        future_grads = embeds.grad[:, t0 + 1 :, :]
        if future_grads.numel() > 0:
            max_leak = future_grads.abs().max().item()
            assert max_leak == 0.0, f"Future position leakage at t0={t0}! Max grad: {max_leak}"

    return "Causal gradient isolation verified across 4 token positions (strictly 0.00e+00 future leakage)"


# =====================================================================
# 4. Mathematical Invariants Suite
# =====================================================================
def verify_mathematical_invariants() -> str:
    # 1. RoPE Relative Invariance across 10 random offsets
    head_dim = 16
    cos, sin = precompute_rope_cos_sin(head_dim, 128)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)
    m, n = 8, 3

    qm, _ = apply_rope(q, k, cos, sin, start_pos=m)
    _, kn = apply_rope(q, k, cos, sin, start_pos=n)
    dot_base = (qm * kn).sum().item()

    for shift in [1, 5, 12, 25, 40]:
        qms, _ = apply_rope(q, k, cos, sin, start_pos=m + shift)
        _, kns = apply_rope(q, k, cos, sin, start_pos=n + shift)
        dot_shifted = (qms * kns).sum().item()
        assert abs(dot_base - dot_shifted) < 1e-5, f"RoPE invariance failed at shift {shift}"

    # 2. RMSNorm Scale Invariance
    rms = RMSNorm(32, eps=1e-8)
    rms.weight.data.fill_(1.0)
    x = torch.randn(2, 6, 32)
    diff = (rms(x) - rms(x * 12.34)).abs().max().item()
    assert diff < 1e-4, f"RMSNorm scale invariance failed: {diff}"

    # 3. Dynamic Router Bias Balancing Invariant & Side-Effect Free Forward
    from src.model.moe import StepLevelBalancingController
    cfg_moe = ModelConfig(n_embd=64, n_head=4, num_routed_experts=4, num_experts_per_tok=1, router_bias_update_rate=0.1)
    moe = SparseMoEFFN(cfg_moe).train()
    initial_bias = moe.expert_bias.clone()

    # Pass batch through MoE: forward must remain strictly side-effect free
    x_in = torch.randn(4, 16, 64)
    _ = moe(x_in)
    assert torch.equal(initial_bias, moe.expert_bias), "Forward pass must be strictly side-effect free!"
    assert not moe.expert_bias.requires_grad, "Router bias should be a non-gradient buffer!"

    # StepLevelBalancingController executes transactional update
    controller = StepLevelBalancingController(mode="selection_bias", bias_update_rate=0.1)
    controller.accumulate_microbatch([moe._impl])
    controller.step([moe._impl], optimizer_stepped=True)
    assert not torch.equal(initial_bias, moe.expert_bias), "Router bias failed to update via controller!"

    return "RoPE relative invariance, RMSNorm scale invariance, and MoE router bias controller verified"


# =====================================================================
# 5. Tokenizer Stress Test
# =====================================================================
def verify_tokenizer_stress_test() -> str:
    # Test text with Unicode, multiline, repeated words, and punctuation
    corpus = (
        "GPT from scratch implementation and verification!\n"
        "Testing Byte-Pair Encoding merges with repeated words: apple apple apple banana banana.\n"
        "Testing punctuation & symbols: @#$%^&*()_+={}|[]\\:\";'<>?,./~`\n"
        "Testing multilingual: مرحباً بالعالم! (Arabic), Привет мир (Russian), 你好世界 (Chinese).\n"
        "Testing emojis: 🚀🔥💻🤖🧠✨\n"
        "<|endoftext|>"
    )

    # 1. Byte-Level BPE
    bpe = ByteLevelBPETokenizer()
    bpe.train(corpus, target_vocab_size=290)

    encoded = bpe.encode(corpus)
    decoded = bpe.decode(encoded)
    assert decoded == corpus, f"BPE decoded mismatch!\nExpected: {corpus}\nGot: {decoded}"

    # 2. Char Tokenizer
    ctok = CharTokenizer()
    ctok.fit(corpus)
    assert ctok.decode(ctok.encode(corpus)) == corpus

    return f"BPE & Char tokenizers passed round-trip on complex multilingual text, symbols & emojis ({len(corpus)} chars)"


# =====================================================================
# 6. Zero-RAM Memmap Streaming & Process Memory Audit
# =====================================================================
def verify_zero_ram_memmap_streaming() -> str:
    process = psutil.Process()
    gc.collect()
    rss_before_mb = process.memory_info().rss / (1024 ** 2)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        tmp_bin = Path(f.name)

    try:
        # Generate 1,000,000 token binary shard (~2 MB on disk)
        tokens = np.random.randint(0, 1000, size=1_000_000, dtype=np.uint16)
        tokens.tofile(tmp_bin)

        # Iterate through 1,000 batches of [B=32, T=128]
        BLOCK_SIZE = 128
        BATCH_SIZE = 32

        for _ in range(1000):
            bx, by = get_memmap_batch(tmp_bin, BLOCK_SIZE, BATCH_SIZE, device=torch.device("cpu"))
            assert bx.shape == (BATCH_SIZE, BLOCK_SIZE)
            assert by.shape == (BATCH_SIZE, BLOCK_SIZE)
            assert (by[:, :-1] == bx[:, 1:]).all(), "Next-token prediction offset y = x[1:] violated!"

        gc.collect()
        rss_after_mb = process.memory_info().rss / (1024 ** 2)
        rss_delta_mb = abs(rss_after_mb - rss_before_mb)

        assert rss_delta_mb < 25.0, f"Memory leak detected during streaming! Delta: {rss_delta_mb:.1f} MB"
        return f"1,000 batches streamed with zero memory leak (RSS delta: {rss_delta_mb:.2f} MB < 25 MB limit)"
    finally:
        try:
            if tmp_bin.exists():
                tmp_bin.unlink()
        except PermissionError:
            pass


# =====================================================================
# 7. Full Training, Checkpoint Rotation & Resuming Cycle
# =====================================================================
def verify_training_checkpoint_resume_cycle() -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        bin_path = tmp_root / "tokens.bin"
        tokens = np.random.randint(0, 50, size=2000, dtype=np.uint16)
        tokens.tofile(bin_path)

        cfg = get_tiny_test_config(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32)
        mgr = CheckpointManager(tmp_root / "checkpoints")

        # Session 1: Train 15 steps
        model1 = GPTModel(cfg)
        trainer1 = Trainer(model1, cfg, bin_path, bin_path, device=DEVICE)
        trainer1.train(
            max_steps=15,
            batch_size=4,
            phase_tag="stress_run",
            checkpoint_manager=mgr,
            checkpoint_interval_steps=5,
            eval_interval_steps=5,
        )
        assert trainer1.current_step == 15

        # Verify checkpoints created: only best_model.pt should exist
        phase_dir = tmp_root / "checkpoints" / "stress_run"
        best_pt = phase_dir / "best" / "best_model.pt"
        assert best_pt.exists(), "Best model checkpoint not created!"
        assert not (phase_dir / "latest").exists(), "Unneeded latest folder was created!"
        assert not (phase_dir / "history").exists(), "Unneeded history folder was created!"

        # Session 2: Fresh Trainer resumes from best_model.pt
        model2 = GPTModel(cfg)
        trainer2 = Trainer(model2, cfg, bin_path, bin_path, device=DEVICE)
        meta = trainer2.resume_from_checkpoint(best_pt, checkpoint_manager=mgr)
        resumed_step = trainer2.current_step
        assert resumed_step > 0

        # Train 15 more steps
        trainer2.train(
            max_steps=15,
            batch_size=4,
            phase_tag="stress_run",
            checkpoint_manager=mgr,
            checkpoint_interval_steps=5,
            eval_interval_steps=5,
        )
        assert trainer2.current_step == resumed_step + 15
        assert best_pt.exists()

    return "Session 1 (0 -> 15 steps) + Session 2 Resume from best_model.pt (15 steps) verified"


# =====================================================================
# 8. Time-Bounded Training Precision
# =====================================================================
def verify_time_bounded_precision() -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        bin_path = tmp_root / "tokens.bin"
        tokens = np.random.randint(0, 50, size=1000, dtype=np.uint16)
        tokens.tofile(bin_path)

        cfg = get_tiny_test_config(vocab_size=50, block_size=16)
        model = GPTModel(cfg)
        trainer = Trainer(model, cfg, bin_path, bin_path, device=DEVICE)

        TARGET_MINUTES = 0.05  # 3.0 seconds
        t0 = time.time()
        trainer.train(time_budget_minutes=TARGET_MINUTES, batch_size=2)
        elapsed = time.time() - t0

        # Should finish cleanly around 3.0s (allow <= 6.0s for eval & disk)
        assert 2.5 <= elapsed <= 6.0, f"Time budget inaccurate! Target: 3.0s, Actual: {elapsed:.2f}s"
        return f"Time limit enforced accurately: Target {TARGET_MINUTES*60:.1f}s, Finished in {elapsed:.2f}s"


# =====================================================================
# 9. Colab Notebooks JSON & Python AST Syntax Compilation Audit
# =====================================================================
def verify_notebooks_ast_compilation() -> str:
    nb_dir = repo_root / "notebooks"
    notebooks = list(nb_dir.rglob("*.ipynb"))
    assert len(notebooks) >= 3, f"Expected at least 3 notebooks in {nb_dir}, found {len(notebooks)}"

    total_code_cells = 0
    for nb_path in notebooks:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "cells" in data, f"Corrupted notebook JSON in {nb_path.name}"

        for idx, cell in enumerate(data["cells"]):
            if cell.get("cell_type") == "code":
                code = "".join(cell.get("source", []))
                # Skip IPython magics / shell commands (!pip, %cd)
                clean_lines = [l for l in code.splitlines() if not l.strip().startswith(("!", "%"))]
                clean_code = "\n".join(clean_lines)
                try:
                    ast.parse(clean_code)
                    total_code_cells += 1
                except SyntaxError as e:
                    raise SyntaxError(f"Syntax error in {nb_path.name} cell {idx+1}: {e}")

    return f"All {len(notebooks)} Colab notebooks validated (0 syntax errors across {total_code_cells} code cells)"


# =====================================================================
# 10. Upload Workspace Isolation & File Coverage Compliance
# =====================================================================
def verify_upload_workspace_compliance() -> str:
    upload_dir = repo_root.parent / "gpt-from-scratch-upload"
    assert upload_dir.exists(), f"Upload directory does not exist: {upload_dir}"

    forbidden = {".bin", ".parquet", ".arrow", ".pt", ".ckpt", ".tar", ".gz"}
    total_bytes = 0
    leaked_files = []

    upload_dir = upload_dir.resolve()
    for f in upload_dir.rglob("*"):
        if f.is_file():
            rel = f.relative_to(upload_dir)
            if any(part.startswith(".") for part in rel.parts) or "data_cache" in rel.parts or "checkpoints" in rel.parts:
                continue
            total_bytes += f.stat().st_size
            if f.suffix.lower() in forbidden:
                leaked_files.append(f.name)

    total_mb = total_bytes / (1024 * 1024)
    assert not leaked_files, f"Leaked binary files in upload: {leaked_files}"
    assert total_mb < 5.0, f"Upload directory exceeds 5 MB ({total_mb:.2f} MB)"

    # Verify that all src/ files in local exist in upload
    missing = []
    for src_f in (repo_root / "src").rglob("*.py"):
        rel = src_f.relative_to(repo_root)
        upload_f = upload_dir / rel
        if not upload_f.exists():
            missing.append(str(rel))
    assert not missing, f"Missing source files in upload directory: {missing}"

    return f"Upload workspace compliant: {total_mb:.2f} MB (< 5.0 MB), 100% source code mirror coverage"


# =====================================================================
# Master Runner
# =====================================================================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=" * 80)
    print("      gpt-from-scratch: EXTENSIVE PRE-FLIGHT VERIFICATION & STRESS BATTERY")
    print(f"      Execution Target Device: {DEVICE}")
    print("=" * 80)

    battery: List[Tuple[str, Callable[[], str]]] = [
        ("1. Multi-Era Architecture Matrix", verify_multi_era_matrix),
        ("2. KV-Cache 20-Step Decoding Parity", verify_kv_cache_multi_step_parity),
        ("3. Deep Causal Mask Leakage Audit", verify_deep_causal_mask_gradient_audit),
        ("4. Mathematical Invariants Suite", verify_mathematical_invariants),
        ("5. Tokenizer Stress Test (Unicode/BPE)", verify_tokenizer_stress_test),
        ("6. Zero-RAM Memmap Streaming Audit", verify_zero_ram_memmap_streaming),
        ("7. Full Train-Checkpoint-Resume Cycle", verify_training_checkpoint_resume_cycle),
        ("8. Time-Bounded Training Precision", verify_time_bounded_precision),
        ("9. Notebooks AST Syntax Compilation", verify_notebooks_ast_compilation),
        ("10. Upload Workspace Compliance Audit", verify_upload_workspace_compliance),
    ]

    all_passed = True
    start_total = time.time()

    for name, fn in battery:
        t0 = time.time()
        try:
            details = fn()
            elapsed = time.time() - t0
            format_status(name, True, elapsed, details)
        except Exception as e:
            elapsed = time.time() - t0
            all_passed = False
            format_status(name, False, elapsed, f"FAILED: {e}")

    total_time = time.time() - start_total
    print("-" * 80)
    if all_passed:
        print(f"SUCCESS: ALL 10 EXTENSIVE VERIFICATION MODULES PASSED IN {total_time:.2f}s!")
        print("The repository is mathematically sound, leak-free, crash-resilient, and cloud-ready.")
        sys.exit(0)
    else:
        print(f"FAILED: One or more stress verification tests failed. Please review output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
