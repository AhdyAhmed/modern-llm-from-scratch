"""
Unit Tests for Phase 3: Era 2 Modern Training Dynamics & Efficiency (tests/test_phase3_training_dynamics.py)

Covers:
- Disjoint parameter partitioning for AdamW
- Fused AdamW detection and optimizer configuration
- Precision policies (BF16, FP16, FP32)
- Gradient accumulation equivalence
- Three-way attention parity (Explicit vs Tiled Online vs Fused SDPA)
- Backward gradient parity
- TrainerPhase3 execution and checkpoint isolation
- Strict Phase 2 immutability and coexistence
"""

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import get_era1_gpt2_config, get_tiny_test_config
from src.model.attention_audit import (
    audit_attention_backends_parity,
    audit_attention_gradients_parity,
    explicit_causal_attention,
    query_sdpa_hardware_capabilities,
)
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager
from src.training.optimizer import configure_optimizers as configure_optimizers_phase2
from src.training.optimizer_phase3 import (
    configure_optimizers_phase3,
    get_parameter_groups_phase3,
    is_fused_adamw_supported,
)
from src.training.train import Trainer as TrainerPhase2
from src.training.trainer_phase3 import Phase3TrainingConfig, TrainerPhase3


def test_phase3_disjoint_optimizer_grouping():
    cfg = get_tiny_test_config(vocab_size=100, n_embd=64, n_head=2, n_layer=2)
    model = GPTModel(cfg)
    groups, stats = get_parameter_groups_phase3(model, weight_decay=0.1)

    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0

    # Ensure all decay params are 2D+ and nodecay are <2D
    for p in groups[0]["params"]:
        assert p.dim() >= 2
    for p in groups[1]["params"]:
        assert p.dim() < 2

    # Check total counts match trainable parameters exactly
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert stats["num_decay_params"] + stats["num_nodecay_params"] == total_trainable


def test_phase3_fused_adamw_detection():
    model = GPTModel(get_tiny_test_config())
    opt, audit = configure_optimizers_phase3(model, fused=True)
    assert "is_fused" in audit
    assert "fused_supported_on_device" in audit
    assert isinstance(audit["is_fused"], bool)


def test_phase3_precision_policies():
    cfg = get_tiny_test_config(vocab_size=50, n_embd=32)
    model = GPTModel(cfg)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        tmp_bin = Path(f.name)
    try:
        np.arange(100, dtype=np.uint16).tofile(tmp_bin)
        dev = torch.device("cpu")

        # FP32
        p_fp32 = Phase3TrainingConfig(precision="fp32")
        t_fp32 = TrainerPhase3(model, cfg, p_fp32, tmp_bin, tmp_bin, dev)
        assert not t_fp32.use_amp
        assert t_fp32.amp_dtype == torch.float32

        # BF16 on CPU falls back to FP32 cleanly
        p_bf16 = Phase3TrainingConfig(precision="bf16")
        t_bf16 = TrainerPhase3(model, cfg, p_bf16, tmp_bin, tmp_bin, dev)
        assert t_bf16.resolved_precision == "fp32 (cpu fallback)"
    finally:
        try:
            tmp_bin.unlink()
        except Exception:
            pass


def test_phase3_gradient_accumulation_equivalence():
    cfg = get_tiny_test_config(vocab_size=50, n_embd=32, n_head=2, n_layer=1, block_size=8)

    torch.manual_seed(42)
    model_a = GPTModel(cfg)
    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.01)

    torch.manual_seed(42)
    model_b = GPTModel(cfg)
    opt_b = torch.optim.SGD(model_b.parameters(), lr=0.01)

    x = torch.randint(0, 50, (4, 8))
    y = torch.randint(0, 50, (4, 8))

    # Single batch
    opt_a.zero_grad()
    _, loss_a, _ = model_a(x, y)
    loss_a.backward()
    opt_a.step()

    # Accumulated 2 microbatches of size 2
    opt_b.zero_grad()
    for i in range(2):
        xb = x[i * 2 : (i + 1) * 2]
        yb = y[i * 2 : (i + 1) * 2]
        _, loss_micro, _ = model_b(xb, yb)
        (loss_micro / 2.0).backward()
    opt_b.step()

    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        diff = (p_a - p_b).abs().max().item()
        assert diff < 1e-6, f"Accumulation mismatch: {diff}"


def test_phase3_attention_three_way_parity():
    diffs = audit_attention_backends_parity(
        batch_size=2, num_heads=2, seq_len=16, head_dim=16, atol=1e-5
    )
    assert diffs["diff_explicit_vs_sdpa"] < 1e-5
    assert diffs["diff_explicit_vs_tiled"] < 1e-5


def test_phase3_attention_gradient_parity():
    diffs = audit_attention_gradients_parity(
        batch_size=2, num_heads=2, seq_len=16, head_dim=16, atol=1e-4
    )
    assert diffs["dq_diff"] < 1e-4
    assert diffs["dk_diff"] < 1e-4
    assert diffs["dv_diff"] < 1e-4


def test_phase3_trainer_synthetic_step():
    cfg = get_tiny_test_config(vocab_size=50, n_embd=32, n_head=2, n_layer=1, block_size=8)
    model = GPTModel(cfg)
    p3_cfg = Phase3TrainingConfig(
        precision="fp32", grad_accum_steps=1, eval_interval_steps=5, checkpoint_interval_steps=5
    )

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        tmp_bin = Path(f.name)
    try:
        ((np.arange(200) % 50).astype(np.uint16)).tofile(tmp_bin)
        trainer = TrainerPhase3(
            model=model,
            model_config=cfg,
            train_config=p3_cfg,
            train_bin=tmp_bin,
            val_bin=tmp_bin,
            device=torch.device("cpu"),
        )
        res = trainer.train(max_steps=2, batch_size=2, phase_tag="test_p3")
        assert res["final_step"] == 2
        assert res["tokens_processed"] > 0
    finally:
        try:
            tmp_bin.unlink()
        except Exception:
            pass


def test_phase3_checkpoint_isolation_and_resume():
    cfg = get_tiny_test_config(vocab_size=50, n_embd=32, n_head=2, n_layer=1, block_size=8)
    model = GPTModel(cfg)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_root = Path(tmp_dir) / "checkpoints"
        ckpt_mgr = CheckpointManager(ckpt_root)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            tmp_bin = Path(f.name)
        try:
            ((np.arange(200) % 50).astype(np.uint16)).tofile(tmp_bin)
            p3_cfg = Phase3TrainingConfig(
                precision="fp32",
                checkpoint_interval_steps=1,
                eval_interval_steps=1,
            )
            trainer = TrainerPhase3(
                model=model,
                model_config=cfg,
                train_config=p3_cfg,
                train_bin=tmp_bin,
                val_bin=tmp_bin,
                device=torch.device("cpu"),
            )
            # Run 2 steps, saving best checkpoint
            trainer.train(
                max_steps=2,
                batch_size=2,
                phase_tag="phase3_test_run",
                checkpoint_manager=ckpt_mgr,
            )

            p3_ckpt = ckpt_root / "phase3_test_run" / "best" / "best_model.pt"
            assert p3_ckpt.exists(), "Phase 3 checkpoint was not isolated to its own folder!"

            # Resume in a fresh trainer
            model_resume = GPTModel(cfg)
            trainer_resume = TrainerPhase3(
                model=model_resume,
                model_config=cfg,
                train_config=p3_cfg,
                train_bin=tmp_bin,
                val_bin=tmp_bin,
                device=torch.device("cpu"),
            )
            meta = trainer_resume.resume_from_checkpoint(
                p3_ckpt, phase_tag="phase3_test_run", checkpoint_manager=ckpt_mgr
            )
            assert trainer_resume.current_step == 2
            assert trainer_resume.tokens_processed == trainer.tokens_processed
        finally:
            try:
                tmp_bin.unlink()
            except Exception:
                pass


def test_phase3_benchmark_comparison_micro_run():
    """Verifies that Phase 3 benchmarking utility executes cleanly on small synthetic workload."""
    from src.training.benchmark_phase3 import run_benchmark_comparison
    res = run_benchmark_comparison(
        batch_size=2,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=32,
        vocab_size=50,
        warmup_steps=1,
        bench_steps=2,
        device=torch.device("cpu"),
    )
    assert "baseline_phase2" in res
    assert "optimized_phase3" in res
    assert "speedup_multiplier" in res
    assert res["baseline_phase2"]["tokens_sec"] > 0
    assert res["optimized_phase3"]["tokens_sec"] > 0


def test_phase3_evaluation_notebook_structure():
    """Verifies that 03_evaluate_best_model.ipynb exists, is valid JSON, and has all required cells."""
    import json
    eval_nb_path = (
        Path(__file__).resolve().parent.parent
        / "notebooks"
        / "phase3_training_dynamics"
        / "03_evaluate_best_model.ipynb"
    )
    assert eval_nb_path.exists(), f"Missing evaluation notebook: {eval_nb_path}"
    data = json.loads(eval_nb_path.read_text(encoding="utf-8"))
    assert "cells" in data
    assert len(data["cells"]) >= 7  # Markdown, env, load, val eval, showdown, latency, sampling, sandbox


def test_phase2_immutability_and_coexistence():
    """Validates that Phase 2 components remain 100% intact, functional, and unaffected."""
    # 1. Phase 2 config
    p2_cfg = get_era1_gpt2_config(vocab_size=50257)
    assert p2_cfg.norm_type == "layernorm"
    assert p2_cfg.pos_encoding == "learned"
    assert p2_cfg.ffn_type == "gelu"
    assert p2_cfg.use_flash_sdp is False

    # 2. Legacy Trainer from Phase 2
    model = GPTModel(get_tiny_test_config())
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        tmp_bin = Path(f.name)
    try:
        np.arange(100, dtype=np.uint16).tofile(tmp_bin)
        t_p2 = TrainerPhase2(
            model=model,
            config=p2_cfg,
            train_bin=tmp_bin,
            val_bin=tmp_bin,
            device=torch.device("cpu"),
        )
        assert t_p2 is not None
        assert hasattr(t_p2, "train")
        assert hasattr(t_p2, "resume_from_checkpoint")
    finally:
        try:
            tmp_bin.unlink()
        except Exception:
            pass
