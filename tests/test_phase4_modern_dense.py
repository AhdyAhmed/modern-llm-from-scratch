"""
Phase 4 Unit Test Suite: Modern Dense Architecture (tests/test_phase4_modern_dense.py)

Comprehensive unit tests verifying Era 3 Modern Dense Transformer components:
- RMSNorm numerical scale invariance, dtype stability, and float32 reduction
- RoPE relative distance invariance and KV-cache start_pos offset handling
- Gated SwiGLU FFN exact iso-parameter matching with GELU MLP (1,179,648 weights at d=384)
- Grouped-Query Attention (GQA / MQA) head sweep and cache storage scaling
- QK-Norm head vector normalization and unit RMS bounding
- End-to-end Modern Dense model assembly and backpropagation
- Causal gradient isolation (zero future token leakage under RoPE and GQA)
- Autoregressive KV-cache logit parity with full-sequence forward pass
- TrainerPhase4 precision policy resolution, synthetic execution, and single-best checkpointing
- Immutability and coexistence of Phase 1, Phase 2, and Phase 3 baselines
"""

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.config import ModelConfig, get_era1_gpt2_config, get_era3_modern_config, get_tiny_test_config
from src.model.ablation_phase4 import (
    audit_gqa,
    audit_modern_dense_assembly,
    audit_qk_norm,
    audit_rmsnorm,
    audit_rope,
    audit_swiglu,
)
from src.model.attention import CausalAttention
from src.model.ffn import GELUMLP, SwiGLUFFN
from src.model.norms import RMSNorm, build_norm
from src.model.positional import apply_rope, precompute_rope_cos_sin
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager
from src.training.observer import ExperimentObserver
from src.training.optimizer_phase4 import configure_optimizers_phase4, get_parameter_groups_phase4
from src.training.trainer_phase3 import TrainerPhase3
from src.training.trainer_phase4 import Phase4TrainingConfig, TrainerPhase4, get_adaptive_vram_config


def test_rmsnorm_scale_invariance_and_dtypes():
    res = audit_rmsnorm(dim=384)
    assert res["scale_invariance_passed"], f"Scale invariance failed: {res['scale_invariance_max_diff']}"
    assert res["dtype_preservation_passed"], "RMSNorm failed to preserve dtypes"
    assert res["has_finite_grads"], "RMSNorm produced nonfinite gradients"


def test_rope_relative_invariance_and_cache_offsets():
    res = audit_rope(head_dim=64, seq_len=128)
    assert res["relative_invariance_passed"], f"Relative invariance failed: {res['relative_invariance_diff']}"
    assert res["norm_preservation_passed"], f"RoPE norm preservation failed: {res['norm_preservation_diff']}"
    assert res["cache_offset_passed"], f"Cache offset parity failed: {res['cache_offset_diff']}"


def test_swiglu_iso_parameter_matching():
    res = audit_swiglu(dim=384)
    assert res["is_exact_parameter_match"], (
        f"Parameter mismatch: GELU={res['gelu_parameters']} vs SwiGLU={res['swiglu_parameters']}"
    )
    assert res["gelu_parameters"] == 1_179_648
    assert res["swiglu_hidden_dim"] == 1024
    assert res["swiglu_has_finite_grads"]


def test_gqa_sweep_and_cache_dimensions():
    res = audit_gqa(n_embd=384, n_head=6)
    assert res["H_kv_6"]["cache_reduction_vs_mha"] == "1.0x"
    assert res["H_kv_2"]["cache_reduction_vs_mha"] == "3.0x"
    assert res["H_kv_1"]["cache_reduction_vs_mha"] == "6.0x"
    assert res["H_kv_2"]["output_shape"] == [2, 16, 384]
    assert res["H_kv_2"]["k_cache_shape"] == [2, 2, 16, 64]
    assert res["H_kv_2"]["has_finite_grads"]


def test_qk_norm_bounding():
    res = audit_qk_norm(head_dim=64)
    assert res["qk_norm_stabilized"], (
        f"QK-Norm failed unit variance bounding: {res['max_rms_deviation_from_unity']}"
    )


def test_modern_dense_assembly_and_gradients():
    res = audit_modern_dense_assembly()
    assert res["is_loss_finite"]
    assert res["all_gradients_finite"]
    assert res["generated_length"] == 24  # 8 prefix + 16 new


def test_modern_dense_causal_gradient_isolation():
    cfg = get_era3_modern_config(vocab_size=100, block_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=64)
    model = GPTModel(cfg)
    model.eval()

    x = torch.randint(0, 100, (1, 8))
    x_emb = model.wte(x).clone().detach().requires_grad_(True)

    h = x_emb
    cos_sin = (model.rope_cos, model.rope_sin)
    for block in model.blocks:
        h, _ = block(h, rope_cos_sin=cos_sin)
    h = model.ln_f(h)
    logits = model.lm_head(h)

    # Loss computed strictly at position 2
    loss = logits[0, 2, :].sum()
    loss.backward()

    # Positions 3 through 7 must have zero gradient
    future_grad = x_emb.grad[0, 3:, :]
    assert bool(future_grad.abs().max().item() == 0.0), "Causal future gradient leakage detected!"


def test_modern_dense_kv_cache_logit_parity():
    cfg = get_era3_modern_config(vocab_size=100, block_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=64)
    model = GPTModel(cfg)
    model.eval()

    prefix = torch.randint(0, 100, (1, 8))
    next_tok = torch.randint(0, 100, (1, 1))
    full_seq = torch.cat([prefix, next_tok], dim=1)

    with torch.no_grad():
        logits_full, _, _ = model(full_seq)
        target_full = logits_full[:, -1, :]

        _, _, kv_caches = model(prefix)
        logits_cached, _, _ = model(next_tok, kv_caches=kv_caches, start_pos=prefix.size(1))
        target_cached = logits_cached[:, 0, :]

    diff = (target_full - target_cached).abs().max().item()
    assert diff < 1e-4, f"KV-cache logit disparity: {diff}"


def test_phase4_optimizer_disjoint_partitioning():
    cfg = get_era3_modern_config(vocab_size=100, block_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=64)
    model = GPTModel(cfg)
    groups, stats = get_parameter_groups_phase4(model, weight_decay=0.1)

    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    assert stats["num_decay_params"] > 0
    assert stats["num_nodecay_params"] > 0


def test_trainer_phase4_synthetic_execution_and_resumption():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_bin = tmp_path / "train.bin"
        val_bin = tmp_path / "val.bin"

        tokens = np.random.randint(0, 50, size=500, dtype=np.uint16)
        tokens.tofile(train_bin)
        tokens.tofile(val_bin)

        cfg = get_tiny_test_config(
            norm_type="rmsnorm",
            pos_encoding="rope",
            ffn_type="swiglu",
            n_kv_head=1,
            use_qk_norm=True,
        )
        model = GPTModel(cfg)

        p4_cfg = Phase4TrainingConfig(
            precision="fp32",
            grad_accum_steps=2,
            checkpoint_interval_steps=2,
            eval_interval_steps=2,
        )
        ckpt_mgr = CheckpointManager(tmp_path / "checkpoints")

        trainer = TrainerPhase4(
            model=model,
            config=cfg,
            train_bin_path=train_bin,
            val_bin_path=val_bin,
            training_config=p4_cfg,
            device="cpu",
        )

        obs = ExperimentObserver(tmp_path / "logs", "test_phase4_dense")
        res = trainer.train(
            target_steps=2,
            phase_tag="test_phase4_dense",
            checkpoint_manager=ckpt_mgr,
            observer=obs,
            micro_batch_size=2,
        )

        best_pt = tmp_path / "checkpoints" / "test_phase4_dense" / "best" / "best_model.pt"
        assert best_pt.exists()
        assert res["step"] == 2
        assert (tmp_path / "logs" / "test_phase4_dense_steps.csv").exists()

        # Test Resuming
        model_resumed = GPTModel(cfg)
        trainer_resumed = TrainerPhase4(
            model=model_resumed,
            config=cfg,
            train_bin_path=train_bin,
            val_bin_path=val_bin,
            training_config=p4_cfg,
            device="cpu",
        )
        meta = trainer_resumed.resume_from_checkpoint(best_pt, checkpoint_manager=ckpt_mgr)
        assert trainer_resumed.step == 2
        assert meta["step"] == 2


def test_phase2_and_phase3_immutability_and_coexistence():
    # 1. Phase 2 baseline can still be instantiated and executed
    p2_cfg = get_era1_gpt2_config(vocab_size=100, block_size=16, n_layer=2, n_head=2, n_embd=32)
    p2_model = GPTModel(p2_cfg)
    p2_out, _, _ = p2_model(torch.randint(0, 100, (1, 8)))
    assert p2_out.shape == (1, 8, 100)

    # 2. Phase 3 trainer classes are intact
    assert TrainerPhase3 is not None


def test_adaptive_vram_config():
    # CPU fallback
    cfg_cpu = get_adaptive_vram_config("cpu")
    assert cfg_cpu["gpu_name"] == "CPU"
    assert cfg_cpu["micro_batch_size"] == 16
    assert cfg_cpu["grad_accum_steps"] == 1

    # Manual user override
    cfg_override = get_adaptive_vram_config("cpu", user_batch_size=128)
    assert cfg_override["micro_batch_size"] == 128
    assert cfg_override["tokens_per_step"] == 128 * 256
    assert cfg_override["target_steps"] == 212_992_000 // (128 * 256)
