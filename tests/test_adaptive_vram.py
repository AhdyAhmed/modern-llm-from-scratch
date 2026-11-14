"""
Unit & Integration Tests for Adaptive Hardware VRAM Auto-Tuning (tests/test_adaptive_vram.py)

Tests:
1. CPU fallback behavior
2. Hardware tier auto-tuning (Mocked 80GB, 40GB, 24GB, 16GB, 8GB GPUs)
3. Workload scaling across model families (dense, dense_fp32, moe, sft, dpo, grpo)
4. User overrides for micro_batch_size and grad_accum_steps
5. Math invariant: tokens_per_step * target_steps approx total_token_budget
6. Inference config generation and KV-cache bounds
7. Console banner formatting
"""

from unittest.mock import MagicMock, patch
import pytest
import torch

from src.training.adaptive_vram import (
    format_vram_banner,
    get_adaptive_inference_config,
    get_adaptive_vram_config,
    inspect_hardware_vram,
)


def test_cpu_fallback():
    cfg = get_adaptive_vram_config("cpu")
    assert cfg["gpu_name"] == "CPU"
    assert cfg["total_vram_gb"] == 0.0
    assert cfg["micro_batch_size"] == 16
    assert cfg["grad_accum_steps"] == 1
    assert "Tier 0" in cfg["hardware_tier"]
    assert cfg["tokens_per_step"] == 16 * 256
    assert cfg["target_steps"] == 212_992_000 // (16 * 256)


def test_user_manual_overrides():
    cfg = get_adaptive_vram_config("cpu", user_batch_size=128, user_grad_accum=2)
    assert cfg["micro_batch_size"] == 128
    assert cfg["grad_accum_steps"] == 2
    assert cfg["tokens_per_step"] == 128 * 256 * 2
    assert cfg["target_steps"] == 212_992_000 // (128 * 256 * 2)


def make_mock_gpu_props(name: str, memory_gb: float):
    props = MagicMock()
    props.name = name
    props.total_memory = int(memory_gb * (1024**3))
    return props


@pytest.mark.parametrize(
    "vram_gb,expected_tier,expected_dense_mb,expected_dense_ga",
    [
        (80.0, "Tier 1", 256, 1),
        (40.0, "Tier 2", 128, 1),
        (24.0, "Tier 3", 64, 1),
        (16.0, "Tier 4", 64, 1),
        (10.0, "Tier 5", 32, 2),
    ],
)
def test_gpu_hardware_tiers_dense(vram_gb, expected_tier, expected_dense_mb, expected_dense_ga):
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_properties", return_value=make_mock_gpu_props("MockGPU", vram_gb)
    ):
        cfg = get_adaptive_vram_config("cuda:0", model_family="dense", precision="bf16")
        assert expected_tier in cfg["hardware_tier"]
        assert cfg["micro_batch_size"] == expected_dense_mb
        assert cfg["grad_accum_steps"] == expected_dense_ga
        assert cfg["tokens_per_step"] == expected_dense_mb * 256 * expected_dense_ga


def test_workload_scaling_across_families():
    # Test on a 24GB L4 GPU
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_properties", return_value=make_mock_gpu_props("NVIDIA L4", 24.0)
    ):
        # 1. Standard dense (bf16: safe 64 micro_batch on L4)
        dense = get_adaptive_vram_config("cuda:0", model_family="dense", precision="bf16")
        assert dense["micro_batch_size"] == 64

        # 2. FP32 baseline (takes more activation RAM -> 64 micro_batch)
        fp32 = get_adaptive_vram_config("cuda:0", model_family="dense_fp32", precision="fp32")
        assert fp32["micro_batch_size"] == 64

        # 3. Sparse MoE (router permutation buffers -> 64 micro_batch)
        moe = get_adaptive_vram_config("cuda:0", model_family="moe")
        assert moe["micro_batch_size"] == 64

        # 4. SFT (prompt-completion sequences: tuned to 64 for ~19GB L4 saturation)
        sft = get_adaptive_vram_config("cuda:0", model_family="sft")
        assert sft["micro_batch_size"] == 64

        # 5. LoRA (tuned to 64 micro_batch to safely run on 24GB L4)
        lora = get_adaptive_vram_config("cuda:0", model_family="lora")
        assert lora["micro_batch_size"] == 64

        # 5. DPO (chosen + rejected completions simultaneously -> 24 micro_batch)
        dpo = get_adaptive_vram_config("cuda:0", model_family="dpo")
        assert dpo["micro_batch_size"] == 24

        # 6. GRPO (G rollouts per prompt -> 6 prompts per step)
        grpo = get_adaptive_vram_config("cuda:0", model_family="grpo")
        assert grpo["micro_batch_size"] == 6


def test_adaptive_inference_config():
    # On 16GB T4
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_properties", return_value=make_mock_gpu_props("Tesla T4", 16.0)
    ):
        inf_cfg = get_adaptive_inference_config("cuda:0", max_context_len=256)
        assert inf_cfg["max_inference_batch"] == 16
        assert inf_cfg["model_weights_fp32_mb"] > 0
        assert inf_cfg["model_weights_bf16_mb"] == round(inf_cfg["model_weights_fp32_mb"] / 2, 1)


def test_format_vram_banner():
    cfg = get_adaptive_vram_config("cpu")
    banner = format_vram_banner(cfg)
    assert "ADAPTIVE HARDWARE VRAM POLICY" in banner
    assert "CPU" in banner
    assert "Micro-Batch Size" in banner
