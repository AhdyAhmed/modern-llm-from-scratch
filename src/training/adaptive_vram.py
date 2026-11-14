"""
Adaptive Hardware VRAM Auto-Tuning Engine (src/training/adaptive_vram.py)

Dynamically inspects the available compute device (NVIDIA GPU VRAM or CPU),
identifies the hardware capability tier, and calculates the optimal micro-batch size,
gradient accumulation steps, and target step ceiling to maximize throughput and
VRAM saturation without exceeding memory capacity or triggering Out-Of-Memory (OOM) errors.

Supports multiple workload regimes:
- "dense" (Era 2 / Era 3 Modern Dense with AMP: Phase 3, Phase 4)
- "dense_fp32" (Era 1 GPT-2 Baseline without AMP: Phase 2)
- "moe" (Era 4 Sparse DeepSeekMoE with Shared + Routed Experts: Phase 6)
- "sft" (Post-Training Supervised Fine-Tuning: Phase 7)
- "dpo" (Direct Preference Optimization with Chosen + Rejected pairs: Phase 7)
- "grpo" (Group Relative Policy Optimization with G rollouts per prompt: Phase 7)
- "inference" (Serving & KV-Cache allocation: Phase 5)
"""

from typing import Any, Dict, Optional, Tuple, Union
import torch


def inspect_hardware_vram(device: Union[torch.device, str]) -> Tuple[str, float]:
    """
    Inspects device properties and returns (gpu_name, total_vram_gb).
    Falls back gracefully to CPU if CUDA is unavailable.
    """
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(dev)
        total_vram_gb = gpu_props.total_memory / (1024**3)
        gpu_name = gpu_props.name
        return gpu_name, round(total_vram_gb, 2)
    return "CPU", 0.0


def get_adaptive_vram_config(
    device: Union[torch.device, str],
    total_token_budget: int = 212_992_000,
    block_size: int = 256,
    model_family: str = "dense",
    precision: str = "bf16",
    user_batch_size: Optional[int] = None,
    user_grad_accum: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Dynamically inspects available GPU VRAM and computes optimal micro-batch size,
    gradient accumulation steps, and target step ceiling to fully saturate available VRAM.

    Hardware Tiers (for standard 30M dense model with AMP):
    - Tier 1 (>= 70GB, e.g. A100-80GB, H100):  micro_batch = 256 (65,536 tok/step, 3,250 steps)
    - Tier 2 (>= 35GB, e.g. A100-40GB):        micro_batch = 128 (32,768 tok/step, 6,500 steps)
    - Tier 3 (>= 20GB, e.g. L4 24GB, RTX 4090): micro_batch = 64  (safe ceiling on 24GB VRAM preventing OOM, tested on L4)
    - Tier 4 (>= 14GB, e.g. T4 16GB, V100 16GB): micro_batch = 64  (16,384 tok/step, 13,000 steps)
    - Tier 5 (< 14GB, e.g. 8GB - 12GB GPUs):   micro_batch = 32, grad_accum = 2 (16,384 tok/step)
    - CPU:                                     micro_batch = 16, grad_accum = 1

    Workload Adjustments:
    - "dense_fp32": FP32 activations take 2x memory; scales down micro-batch accordingly.
    - "moe": Sparse MoE routing permutation buffers take extra memory; scales safely.
    - "sft": Supervised fine-tuning on prompt-completion sequences.
    - "dpo": Pairs of (chosen, rejected) run simultaneously (2x memory footprint).
    - "grpo": Group rollouts (G completions per prompt).
    """
    gpu_name, total_vram_gb = inspect_hardware_vram(device)
    fam = model_family.lower()
    prec = precision.lower()

    if total_vram_gb >= 70.0:
        tier_label = "Tier 1 (>=70GB: A100-80GB / H100)"
        if fam in ("dense_fp32", "fp32") or prec == "fp32":
            default_micro_batch, default_grad_accum = 128, 1
        elif fam == "moe":
            default_micro_batch, default_grad_accum = 192, 1
        elif fam == "dpo":
            default_micro_batch, default_grad_accum = 64, 2
        elif fam == "grpo":
            default_micro_batch, default_grad_accum = 16, 2
        elif fam in ("sft", "lora"):
            default_micro_batch, default_grad_accum = 128, 1
        else:  # dense
            default_micro_batch, default_grad_accum = 256, 1

    elif total_vram_gb >= 35.0:
        tier_label = "Tier 2 (>=35GB: A100-40GB)"
        if fam in ("dense_fp32", "fp32") or prec == "fp32":
            default_micro_batch, default_grad_accum = 96, 1
        elif fam == "moe":
            default_micro_batch, default_grad_accum = 96, 1
        elif fam == "dpo":
            default_micro_batch, default_grad_accum = 32, 2
        elif fam == "grpo":
            default_micro_batch, default_grad_accum = 8, 2
        elif fam in ("sft", "lora"):
            default_micro_batch, default_grad_accum = 96, 2
        else:
            default_micro_batch, default_grad_accum = 128, 1

    elif total_vram_gb >= 20.0:
        tier_label = "Tier 3 (>=20GB: L4 24GB / RTX 4090 / A5000)"
        if fam in ("dense_fp32", "fp32") or prec == "fp32":
            default_micro_batch, default_grad_accum = 64, 1
        elif fam == "moe":
            default_micro_batch, default_grad_accum = 64, 1
        elif fam == "dpo":
            default_micro_batch, default_grad_accum = 24, 2
        elif fam == "grpo":
            default_micro_batch, default_grad_accum = 6, 2
        elif fam in ("sft", "lora"):
            default_micro_batch, default_grad_accum = 64, 2
        else:
            default_micro_batch, default_grad_accum = 64, 1

    elif total_vram_gb >= 14.0:
        tier_label = "Tier 4 (>=14GB: T4 16GB / V100 16GB)"
        if fam in ("dense_fp32", "fp32") or prec == "fp32":
            default_micro_batch, default_grad_accum = 32, 2
        elif fam == "moe":
            default_micro_batch, default_grad_accum = 32, 2
        elif fam == "dpo":
            default_micro_batch, default_grad_accum = 16, 4
        elif fam == "grpo":
            default_micro_batch, default_grad_accum = 4, 4
        elif fam in ("sft", "lora"):
            default_micro_batch, default_grad_accum = 32, 2
        else:
            default_micro_batch, default_grad_accum = 64, 1

    elif total_vram_gb > 0.0:
        tier_label = "Tier 5 (<14GB: Consumer GPU / Small VRAM)"
        if fam in ("dense_fp32", "fp32") or prec == "fp32":
            default_micro_batch, default_grad_accum = 16, 4
        elif fam == "moe":
            default_micro_batch, default_grad_accum = 16, 4
        elif fam == "dpo":
            default_micro_batch, default_grad_accum = 8, 4
        elif fam == "grpo":
            default_micro_batch, default_grad_accum = 2, 4
        elif fam in ("sft", "lora"):
            default_micro_batch, default_grad_accum = 16, 4
        else:
            default_micro_batch, default_grad_accum = 32, 2

    else:
        tier_label = "Tier 0 (CPU / Simulation)"
        default_micro_batch = user_batch_size or 16
        default_grad_accum = user_grad_accum or 1

    # Apply user overrides if specified
    micro_batch = user_batch_size if user_batch_size is not None else default_micro_batch
    grad_accum = user_grad_accum if user_grad_accum is not None else default_grad_accum

    tokens_per_step = micro_batch * block_size * grad_accum
    target_steps = max(1, total_token_budget // tokens_per_step)

    return {
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "hardware_tier": tier_label,
        "model_family": fam,
        "precision": prec,
        "micro_batch_size": micro_batch,
        "grad_accum_steps": grad_accum,
        "tokens_per_step": tokens_per_step,
        "target_steps": target_steps,
        "total_tokens": target_steps * tokens_per_step,
    }


def get_adaptive_inference_config(
    device: Union[torch.device, str],
    max_context_len: int = 256,
    model_params_count: int = 28_741_632,
) -> Dict[str, Any]:
    """
    Computes safe inference batch sizes and KV-cache preallocation bounds
    based on detected device memory.
    """
    gpu_name, total_vram_gb = inspect_hardware_vram(device)

    if total_vram_gb >= 70.0:
        max_batch = 128
        tier = "Tier 1 (>=70GB)"
    elif total_vram_gb >= 35.0:
        max_batch = 64
        tier = "Tier 2 (>=35GB)"
    elif total_vram_gb >= 20.0:
        max_batch = 32
        tier = "Tier 3 (>=20GB)"
    elif total_vram_gb >= 14.0:
        max_batch = 16
        tier = "Tier 4 (>=14GB)"
    elif total_vram_gb > 0.0:
        max_batch = 8
        tier = "Tier 5 (<14GB)"
    else:
        max_batch = 4
        tier = "Tier 0 (CPU)"

    # Estimate model weights in FP32 / BF16 / INT8
    weights_fp32_mb = (model_params_count * 4) / (1024**2)
    weights_bf16_mb = (model_params_count * 2) / (1024**2)
    weights_int8_mb = (model_params_count * 1) / (1024**2)

    return {
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "hardware_tier": tier,
        "max_inference_batch": max_batch,
        "max_context_len": max_context_len,
        "model_weights_fp32_mb": round(weights_fp32_mb, 1),
        "model_weights_bf16_mb": round(weights_bf16_mb, 1),
        "model_weights_int8_mb": round(weights_int8_mb, 1),
    }


def get_adaptive_alignment_config(
    device: Union[torch.device, str],
    method: str = "sft",
    user_batch_size: Optional[int] = None,
    user_grad_accum: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes optimal batch size and accumulation steps for post-training alignment
    methods ('sft', 'dpo', or 'grpo') based on available GPU VRAM.
    """
    return get_adaptive_vram_config(
        device=device,
        model_family=method,
        user_batch_size=user_batch_size,
        user_grad_accum=user_grad_accum,
    )


def format_vram_banner(cfg: Dict[str, Any]) -> str:
    """Formats an informative console banner displaying VRAM configuration."""
    gpu = cfg.get("gpu_name", "Unknown")
    vram = cfg.get("total_vram_gb", 0.0)
    tier = cfg.get("hardware_tier", "Unknown")
    mb = cfg.get("micro_batch_size", 0)
    ga = cfg.get("grad_accum_steps", 1)
    tps = cfg.get("tokens_per_step", 0)
    steps = cfg.get("target_steps", 0)
    tokens = cfg.get("total_tokens", 0)
    fam = cfg.get("model_family", "dense")
    prec = cfg.get("precision", "bf16")

    lines = [
        "=" * 76,
        f">>> ADAPTIVE HARDWARE VRAM POLICY: {gpu} ({vram} GB) | {tier}",
        f"  - Workload / Model Family: {fam.upper()} (Precision: {prec.upper()})",
        f"  - Micro-Batch Size:        {mb} sequences",
        f"  - Gradient Accumulation:   {ga} step(s)",
        f"  - Effective Tokens / Step: {tps:,} tokens/step",
        f"  - Target Training Steps:   {steps:,} steps ({tokens:,} total tokens)",
        "=" * 76,
    ]
    return "\n".join(lines)
