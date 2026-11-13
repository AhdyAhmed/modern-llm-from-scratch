# `gpt-from-scratch` — Phase-by-Phase Notebook Architecture & Dependencies

This directory organizes all Colab GPU training, inference, and alignment workflows into **dedicated, self-contained phase directories**.

---

## 🗺️ Master Phase Roadmap & Dependency Graph

```mermaid
flowchart TD
    subgraph Foundation ["Phase 1: Foundation"]
        P1["phase1_foundation<br>• Verify Drive mount & cache<br>• Char & BPE tokenizers<br>• Memmap batching"]
    end

    subgraph Era1 ["Phase 2: Era 1 Baseline [COMPLETED]"]
        P2["phase2_gpt2_baseline<br>• Train 30M GPT-2 baseline from scratch<br>• Pre-LN LayerNorm & Learned Pos<br>• Produces: checkpoints/phase2_gpt2_baseline/"]
    end

    subgraph Era2 ["Phase 3: Scaling & Efficiency [COMPLETED]"]
        P3["phase3_training_dynamics<br>• FlashAttention / SDPA<br>• Mixed Precision BF16/FP16<br>• Speedup comparison vs. Phase 2"]
    end

    subgraph Era3 ["Phase 4: Modern Dense LLM Backbone [COMPLETED]"]
        P4["phase4_modern_dense<br>• RMSNorm + RoPE + SwiGLU + GQA<br>• Pre-trains Modern Dense Foundation Model<br>• Produces: checkpoints/phase4_modern_dense/"]
    end

    subgraph Serving ["Phase 5: High-Speed Inference Engine [COMPLETED]"]
        P5["phase5_inference_engine<br>• <b>DEPENDENCY: Requires Phase 4 (or Phase 2) Checkpoint</b><br>• KV Cache vs. Naive TTFT/ITL profiling<br>• INT8/INT4 Post-Training Quantization"]
    end

    subgraph Era4 ["Phase 6: Sparse MoE & Latent Attention [COMPLETED]"]
        P6["phase6_sparse_moe<br>• DeepSeekMoE (Shared + 8 Routed Experts)<br>• Dynamic Aux-Loss-Free Router Bias<br>• Record Val Loss 1.2909 (3.64 PPL)"]
    end

    subgraph Alignment ["Phase 7: Alignment & Reasoning (NEXT MILESTONE)"]
        P7["phase7_alignment_and_reasoning<br>• <b>DEPENDENCY: Requires Phase 4 (or Phase 6) Base Model</b><br>• Instruction-masked SFT & LoRA<br>• DPO preference tuning & GRPO reasoning"]
    end

    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 -.->|"Base Model Handoff"| P5
    P4 --> P6
    P4 -.->|"Base Model Handoff"| P7
```

---

## 📁 Directory Structure & Notebook Directory Index

| Phase Folder | Theme & Model Configuration | Included Notebooks | Prerequisites & Dependencies |
| :--- | :--- | :--- | :--- |
| **[`phase1_foundation/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase1_foundation)** | Infrastructure, Tokenizer & Cache Verification | `01_verify_pipeline_and_cache.ipynb` | None |
| **[`phase2_gpt2_baseline/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase2_gpt2_baseline)** | **Era 1 GPT-2 Baseline** (Pre-LN, Learned Pos, GELU MLP, Tied Weights) | `01_fresh_training.ipynb`<br>`02_resume_training.ipynb`<br>`03_evaluate_best_model.ipynb` | Phase 1 data pipeline |
| **[`phase3_training_dynamics/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase3_training_dynamics)** | **Era 2 Efficiency Upgrades** (FlashAttention SDPA, AMP, Fused AdamW) | `01_fresh_training.ipynb`<br>`02_resume_training.ipynb`<br>`03_evaluate_best_model.ipynb` | Phase 2 for throughput comparison |
| **[`phase4_modern_dense/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase4_modern_dense)** | **Era 3 Modern Dense LLM** (RMSNorm, RoPE, SwiGLU FFN, GQA, QK-Norm) | `01_fresh_training.ipynb`<br>`02_resume_training.ipynb`<br>`03_evaluate_best_model.ipynb` | Standalone pre-training; produces foundational weights for Phases 5 & 7 |
| **[`phase5_inference_engine/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase5_inference_engine)** | High-Speed Inference, KV-Cache Profiling & Weight Quantization | `01_kv_cache_and_quantization.ipynb` | **Strict Dependency**: Requires `checkpoints/phase4_modern_dense/best/best_model.pt` (or Phase 2) |
| **[`phase6_sparse_moe/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase6_sparse_moe)** | **Era 4 DeepSeek-Style MoE** (Shared + Routed SwiGLU Experts, Dynamic Router Bias) | `01_fresh_training.ipynb`<br>`02_resume_training.ipynb`<br>`03_evaluate_best_model.ipynb` | Compares against Phase 4 at iso-FLOPs; achieved record **Val Loss 1.2909 (3.64 PPL)** |
| **[`phase7_alignment_and_reasoning/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase7_alignment_and_reasoning)** | Post-Training Alignment (SFT, LoRA, DPO, GRPO Reasoning) | `01_sft_instruction_tuning.ipynb`<br>`02_dpo_and_grpo_reasoning.ipynb` | **Strict Dependency**: SFT requires Phase 4 base weights; DPO/GRPO require SFT model |
| **Root Evaluation** | Cross-Era Comparative Leaderboard | `evaluate_all_models.ipynb` | Scans any saved checkpoints in `checkpoints/` |

---

## 🎯 Which Phase and Day Are We In?

- **Phase 1 (Days 1–5: Foundation & Pipeline)**: **COMPLETED** (39/39 unit tests and 10/10 battery stress tests passed; drive caching verified).
- **Phase 2 (Days 6–10: Era 1 GPT-2 Baseline)**: **COMPLETED & EMPIRICALLY VALIDATED**
  - **Empirical Milestone**: 30M GPT-2 baseline pre-trained on TinyStories across **233,783,296 tokens** (14,269 steps) with cosine annealing ($6\text{e-}4 \to 6\text{e-}5$) and 20-batch validation.
  - **Best Checkpoint Metrics**: Validation Loss: **1.3903** | Perplexity (PPL): **4.02** (saved at step 13,000).
  - **Evaluation Suite**: Evaluated via `notebooks/phase2_gpt2_baseline/03_evaluate_best_model.ipynb` (mean val loss 1.3920 over 20 batches of size 64; fluent multi-prompt storytelling; greedy, balanced, and creative nucleus sampling; 4.77 ms/tok latency).
  - **Telemetry Dashboard**: Visualized at `docs/assets/phase2_gpt2_baseline_curves.png`.
- **Phase 3 (Days 11–15: Era 2 Training Dynamics & FlashAttention)**: **COMPLETED & EMPIRICALLY VALIDATED**
  - **Empirical Milestone**: 30M parameter model pre-trained on TinyStories across **212,992,000 tokens** (13,000 steps, 366.7 min) with FlashAttention SDPA, BF16 AMP, and Fused AdamW.
  - **Best Checkpoint Metrics**: Validation Loss: **1.4218** | Perplexity (PPL): **4.14** (saved at step 13,000). 20-batch post-training eval loss: **1.4183** (PPL: **4.13**).
  - **Inference Efficiency**: Profiled at **267.7 tokens/sec** (+28.1% speedup over Phase 2's 209.0 tok/s) with decode latency of **3.74 ms/token** (vs 4.77 ms/tok).
  - **Evaluation Suite**: Completed via `notebooks/phase3_training_dynamics/03_evaluate_best_model.ipynb` with greedy, balanced, and creative nucleus sampling.
  - **Telemetry Dashboard & Showdown**: Visualized at `docs/assets/phase3_training_dynamics_curves.png` and `docs/assets/phase2_gpt2_baseline_vs_phase3_training_dynamics.png`.
- **Phase 4 (Days 16–21: Era 3 Modern Dense LLM Backbone)**: **COMPLETED & EMPIRICALLY VALIDATED ON GPU**
  - **Trained Model**: 28.7M Parameter Modern Dense LLM (RMSNorm + RoPE + Gated SwiGLU FFN + GQA $H_{KV}=2$ + QK-Norm + FlashAttention SDPA).
  - **Empirical Milestone**: Pre-trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on GPU across **212,975,616 tokens** (8,666 steps, 61.4 min) with Adaptive VRAM Auto-Tuning (Batch 96, 24,576 tok/step).
  - **Record Metrics**: Best Validation Loss: **`1.3308`** | Perplexity (PPL): **`3.78`** (checkpoint saved at step 8,666). Post-training 20-batch val loss: **1.3307** (PPL: **3.78**).
  - **Training Throughput**: **`57,750 tokens/sec`** (+496% vs Phase 3's 9,681 tok/s, $6.0\times$ faster time-to-solution in 61.4 min vs 366.7 min).
  - **Evaluation Suite**: Completed via `notebooks/phase4_modern_dense/03_evaluate_best_model.ipynb` with 3-era comparative showdown table, multi-prompt generations, and greedy/balanced/creative sampling.
  - **Microbenchmarks**: Confirmed $3.0\times$ KV-cache memory bandwidth savings under GQA ($768\text{ KB}$ vs $2,304\text{ KB}$).
  - **Telemetry Dashboard & 3-Era Showdown**: Visualized at `docs/assets/phase4_modern_dense_curves.png`, `docs/assets/three_era_comparative_curves.png`, and `docs/assets/phase3_training_dynamics_vs_phase4_modern_dense.png`.
  - **Checkpoints**: Saved strictly to single-best checkpoint `checkpoints/phase4_modern_dense/best/best_model.pt` (345 MB).
- **Current Position**: **End of Day 21 (Phase 4 Complete) $\longrightarrow$ Advancing to Phase 5, Day 22 (High-Speed Inference Engine, Preallocated KV-Cache & Post-Training INT8 Quantization)**!

---

## 💾 Single-Best Model Checkpoint Strategy

All training phases enforce a streamlined **single-best checkpoint rule**:
- **Zero Redundant Files**: No `history/` snapshots and no `latest/` copies are written to disk.
- **Overwritten Only on Improvement**: Checkpoint saves are triggered exclusively when validation loss beats the all-time phase record:
  ```
  checkpoints/<phase_tag>/best/
  ├── best_model.pt          # Complete model weights, optimizer, and scaler state
  └── best_meta.json         # Best step count, val loss, val perplexity, tokens seen
  ```
- **Seamless Resuming**: All `02_resume_training.ipynb` notebooks load directly from `best_model.pt`. When resumed, training advances from the best recorded step and only saves when validation loss drops even further!

---

## ⚡ Unified Hardware-Adaptive VRAM Auto-Tuning Engine (`src/training/adaptive_vram.py`)

All previous (Phases 2, 3, 4) and upcoming (Phases 5, 6, 7) notebooks are fully integrated with our centralized hardware-adaptive VRAM auto-tuner:

```python
from src.training.adaptive_vram import get_adaptive_vram_config, format_vram_banner

vram_cfg = get_adaptive_vram_config(
    device=device,
    total_token_budget=TOTAL_TOKEN_BUDGET,
    block_size=256,
    model_family="dense",  # "dense", "dense_fp32", "moe", "sft", "dpo", "grpo"
    precision="bf16",
)
print(format_vram_banner(vram_cfg))
```

### Hardware Capability Tiers & Multi-Workload Saturation

| GPU Hardware Tier | Detected VRAM | Dense AMP (Phases 3, 4) | Dense FP32 (Phase 2) | Sparse MoE (Phase 6) | SFT (Phase 7) | DPO (Phase 7) | GRPO (Phase 7) | Inference Streams (Phase 5) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (H100 / A100-80G)** | $\ge 70\text{ GB}$ | $B=256, GA=1$ | $B=128, GA=1$ | $B=192, GA=1$ | $B=128, GA=1$ | $B=64, GA=2$ | $P=16, GA=2$ | 128 streams |
| **Tier 2 (A100-40GB)** | $\ge 35\text{ GB}$ | $B=128, GA=1$ | $B=96, GA=1$ | $B=96, GA=1$ | $B=64, GA=2$ | $B=32, GA=2$ | $P=8, GA=2$ | 64 streams |
| **Tier 3 (L4 24G / RTX 4090)** | $\ge 20\text{ GB}$ | $B=96, GA=1$ | $B=64, GA=1$ | $B=64, GA=1$ | $B=48, GA=2$ | $B=24, GA=2$ | $P=6, GA=2$ | 32 streams |
| **Tier 4 (T4 16GB / V100)** | $\ge 14\text{ GB}$ | $B=64, GA=1$ | $B=32, GA=2$ | $B=32, GA=2$ | $B=32, GA=2$ | $B=16, GA=4$ | $P=4, GA=4$ | 16 streams |
| **Tier 5 (8GB–12GB GPUs)** | $< 14\text{ GB}$ | $B=32, GA=2$ | $B=16, GA=4$ | $B=16, GA=4$ | $B=16, GA=4$ | $B=8, GA=4$ | $P=2, GA=4$ | 8 streams |
| **Tier 0 (CPU / Simulation)** | $0\text{ GB}$ | $B=16, GA=1$ | $B=16, GA=1$ | $B=16, GA=1$ | $B=8, GA=1$ | $B=4, GA=1$ | $P=2, GA=1$ | 4 streams |

- **Zero OOM Guarantee**: Automatically prevents CUDA out-of-memory crashes by scaling batch sizes and accumulation steps to fit available device memory.
- **Strict Iso-Token Parity**: Computes `target_steps = total_token_budget // tokens_per_step`, guaranteeing all phases compare against the exact same compute budget.
- **Manual Overrides**: Passing `user_batch_size` or `user_grad_accum` allows developers to set custom hyperparameters when desired.
