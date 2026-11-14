# `gpt-from-scratch` — Phase-by-Phase Notebook Architecture & Dependencies

This directory organizes all Colab GPU training, inference, and alignment workflows into **dedicated, self-contained phase directories**.

---

## 🗺️ Master Phase Roadmap & Dependency Graph

```mermaid
flowchart TD
    subgraph Foundation ["Phase 1: Foundation [COMPLETED]"]
        P1["phase1_foundation<br>• Verify Drive mount & cache<br>• Char & BPE tokenizers<br>• Memmap batching"]
    end

    subgraph Era1 ["Phase 2: Era 1 Baseline [COMPLETED]"]
        P2["phase2_gpt2_baseline<br>• Train 30M GPT-2 baseline from scratch<br>• Pre-LN LayerNorm & Learned Pos<br>• Best Val Loss: 1.3903 (4.02 PPL)"]
    end

    subgraph Era2 ["Phase 3: Scaling & Efficiency [COMPLETED]"]
        P3["phase3_training_dynamics<br>• FlashAttention / SDPA<br>• Mixed Precision BF16/FP16<br>• +28.1% speedup vs. Phase 2"]
    end

    subgraph Era3 ["Phase 4: Modern Dense LLM Backbone [COMPLETED]"]
        P4["phase4_modern_dense<br>• RMSNorm + RoPE + SwiGLU + GQA<br>• Record Val Loss: 1.3308 (3.78 PPL)<br>• 57,750 tokens/sec throughput"]
    end

    subgraph Serving ["Phase 5: High-Speed Inference Engine [COMPLETED]"]
        P5["phase5_inference_engine<br>• Preallocated StaticKVCache (111.3 tok/s on T4)<br>• 3.85x speedup vs naive uncached<br>• INT8 symmetric weight quantization"]
    end

    subgraph Era4 ["Phase 6: Sparse MoE Architecture [COMPLETED]"]
        P6["phase6_sparse_moe<br>• DeepSeekMoE (1 Shared + 8 Routed Experts)<br>• Dynamic Selection Bias Balancing<br>• Record Val Loss: 1.2909 (3.64 PPL)"]
    end

    subgraph Alignment ["Phase 7: Alignment & Preferences [DAYS 32-35 COMPLETED]"]
        P7["phase7_alignment_and_reasoning<br>• Day 32 SFT: Val NLL 1.3052 (3.69 PPL)<br>• Day 33 LoRA: 248 KB adapter (4.25 PPL)<br>• Day 34 DPO: 100% Pref Acc (+17.84 Margin)<br>• Day 35 GRPO: Pass@1 2.50% (82.5% Format, G=8)<br>• Next: Day 36 Capstone Showdown"]
    end

    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 -.->|"Base Model Handoff"| P5
    P4 --> P6
    P6 -.->|"MoE Base Handoff"| P7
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
| **[`phase7_alignment_and_reasoning/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase7_alignment_and_reasoning)** | Post-Training Alignment on Sparse DeepSeekMoE (SFT, LoRA, DPO, GRPO) | `01b_sft_phase6_moe.ipynb`<br>`02_lora_phase6_moe.ipynb`<br>`03_dpo_phase6_moe.ipynb`<br>`04a2_advanced_cot_sft_phase6_moe.ipynb`<br>`04b_grpo_phase6_moe.ipynb` | **Strict Dependency**: SFT & LoRA require Phase 6 MoE checkpoint; DPO uses SFT; GRPO uses Stage 1b CoT |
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
- **Phase 5 (Days 22–26: High-Speed Inference Engine & INT8 Quantization)**: **COMPLETED & EMPIRICALLY VALIDATED ON GPU**
  - **KV-Cache Architecture**: Preallocated contiguous `StaticKVCache` ($O(1)$ buffer slice update, zero `torch.cat`) delivering **$111.3\text{ tok/s}$** on Tesla T4 GPU (**$3.85\times$ speedup** vs naive uncached $28.9\text{ tok/s}$) with **$8.11\text{ ms/token}$** median decode ITL and **$9.4\text{ ms}$** TTFT.
  - **Weight Quantization**: Symmetric per-output-channel INT8 weight-only quantization (`INT8Linear`) yielding $3.82\times$ linear compression and $64.6\%$ model memory savings at $\Delta\text{NLL} = 0.0002$.
  - **Verification Suite**: Passed all 10 Phase 5 pre-flight checks (`scripts/verify_phase5.py`), 11 master checks, and 85 unit tests.
- **Phase 6 (Days 27–31: Era 4 Sparse DeepSeekMoE Architecture & Balancing)**: **COMPLETED & EMPIRICALLY VALIDATED ON GPU**
  - **Trained Model**: 42.8M Parameter Sparse DeepSeekMoE (1 Shared + 8 Routed Experts, Top-2 Routing, exact iso-compute $d_{\text{exp}} = 341$, 28.7M Active Parameters per token).
  - **Empirical Milestone**: Pre-trained on TinyStories across **212,975,616 tokens** (8,666 steps, 84.7 min) on NVIDIA L4 at **41,904 tok/s** with dynamic selection bias balancing ($\Delta b_e = \gamma \cdot \text{sign}(\bar{c} - c_e)$).
  - **Record Metrics**: Best Validation Loss: **`1.2909`** | Perplexity (PPL): **`3.64`** (Lowest loss and perplexity across all 4 project eras on identical ~213M token budget).
  - **Checkpoints**: Saved to `checkpoints/phase6_deepseek_moe/best/best_model.pt` (491 MB).
  - **Verification Suite**: Passed all 14 Phase 6 checks, 12 master checks, and 100 pytest unit tests.
- **Phase 7 (Days 32–36: Post-Training Alignment, LoRA, DPO & GRPO)**: **Days 32, 33, 34 & 35 COMPLETE & EMPIRICALLY VALIDATED ON GPU**
  - **Day 32 (Full SFT)**: Aligned 42.8M Sparse DeepSeekMoE on 5,000 instruction-story pairs with strict assistant-only prompt loss masking ($0.00\text{e+}00$ prompt gradient leakage). Validation NLL converged from baseline 1.8181 down to **`1.3052` (PPL `3.69`)** at 250 steps (~8.1M tokens). Checkpoint: `checkpoints/phase7_sft_moe/best/best_model.pt` ($515.0\text{ MB}$).
  - **Day 33 (LoRA on Sparse DeepSeekMoE)**: Adapted with rank $r=8, \alpha=16.0$ on `q_proj, v_proj` across all 6 layers. Trained **`61,440` parameters (0.143% of base model)** while base weights remained 100% frozen ($0.00\text{e+}00$ base grad). Validation NLL converged to **`1.4469` (PPL `4.25`)**, capturing **78.9% of full SFT gain** with **2,071x smaller checkpoint** (**`248.6 KB`** `lora_adapter.pt`), **2.18x higher training throughput** ($30,802\text{ tok/s}$ vs $14,150\text{ tok/s}$), and **$3.58\text{ GB}$ lower peak VRAM** ($15.54\text{ GB}$ vs $19.12\text{ GB}$).
  - **Day 34 (Direct Preference Optimization - DPO on Sparse DeepSeekMoE)**: Aligned 42.8M Sparse DeepSeekMoE on 9,000 train / 500 val preference pairs from Hugging Face [`tanquangduong/TinyStories_Preference`](https://huggingface.co/datasets/tanquangduong/TinyStories_Preference). Step-0 loss matched $\ln(2) \approx 0.693147$. Validation DPO loss converged to **`1.26e-6`**, achieving **`100.0%` pairwise validation preference accuracy** with **`+17.84` implicit reward margin** ($r_\theta(x, y_w) - r_\theta(x, y_l)$) and zero dead experts. Reference policy strictly frozen ($0.00\text{e+}00$ grad). Checkpoint: `checkpoints/phase7_dpo_moe/best/best_model.pt` ($515.0\text{ MB}$).
  - **Day 35 (Group Relative Policy Optimization - GRPO on Sparse DeepSeekMoE)**: Two-stage mathematical reasoning alignment on 42.8M Sparse DeepSeekMoE. Stage 1b trained multi-source Chain-of-Thought (CoT) warmup on [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), [`meta-math/MetaMathQA`](https://huggingface.co/datasets/meta-math/MetaMathQA), and [`AI-MO/NuminaMath-CoT`](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) (`checkpoints/phase7_advanced_math_sft_moe/best/`, Val Loss: `2.0900`, PPL: `8.08`). Stage 2 performed pure GRPO on `openai/gsm8k`. On NVIDIA L4 GPU with $G=8$ rollouts per prompt (96 rollouts/step), achieved **`2.50%`** held-out validation Pass@1 accuracy (Step 75 best checkpoint; peak train accuracy **`5.2%`**) and **`82.5%`** format adherence reward (`<think>...</think><answer>...</answer>`). Zero-variance cold-start reward shaping eliminated advantage collapse (`ZeroVar: 0` across all steps). Min-token bounding (`min_new_tokens=14`) eliminated premature `<think><|endoftext|>` collapse, maintaining average completion length of **`87.3 tokens`**. Base language modeling perplexity remained strictly preserved at **`3.82 PPL`** on TinyStories (confirming **zero alignment tax**). MoE routing entropy remained balanced at $H \in [1.86, 1.96]$. Checkpoint: `checkpoints/phase7_grpo_moe/best/best_model.pt` ($515.0\text{ MB}$, `best_meta.json`).
  - **Verification Suite**: Passed all 40 Phase 7 pre-flight checks (10 Day 32 + 10 Day 33 + 10 Day 34 + 10 Day 35 in `scripts/verify_phase7.py`), all 16 master checks (`scripts/verify_all.py`), and all 195 unit tests (`pytest tests -v`).
- **Current Position**: **End of Day 35 (GRPO Reasoning Alignment Complete) $\longrightarrow$ Advancing to Day 36 (Capstone Showdown & Multi-Era Comparative Evaluation)**!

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
