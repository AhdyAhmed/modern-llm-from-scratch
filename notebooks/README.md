# `gpt-from-scratch` — Phase-by-Phase Notebook Architecture & Dependencies

This directory organizes all Colab GPU training, inference, and alignment workflows into **dedicated, self-contained phase directories**.

---

## 🗺️ Master Phase Roadmap & Dependency Graph

```mermaid
flowchart TD
    subgraph Foundation ["Phase 1: Foundation"]
        P1["phase1_foundation<br>• Verify Drive mount & cache<br>• Char & BPE tokenizers<br>• Memmap batching"]
    end

    subgraph Era1 ["Phase 2: Era 1 Baseline (CURRENT STARTING POINT)"]
        P2["phase2_gpt2_baseline<br>• Train 30M GPT-2 baseline from scratch<br>• Pre-LN LayerNorm & Learned Pos<br>• Produces: checkpoints/phase2_gpt2_baseline/"]
    end

    subgraph Era2 ["Phase 3: Scaling & Efficiency"]
        P3["phase3_training_dynamics<br>• FlashAttention / SDPA<br>• Mixed Precision BF16/FP16<br>• Speedup comparison vs. Phase 2"]
    end

    subgraph Era3 ["Phase 4: Modern Dense LLM Backbone"]
        P4["phase4_modern_dense<br>• RMSNorm + RoPE + SwiGLU + GQA<br>• Pre-trains Modern Dense Foundation Model<br>• Produces: checkpoints/phase4_modern_dense/"]
    end

    subgraph Serving ["Phase 5: High-Speed Inference Engine"]
        P5["phase5_inference_engine<br>• <b>DEPENDENCY: Requires Phase 4 (or Phase 2) Checkpoint</b><br>• KV Cache vs. Naive TTFT/ITL profiling<br>• INT8/INT4 Post-Training Quantization"]
    end

    subgraph Era4 ["Phase 6: Sparse MoE & Latent Attention"]
        P6["phase6_sparse_moe<br>• DeepSeekMoE (Shared + 8 Routed Experts)<br>• Dynamic Aux-Loss-Free Router Bias<br>• Iso-FLOPs showdown vs. Phase 4"]
    end

    subgraph Alignment ["Phase 7: Alignment & Reasoning"]
        P7["phase7_alignment_and_reasoning<br>• <b>DEPENDENCY: Requires Phase 4 Base Model</b><br>• Instruction-masked SFT & LoRA<br>• DPO preference tuning & GRPO reasoning"]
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
| **[`phase6_sparse_moe/`](file:///e:/backend-java/3-projects/11-gpt-from-scratch/central/gpt_from_scratch_project/gpt-from-scratch/notebooks/phase6_sparse_moe)** | **Era 4 DeepSeek-Style MoE** (Shared + Routed SwiGLU Experts, Dynamic Router Bias) | `01_fresh_training.ipynb`<br>`02_resume_training.ipynb` | Compares against Phase 4 at iso-FLOPs |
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
- **Current Position**: **End of Day 15 (Phase 3 Complete) $\longrightarrow$ Advancing to Phase 4, Day 16 (Modern Frontier Dense LLM: RMSNorm, RoPE, SwiGLU, GQA)**!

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
