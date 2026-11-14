# `gpt-from-scratch` — Pure-Python Progressive GPT Decoder-Only Transformer

This repository contains the complete dual-folder workspace for implementing, training, optimizing, and aligning GPT decoder-only Transformers from scratch in Python and PyTorch.

---

## 🗺️ Project Roadmap & Current Progress Status

> [!IMPORTANT]
> **CURRENT STATUS: Phase 7 (Day 32: SFT & Day 33: LoRA on DeepSeekMoE) COMPLETED & EMPIRICALLY VALIDATED $\longrightarrow$ Ready for Day 34 (DPO Preference Optimization)**
> - **Phase 1 (Days 1–5: Infrastructure & Data)**: **100% COMPLETE** (Dual-folder sync, Char/BPE tokenizers, Google Drive caching, `np.memmap` streaming, 39 tests passed).
> - **Phase 2 (Days 6–10: Era 1 GPT-2 Baseline)**: **100% COMPLETE & EMPIRICALLY VALIDATED**
>   - **Trained Model**: 30.0M Parameter GPT-2 Baseline (Pre-LN LayerNorm, Learned Pos, GELU MLP, Tied Embeddings).
>   - **Empirical Milestone**: Pre-trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on GPU across **233,783,296 tokens** (14,269 steps) with cosine annealing ($6\text{e-}4 \to 6\text{e-}5$) and 20-batch validation.
>   - **Metrics Achieved**: Best Validation Loss: **1.3903** | Validation Perplexity: **4.02** (checkpoint saved at step 13,000).
>   - **Evaluation**: Completed via `notebooks/phase2_gpt2_baseline/03_evaluate_best_model.ipynb` (mean val loss 1.3920 over 20 batches of size 64; fluent multi-prompt storytelling; greedy, balanced, and creative nucleus sampling; 4.77 ms/tok latency).
>   - **Checkpoints**: Saved strictly to single-best checkpoint `checkpoints/phase2_gpt2_baseline/best/best_model.pt`.
> - **Phase 3 (Days 11–15: Era 2 Training Dynamics & FlashAttention)**: **100% COMPLETE & EMPIRICALLY VALIDATED ON GPU**
>   - **Trained Model**: 30.0M Parameter Model with FlashAttention SDPA, Mixed Precision (`bf16` AMP), and Fused AdamW.
>   - **Empirical Milestone**: Pre-trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on GPU across **212,992,000 tokens** (13,000 steps, 366.7 min).
>   - **Metrics Achieved**: Best Validation Loss: **1.4218** | Validation Perplexity: **4.14** (checkpoint saved at step 13,000).
>   - **Evaluation**: Completed via `notebooks/phase3_training_dynamics/03_evaluate_best_model.ipynb` (mean val loss **1.4183**, PPL **4.13** over 20 batches).
>   - **Inference Efficiency**: Achieved **267.7 tokens/sec** (+28.1% speedup over Phase 2 baseline) with per-token decode latency of **3.74 ms/token** (vs 4.77 ms/tok).
>   - **Checkpoints**: Saved strictly to single-best checkpoint `checkpoints/phase3_training_dynamics/best/best_model.pt`.
> - **Phase 4 (Days 16–21: Era 3 Modern Frontier Dense LLM)**: **100% COMPLETE & EMPIRICALLY VALIDATED ON GPU**
>   - **Trained Model**: 28.7M Parameter Modern Dense LLM (RMSNorm + RoPE + Gated SwiGLU FFN + GQA $H_{KV}=2$ + QK-Norm + FlashAttention SDPA).
>   - **Empirical Milestone**: Pre-trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on GPU across **212,975,616 tokens** (8,666 steps, 61.4 min) with Adaptive VRAM Auto-Tuning (Batch 96, 24,576 tok/step).
>   - **Record Metrics**: Best Validation Loss: **`1.3308`** | Validation Perplexity: **`3.78`** (checkpoint saved at step 8,666).
>   - **Training Throughput**: **`57,750 tokens/sec`** (+496% vs Phase 3's 9,681 tok/s, $6.0\times$ faster time-to-solution in 61.4 min vs 366.7 min).
>   - **Evaluation**: Completed via `notebooks/phase4_modern_dense/03_evaluate_best_model.ipynb` (Post-training 20-batch val loss **1.3307**, PPL **3.78**, 3-era showdown table, fluent multi-prompt generations).
>   - **Microbenchmarks**: Confirmed $3.0\times$ KV-cache memory bandwidth savings under GQA ($768\text{ KB}$ vs $2,304\text{ KB}$).
>   - **Checkpoints**: Saved strictly to single-best checkpoint `checkpoints/phase4_modern_dense/best/best_model.pt` (345 MB).
> - **Phase 5 (Days 22–26: High-Speed Inference Engine & INT8 Quantization)**: **100% COMPLETE & VERIFIED**
>   - **KV-Cache Architecture**: Preallocated contiguous `StaticKVCache` ($O(1)$ buffer slice update, zero `torch.cat`) with exact byte accounting and $3.0\times$ GQA memory bandwidth savings.
>   - **Chunked Decoding Parity**: Exact logit parity on chunks of lengths 2 and 4 with offset-aware non-square causal masking ($q_{p+i} \ge k_j$, max disparity $< 10^{-4}$).
>   - **Post-Training INT8 Quantization**: Symmetric per-output-channel weight-only compression ($3.82\times$ linear weight compression, $64.6\%$ model memory savings, $\Delta\text{NLL} = 0.0002$).
>   - **Speculative Decoding Engine**: Exact rejection sampling algorithm ($\min(1, p/q)$) with draft rollback and bonus sampling.
>   - **Inference Scorecard**: Stateful `StaticKVCache` delivers **$111.3\text{ tok/s}$** on Tesla T4 GPU (**$3.85\times$ faster** than naive uncached $28.9\text{ tok/s}$) with **$8.11\text{ ms/token}$** median decode ITL and **$9.4\text{ ms}$** TTFT.
>   - **Verification Suite**: Passed all 10 Phase 5 pre-flight checks (`scripts/verify_phase5.py`), all 11 master pre-flight checks (`scripts/verify_all.py`), and all 85 unit tests (`pytest tests -v`).
> - **Phase 6 (Days 27–31: Era 4 Sparse DeepSeekMoE Architecture & Balancing)**: **100% COMPLETE & EMPIRICALLY VALIDATED ON GPU**
>   - **Trained Model**: 42.8M Parameter Sparse DeepSeekMoE Model (1 Shared Expert + 8 Fine-Grained Routed Experts, Top-2 Routing, exact iso-compute $d_{exp}^{iso} = 341$, 28.7M Active Parameters per token).
>   - **Empirical Milestone**: Pre-trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on NVIDIA L4 GPU across **212,975,616 tokens** (8,666 steps, 84.7 min) at **41,904 tok/s** with dynamic selection bias balancing ($\Delta b_e = \gamma \cdot \text{sign}(\bar{c} - c_e)$).
>   - **Record Empirical Results**: Best Validation Loss: **`1.2909`** | Validation Perplexity: **`3.64`** (Lowest loss and perplexity across all 4 project eras on identical ~213M token budget).
>   - **Evaluation Suite**: Completed via `notebooks/phase6_sparse_moe/03_evaluate_best_model.ipynb` (fluent multi-prompt narrative storytelling; balanced routing distribution across all 8 routed experts with 0 empty experts; 4-era comparative scorecard).
>   - **Dispatch Parity**: Contiguous grouped dispatch achieved $0.00\text{e+}00$ CUDA numerical disparity vs reference with clean gradient parity.
>   - **Checkpoints**: Saved strictly to single-best checkpoint `checkpoints/phase6_deepseek_moe/best/best_model.pt` (491 MB).
>   - **Verification Suite**: Passed all 14 Phase 6 pre-flight checks (`scripts/verify_phase6.py`), all 12 master pre-flight checks (`scripts/verify_all.py`), and all 100 pytest unit tests (`pytest tests -v`).
> - **Phase 7 (Days 32–36: Post-Training Alignment, LoRA, DPO & GRPO)**: **Days 32 & 33 COMPLETE & EMPIRICALLY VALIDATED ON GPU**
>   - **Day 32 (Full SFT)**: Aligned 42.8M Sparse DeepSeekMoE across 5,000 instruction-story examples using strict assistant-only prompt loss masking ($0.00\text{e+}00$ prompt gradient leakage). Validation NLL converged from baseline 1.8181 down to **`1.3052` (PPL `3.69`)** at 250 steps (~8.1M tokens). Checkpoint: `checkpoints/phase7_sft_moe/best/best_model.pt` ($515.0\text{ MB}$).
>   - **Day 33 (LoRA on Sparse DeepSeekMoE)**: Adapted with rank $r=8, \alpha=16.0$ on `q_proj, v_proj` across all 6 layers. Trained **`61,440` parameters (0.143% of base model)** while base weights remained 100% frozen ($0.00\text{e+}00$ base grad). Validation NLL converged to **`1.4469` (PPL `4.25`)**, capturing **78.9% of full SFT gain** with **2,071x smaller checkpoint** (**`248.6 KB`** `lora_adapter.pt`), **2.18x higher training throughput** ($30,802\text{ tok/s}$ vs $14,150\text{ tok/s}$), and **$3.58\text{ GB}$ lower peak VRAM** ($15.54\text{ GB}$ vs $19.12\text{ GB}$). MoE router entropy audited across all 6 layers (mean $H = 2.0579$ vs theoretical max $2.0794$, zero collapse).
>   - **Weight Merging**: 12 LoRA layers merged in-place ($W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$) with $5.96\text{e-}8$ forward pass parity and zero inference latency penalty.
>   - **Verification Suite**: Passed all 20 Phase 7 pre-flight checks (10 Day 32 + 10 Day 33 in `scripts/verify_phase7.py`), all 14 master checks (`scripts/verify_all.py`), and all 130 unit tests (`pytest tests -v`).
>   - **Next Milestone**: **Day 34 (Direct Preference Optimization - DPO on TinyStories-DPO)**!

| Phase | Days | Theme | Status | Key Milestone |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Days 1–5 | Foundation, Dual-Folder Sync & Drive Caching | **COMPLETED** | Zero-copy `np.memmap`, BPE tokenizers, Drive cache hits |
| **Phase 2** | Days 6–10 | Era 1: GPT-2 Baseline Architecture | **COMPLETED** | Pre-trained 30M model to **1.3903 Val Loss (4.02 PPL)** & evaluated |
| **Phase 3** | Days 11–15 | Era 2: Training Dynamics & FlashAttention | **COMPLETED** | Pre-trained to **1.4218 Val Loss (4.14 PPL)**; +28.1% inference speedup (267.7 tok/s) |
| **Phase 4** | Days 16–21 | Era 3: Modern Frontier Dense LLM | **COMPLETED** | Record **1.3308 Val Loss (3.78 PPL)**; 57,750 tok/s; 3.0x GQA cache savings |
| **Phase 5** | Days 22–26 | High-Speed Inference Engine & Quantization | **COMPLETED** | GPU: 111.3 tok/s (3.85x speedup), 8.11 ms ITL, INT8 compression, 10/10 checks, 85 unit tests |
| **Phase 6** | Days 27–31 | Era 4: Sparse DeepSeekMoE & Latent Attention | **COMPLETED** | **Record 1.2909 Val Loss (3.64 PPL)**; 1 Shared + 8 Routed, Iso-Compute ($d_{exp}=341$), 14/14 checks, 100 tests |
| **Phase 7** | Days 32–36 | Post-Training Alignment (SFT, LoRA, DPO, GRPO) | **IN PROGRESS (Days 32 & 33 Complete)** | **SFT 1.3052 Val NLL (3.69 PPL)** vs. **LoRA 1.4469 Val NLL (4.25 PPL)**; 248 KB adapter (2,071x smaller); 130 unit tests |

---

### 📊 Training Visualizations & Empirical Telemetry Dashboards

#### 1. Phase 7 Empirical Alignment Showdown: Full SFT (Day 32) vs. LoRA Adapter (Day 33)
![Phase 7 SFT vs LoRA Showdown](docs/assets/phase7_sft_vs_lora_showdown.png)
*Figure 1.1: Direct head-to-head empirical comparison between Full SFT (Day 32) and LoRA Adapter (Day 33) on identical 42.8M Sparse DeepSeekMoE base models across 250 optimization steps (8.1M tokens on NVIDIA L4 GPU). Highlights: LoRA captures 78.9% of full SFT perplexity reduction with 696x fewer parameters trained (0.143% vs 100%), 2,071x smaller checkpoint (248.6 KB vs 515.0 MB), 2.18x training throughput speedup (30,802 tok/s vs 14,150 tok/s), and 3.58 GB lower VRAM consumption.*

#### ⚔️ Ground-Truth Checkpoint Audit: Day 32 Full SFT vs. Day 33 LoRA

| Metric / Dimension | Day 32: Full SFT (`best_model.pt`) | Day 33: LoRA Adapter (`lora_adapter.pt`) | Ground-Truth Impact / Delta | Source of Truth |
| :--- | :---: | :---: | :---: | :--- |
| **Trainable Parameters** | `42,757,632` (100.0%) | `61,440` (0.143%) | **696x fewer parameters updated** | Model state dict |
| **Base Weights Status** | Updated end-to-end | Strictly frozen ($0.00\text{e+}00$ grad) | Zero base weight drift | Autograd graph |
| **Checkpoint File Size** | **$515.0\text{ MB}$** | **$248.6\text{ KB}$** ($254,577\text{ B}$) | **2,071x checkpoint compression** | File system stat |
| **Best Validation NLL** | **`1.3052`** | `1.4469` | $+0.1417$ NLL (tradeoff for 99.86% freeze) | `best_meta.json` |
| **Validation Perplexity** | **`3.69`** ($-40.1\%$ vs base) | **`4.25`** ($-33.3\%$ vs base) | **Retains 78.9% of full SFT gain** | `best_meta.json` |
| **Peak VRAM Allocated** | $19,120\text{ MB}$ (~87% L4) | **$15,540\text{ MB}$** (~70% L4) | **$3.58\text{ GB}$ lower memory consumption** | Step CSV telemetry |
| **Training Throughput** | $14,150\text{ tok/s}$ ($55.3\text{ seq/s}$) | **$30,802\text{ tok/s}$** ($120.3\text{ seq/s}$) | **2.18x throughput speedup** | Step CSV telemetry |
| **Wall-Clock Duration** | $340.8\text{ s}$ ($5.7\text{ min}$) | **$262.7\text{ s}$** ($4.4\text{ min}$) | **22.8% faster wall-clock completion** | `best_meta.json` |
| **MoE Routing Entropy** | $H \in [2.063, 2.071]$ | Mean $H = 2.0579$ (max $2.0794$) | Zero routing collapse across all 6 layers | MoE routing audit |
| **Inference Weight Merge** | N/A (Full weights) | In-place ($W_0 + \frac{\alpha}{r}BA$) | Bitwise identical parity ($5.96\text{e-}8$), 0ms penalty | `merge_lora_weights()` |

#### 2. Phase 7 Parameter-Efficient LoRA on Sparse DeepSeekMoE Telemetry Dashboard
![Phase 7 LoRA Dashboard](docs/assets/phase7_lora_moe_curves.png)
*Figure 1.2: Phase 7 Parameter-Efficient Fine-Tuning dynamics on Sparse DeepSeekMoE across 250 optimization steps (8.1M tokens on NVIDIA L4 GPU). Panels: (Top-left) Assistant cross-entropy loss convergence from 1.8906 down to 1.4469; (Top-right) Validation perplexity decay from 6.37 to 4.25 (-33.3%); (Bottom-left) Constant learning rate schedule with warmup (2e-4); (Bottom-right) Hardware telemetry showing 30,800+ tok/s throughput and 15.5 GB VRAM allocation.*

#### 3. Phase 7 Sparse DeepSeekMoE Supervised Fine-Tuning (SFT) Dashboard
![Phase 7 SFT Alignment Dashboard](docs/assets/phase7_sft_moe_curves.png)
*Figure 1.3: Phase 7 Supervised Fine-Tuning dynamics on Sparse DeepSeekMoE across 250 optimization steps (8.1M tokens on NVIDIA L4 GPU). Highlights: Cross-entropy assistant loss convergence from baseline 1.8181 down to 1.3052 (top-left), Validation perplexity decay to 3.69 (-40.1% reduction, top-right), Learning rate schedule with cosine annealing (bottom-left), and hardware telemetry showing ~19.1 GB VRAM saturation (87% utilization on 24GB L4) and ~14,150 tok/s throughput (bottom-right).*

#### 4. 4-Era Cross-Architectural Showdown: GPT-2 to Sparse DeepSeekMoE
![4-Era Comparative Showdown](docs/assets/four_era_comparative_curves.png)
*Figure 1.2: 4-Era comparative showdown across identical ~213M token budget on TinyStories. Phase 6 Sparse DeepSeekMoE achieves record validation loss (1.2909) and lowest perplexity (3.64) at matched active compute (28.7M active params / token) while scaling stored capacity to 42.9M parameters.*

#### 3. Phase 6 Sparse DeepSeekMoE Pre-Training Dynamics & Telemetry Dashboard
![Phase 6 Training Dashboard](docs/assets/phase6_deepseek_moe_curves.png)
*Figure 1.3: Phase 6 Sparse DeepSeekMoE pre-training dynamics across 213M tokens (8,666 steps on NVIDIA L4 GPU at 41,904 tok/s). Shows smooth cross-entropy loss convergence down to 1.2909 (top-left), perplexity decay to 3.64 (top-right), stable routing entropy maintained near theoretical maximum ln(8) ≈ 2.0794 (bottom-left), and hardware telemetry (bottom-right).*

#### 4. Phase 6 DeepSeekMoE Routing Health & Expert Utilization Audit
![Phase 6 Routing Health Audit](docs/assets/phase6_moe_routing_health.png)
*Figure 1.4: Empirical routing health audit across all 6 Transformer layers. Demonstrates near-perfect uniform load distribution across all 8 routed experts (~12.5% per expert, zero dead experts), high routing entropy (≥ 99.5% of max), dynamic router selection bias vectors (Δb_e), and bounded load coefficient of variation (CV < 5%).*

#### 5. Phase 5 High-Speed Inference Engine & INT8 Quantization Scorecard
![Phase 5 Inference & Quantization Scorecard](docs/assets/phase5_inference_and_quantization.png)
*Figure 1.5: Phase 5 inference qualification on Tesla T4 GPU. Shows 3.85x generation throughput acceleration with preallocated contiguous StaticKVCache (111.3 tok/s vs 28.9 tok/s), 9.4 ms TTFT and 8.11 ms ITL, exact 3.0x GQA KV-cache memory bandwidth savings across sequence length, and 24.4% model weight compression under symmetric INT8 quantization with negligible rounding error.*

#### 6. 3-Era Empirical Showdown: Era 1 (GPT-2) vs. Era 2 (Modern Dynamics) vs. Era 3 (Modern Dense)
![3-Era Comparative Showdown](docs/assets/three_era_comparative_curves.png)

#### 7. Phase 4 Modern Frontier Dense LLM Dashboard (RMSNorm + RoPE + SwiGLU + GQA + QK-Norm)
![Phase 4 Training Dashboard](docs/assets/phase4_modern_dense_curves.png)

#### 8. Modern Dynamics vs. Modern Dense Showdown (Phase 3 vs. Phase 4)
![Phase 3 vs Phase 4 Showdown](docs/assets/phase3_training_dynamics_vs_phase4_modern_dense.png)

#### 9. Cross-Era Comparative Showdown (Phase 2 Baseline vs. Phase 3 FlashAttention + BF16)
![Phase 2 vs Phase 3 Showdown](docs/assets/phase2_gpt2_baseline_vs_phase3_training_dynamics.png)

#### 10. Phase 3 Training Dynamics Dashboard (FlashAttention SDPA, BF16 AMP, Fused AdamW)
![Phase 3 Training Dashboard](docs/assets/phase3_training_dynamics_curves.png)

#### 11. Phase 2 GPT-2 Baseline Dashboard (Standard Attention, FP32, Step-Bounded Cosine Annealing)
![Phase 2 Training Dashboard](docs/assets/phase2_gpt2_baseline_curves.png)

---

## 🏛️ Codebase Architecture: Central Base & Phase-Isolated Extension Standard (DRY Rule)

This repository enforces a strict **Zero Redundancy / DRY Architecture** across all components (configs, models, trainers, optimizers, benchmarks, data loaders, pre-flight verification, and unit tests). Everything shared across phases lives in central base modules, while each phase maintains its own dedicated file containing only its specific extensions.

```
gpt-from-scratch/
├── configs/
│   ├── base.py                 # [CENTRAL] ModelConfig dataclass & hyperparameter validation
│   └── phase1.py ... phase7.py # [PHASE] Era-specific configuration presets
├── src/model/
│   ├── base.py                 # [CENTRAL] BaseTransformerBlock & BaseGPTModel (wte-lm_head, scaled init, generate)
│   └── phase2_model.py ...     # [PHASE] GPT-2, Modern Dense, Inference, MoE, SFT block implementations
├── src/training/
│   ├── base_trainer.py         # [CENTRAL] BaseTrainer (precision, microbatch accumulation, eval RNG, checkpointing)
│   ├── optimizer_base.py       # [CENTRAL] Disjoint parameter grouping & Fused AdamW detection
│   ├── benchmark_base.py       # [CENTRAL] CUDA sync, warmup discarding & statistical latency aggregation
│   └── trainer_phase*.py       # [PHASE] Phase-specific training loops subclassing BaseTrainer
├── src/data/
│   ├── base_dataset.py         # [CENTRAL] Zero-RAM memmap loading, causal offset slicing (y=x[1:]), pad collation
│   └── phase1_data.py ...      # [PHASE] Char/BPE streaming, MemmapDataset, SFT prompt-masking dataset
├── scripts/
│   ├── verify_common.py        # [CENTRAL] Pre-flight audit execution harness
│   ├── verify_phase*.py        # [PHASE] Self-contained pre-flight audit suites (Phases 1 through 7)
│   └── verify_all.py           # [MASTER] Master 13-point pre-flight diagnostic suite
└── tests/
    └── test_phase1_*.py ...    # [PHASE] Symmetrical test coverage across all 7 phases (118 unit tests)
```

### Invariants for All Future Work
1. **Zero Redundancy**: Common training loops, precision policies, and math helpers must reside in central base files.
2. **Phase-Specific Files**: Keep only phase-specific extensions in each phase's own file (e.g. `configs/phaseX.py`, `src/model/phaseX_model.py`, `src/training/trainer_phaseX.py`).
3. **Non-Destructive Coexistence**: New phase implementations must never break or modify previous phases or existing checkpoints.
4. **Full Symmetry**: Every phase must provide its own config, data handler, model block, trainer, pre-flight script (`verify_phaseX.py`), and test suite (`test_phaseX_*.py`).

---

## 📁 Repository & Notebook Organization

All notebooks are organized in **dedicated, self-contained phase directories**:
```
notebooks/
├── README.md                                  # Complete roadmap, dependency graph & index
├── evaluate_all_models.ipynb                  # Cross-era comparative leaderboard & side-by-side prompt showdown
├── phase1_foundation/
│   └── 01_verify_pipeline_and_cache.ipynb     # Verifies Drive mounting, BPE tokenizers & memmap streaming
├── phase2_gpt2_baseline/                      # [COMPLETED]
│   ├── 01_fresh_training.ipynb                # Trains 30M GPT-2 baseline from scratch
│   ├── 02_resume_training.ipynb               # Resumes training from best checkpoint
│   └── 03_evaluate_best_model.ipynb           # Evaluates best checkpoint (Val Loss 1.3903, stories, speed)
├── phase3_training_dynamics/                  # [COMPLETED]
│   ├── 01_fresh_training.ipynb                # FlashAttention SDPA + Mixed Precision BF16/FP16
│   ├── 02_resume_training.ipynb               # Resumes Phase 3 training
│   └── 03_evaluate_best_model.ipynb           # Evaluates Phase 3 best model & benchmarks speedup vs Phase 2
├── phase4_modern_dense/                        # [COMPLETED]
│   ├── 01_fresh_training.ipynb                # Pre-trains Modern Dense LLM (RMSNorm, RoPE, SwiGLU, GQA)
│   ├── 02_resume_training.ipynb               # Resumes Phase 4 pre-training
│   └── 03_evaluate_best_model.ipynb           # Evaluates Phase 4 best model (Val Loss 1.3308, PPL 3.78)
├── phase5_inference_engine/
│   └── 01_kv_cache_and_quantization.ipynb     # KV-cache profiling & INT8 dynamic quantization
├── phase6_sparse_moe/                          # [COMPLETED]
│   ├── 01_fresh_training.ipynb                # DeepSeekMoE (1 Shared + 8 Routed Experts, dynamic router bias)
│   ├── 02_resume_training.ipynb               # Resumes Phase 6 MoE training
│   └── 03_evaluate_best_model.ipynb           # Evaluates Phase 6 best model & 4-era comparative showdown
├── phase7_alignment_and_reasoning/
    ├── 01_sft_instruction_tuning.ipynb        # Prompt-masked SFT instruction tuning
    └── 02_dpo_and_grpo_reasoning.ipynb        # Direct Preference Optimization (DPO) & GRPO reasoning
```

---

## 💾 Checkpoint Strategy: Single-Best Model Architecture

- **Zero Cloud Drive Clutter**: No `latest/` copies or `history/` step snapshots are written.
- **Overwritten Only on Improvement**: Slices disk writes strictly to when validation loss improves:
  ```
  checkpoints/<phase_tag>/best/
  ├── best_model.pt          # Complete model weights, optimizer, and scaler state
  └── best_meta.json         # Best step count, val loss, val perplexity, tokens seen
  ```
- **Seamless Resuming**: All `02_resume_training.ipynb` notebooks and `Trainer.resume_from_checkpoint()` automatically restore from `best_model.pt`.

---

## ⚡ Adaptive Hardware VRAM Auto-Tuning Engine (`src/training/adaptive_vram.py`)

A unified hardware auto-tuner dynamically detects GPU device capabilities (from 80GB H100 to 16GB T4 to CPU) and automatically tunes micro-batch sizes, gradient accumulation steps, and serving allocations across all phases:
- **Phase 2 (GPT-2 Baseline)**: Auto-tunes unquantized FP32 batch size ($B=64$ on 24GB L4 / RTX 4090).
- **Phases 3 & 4 (Modern Dynamics & Dense)**: Auto-tunes BF16 AMP batch size ($B=96$, 24,576 tok/step on L4, achieving 57,750 tok/s).
- **Phase 5 (Inference Engine)**: Preallocates KV cache and calculates maximum safe serving streams.
- **Phase 6 (Sparse DeepSeekMoE)**: Accounts for router permutation buffers and multi-expert activations.
- **Phase 7 (Post-Training Alignment)**: Auto-tunes SFT, DPO (chosen + rejected pairs), and GRPO ($G$ prompt rollouts).
- **Strict Iso-Token Parity**: Automatically computes `target_steps = total_token_budget // tokens_per_step` to maintain exact comparability.

---

## Quick Start

### 1. Local Development, Verification & Sync
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run local mathematical, causal leakage, and KV-cache verification checks
python scripts/verify_all.py

# 3. Run full unit test suite
pytest tests -v

# 4. Sync lightweight code to gpt-from-scratch-upload
python scripts/sync_to_upload.py
```

---

### 2. Google Colab GPU Setup with Google Drive for Desktop ("Computers / My Laptop")

If you use **Google Drive for Desktop** to sync `gpt-from-scratch-upload` from your laptop, Google Drive places it under:
```
Computers > My Laptop > <synced_folder_name>
```

Because Google Colab mounts **`My Drive`** (`/content/drive/MyDrive`) by default, connect it in **10 seconds** using a shortcut:

1. Open [Google Drive (drive.google.com)](https://drive.google.com) in your browser.
2. Click **Computers** on the left menu $\rightarrow$ **My Laptop**.
3. Right-click your synced folder (`gpt-from-scratch-upload`) $\rightarrow$ select **Organize** $\rightarrow$ **Add shortcut**.
4. Select **My Drive** as the destination and click **Add shortcut**.
5. Open `notebooks/colab_runner.ipynb` in Google Colab and set **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ **GPU** (T4, L4, or A100).
6. Run all cells: the notebook automatically searches and discovers your project folder whether it is a shortcut in `MyDrive`, directly in `MyDrive`, or in `Othercomputers`!

---

### 3. Pulling Observation Reports Back Locally
When training completes on Colab, daily benchmark reports (`phase_X_day_Y.md`) and `metrics_history.csv` are written back to your Drive folder. Pull them to your local repository anytime:
```bash
python scripts/sync_to_upload.py --pull-logs
```
