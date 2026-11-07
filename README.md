# `gpt-from-scratch` — Pure-Python Progressive GPT Decoder-Only Transformer

This repository contains the complete dual-folder workspace for implementing, training, optimizing, and aligning GPT decoder-only Transformers from scratch in Python and PyTorch.

---

## 🗺️ Project Roadmap & Current Progress Status

> [!IMPORTANT]
> **CURRENT STATUS: Phase 3 Completed & Verified $\longrightarrow$ Ready for Phase 4 (Modern Dense LLM Backbone)**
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
>   - **Preservation Contract**: Phase 2 baseline code, models, and checkpoints remain 100% intact, immutable, and testable side-by-side.
> - **Current Next Step**: **Phase 4, Day 16**: Modern Dense LLM Architecture (**RMSNorm**, **RoPE**, **SwiGLU FFN**, **Grouped-Query Attention GQA/MQA**, **QK-Norm**)!

| Phase | Days | Theme | Status | Key Milestone |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Days 1–5 | Foundation, Dual-Folder Sync & Drive Caching | **COMPLETED** | Zero-copy `np.memmap`, BPE tokenizers, Drive cache hits |
| **Phase 2** | Days 6–10 | Era 1: GPT-2 Baseline Architecture | **COMPLETED** | Pre-trained 30M model to **1.3903 Val Loss (4.02 PPL)** & evaluated |
| **Phase 3** | Days 11–15 | Era 2: Training Dynamics & FlashAttention | **COMPLETED** | Pre-trained to **1.4218 Val Loss (4.14 PPL)**; +28.1% inference speedup (267.7 tok/s) |
| **Phase 4** | Days 16–21 | Era 3: Modern Frontier Dense LLM | **CURRENT (Day 16)** | RMSNorm, RoPE, SwiGLU FFN, GQA, QK-Norm |
| **Phase 5** | Days 22–26 | High-Speed Inference Engine & Quantization | Planned | KV-Cache profiling, Paged KV, INT8/INT4 weight quantization |
| **Phase 6** | Days 27–31 | Era 4: Sparse DeepSeekMoE & Latent Attention | Planned | 1 Shared + 8 Routed Experts, Dynamic Router Bias, MLA |
| **Phase 7** | Days 32–36 | Post-Training Alignment (SFT, LoRA, DPO, GRPO) | Planned | Prompt-masked SFT, from-scratch LoRA, DPO & GRPO reasoning |

---

### 📊 Training Visualizations & Empirical Telemetry Dashboards

#### 1. Cross-Era Comparative Showdown (Phase 2 Baseline vs. Phase 3 FlashAttention + BF16)
![Phase 2 vs Phase 3 Showdown](docs/assets/phase2_gpt2_baseline_vs_phase3_training_dynamics.png)

#### 2. Phase 3 Training Dynamics Dashboard (FlashAttention SDPA, BF16 AMP, Fused AdamW)
![Phase 3 Training Dashboard](docs/assets/phase3_training_dynamics_curves.png)

#### 3. Phase 2 GPT-2 Baseline Dashboard (Standard Attention, FP32, Step-Bounded Cosine Annealing)
![Phase 2 Training Dashboard](docs/assets/phase2_gpt2_baseline_curves.png)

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
├── phase4_modern_dense/
│   ├── 01_fresh_training.ipynb                # Pre-trains Modern Dense LLM (RMSNorm, RoPE, SwiGLU, GQA)
│   ├── 02_resume_training.ipynb               # Resumes Phase 4 pre-training
│   └── 03_evaluate_best_model.ipynb           # Evaluates Phase 4 best model
├── phase5_inference_engine/
│   └── 01_kv_cache_and_quantization.ipynb     # KV-cache profiling & INT8 dynamic quantization
├── phase6_sparse_moe/
│   ├── 01_fresh_training.ipynb                # DeepSeekMoE (1 Shared + 8 Routed Experts, dynamic router bias)
│   └── 02_resume_training.ipynb               # Resumes Phase 6 MoE training
└── phase7_alignment_and_reasoning/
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
