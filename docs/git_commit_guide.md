# Git Pushing & Commit Guide (`docs/git_commit_guide.md`)

This guide provides structured Git commands for pushing our two completed phases (**Phase 1** and **Phase 2**) and their individual days to your GitHub repository.

---

## ⚠️ Pre-Flight Safety Check: Verify Ignored Artifacts

Before staging and pushing, verify that heavy dataset binaries (`data_cache/`, `*.bin`) and model weights (`*.pt`, `checkpoints/`) are ignored by Git:

```bash
# Verify what files Git will track (should only show code, configs, notebooks, and docs)
git status
```

---

## 🚀 Approach 1: Full-Phase Commits (Recommended)

Use these commands when pushing each completed architectural phase as a single, cohesive milestone.

### Phase 1: Foundation, Dual-Folder Sync & Smart Drive Data Pipeline (Days 1–5)

```bash
git add .
git commit -m "feat(phase-1): complete foundation, dual-folder sync, and smart drive data pipeline

- Establish dual-folder workspace architecture (local repo + lightweight upload mirror)
- Implement pure-Python Byte-Level BPE and character tokenizers from scratch
- Build Google Drive smart dataset checking & persistent caching (ensure_dataset_ready)
- Implement zero-RAM np.memmap streaming dataset with async CUDA prefetching
- Add ExperimentObserver telemetry and master pre-flight test suites (39 unit tests)"
git push origin main
```

---

### Phase 2: Era 1 — GPT-2 Baseline Pre-Training & Evaluation (Days 6–10)

```bash
git add .
git commit -m "feat(phase-2): complete Era 1 GPT-2 baseline pre-training, evaluation, and telemetry

- Implement 30.0M GPT-2 baseline (Pre-LN LayerNorm, Learned Pos, GELU MLP, Tied Embeddings)
- Pre-train 14,269 steps on TinyStories GPU across 233.8M tokens with step-bounded cosine annealing
- Achieve Val Loss 1.3903 and Perplexity 4.02 with 20-batch validation (best saved at step 13,000)
- Enforce streamlined single-best checkpoint architecture (checkpoints/phase2_gpt2_baseline/best/)
- Build universal training visualization script (scripts/visualize_training.py) and telemetry dashboard (docs/assets/)
- Complete evaluation suite (03_evaluate_best_model.ipynb) with greedy, balanced, and creative nucleus sampling
- Add self-healing Google Drive workspace auto-discovery across Colab runtimes"
git push origin main
```

---

### Phase 3: Era 2 — Modern Training Dynamics, FlashAttention & Efficiency (Days 11–15)

```bash
git add .
git commit -m "feat(phase-3): complete Era 2 training dynamics, FlashAttention SDPA, pre-training, and evaluation

- Non-destructively replicate training architecture (src/training/trainer_phase3.py, optimizer_phase3.py), leaving Phase 2 baseline 100% intact
- Implement explicit precision policies (BF16, FP16, FP32) with hardware capability auditing, GradScaler management, and TF32 toggles
- Implement disjoint parameter partitioning (2D+ weights decayed vs. 1D biases/norms non-decayed) and dynamic PyTorch fused AdamW detection
- Verify three-way attention equivalence (Explicit causal matrix vs. Tiled Online Softmax vs. Fused SDPA) and backward gradient parity (diff < 1e-5)
- Verify mathematical gradient accumulation equivalence under microbatch partitioning
- Pre-train 30.0M model on TinyStories GPU across 212.9M tokens (13,000 steps, 366.7 min) with FlashAttention SDPA and native BF16 mixed precision
- Achieve Best Val Loss 1.4218 and Perplexity 4.14 with 20-batch validation (saved to checkpoints/phase3_training_dynamics/best/)
- Complete evaluation suite (03_evaluate_best_model.ipynb): 1.4183 post-training val loss, 4.13 PPL, and +28.1% inference speedup (267.7 tok/s vs Phase 2's 209.0 tok/s)
- Generate publication-quality 4-panel Phase 3 telemetry dashboard (docs/assets/phase3_training_dynamics_curves.png) and cross-era comparative showdown (docs/assets/phase2_gpt2_baseline_vs_phase3_training_dynamics.png)
- Export per-step telemetry to logs/observations/phase3_training_dynamics_steps.csv and update observation reports
- Pass all 50 unit tests (tests/test_phase3_training_dynamics.py) and 9/9 Phase 3 diagnostic pre-flight checks"
git push origin main
```

---

### Phase 4: Era 3 — Modern Dense Architecture (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm) (Days 16–21)

```bash
git add .
git commit -m "feat(phase-4): complete Era 3 modern dense LLM pre-training (Val Loss 1.3308, PPL 3.78), evaluation, and 3-era showdown

- Implement RMSNorm with scale-invariance, float32 reductions, and multi-dtype preservation
- Implement Rotary Position Embeddings (RoPE) with precomputed frequencies and KV-cache start_pos offset parity
- Implement Gated SwiGLU FFN with exact iso-parameter matching at d=384 (1,179,648 weights) vs GELU MLP
- Implement Grouped-Query Attention (GQA / MQA) with repeat_interleave head expansion and 3.0x KV-cache memory footprint savings
- Implement QK-Norm per-head vector normalization bounding activation variance and preventing attention entropy collapse
- Build TrainerPhase4 (src/training/trainer_phase4.py) with adaptive hardware VRAM auto-tuning, disjoint parameter partitioning, and single-best checkpointing
- Pre-train 28.7M Modern Dense model on TinyStories GPU across 212.9M tokens (8,666 steps, 61.4 min) at 57,750 tok/s (+496% vs Phase 3)
- Achieve Record Best Val Loss 1.3308 and Perplexity 3.78 with 20-batch validation (saved to checkpoints/phase4_modern_dense/best/)
- Complete evaluation suite (03_evaluate_best_model.ipynb): Post-training 20-batch val loss 1.3307, PPL 3.78, 3-era showdown, and 3.0x GQA cache savings
- Generate publication-quality visualization dashboards: docs/assets/phase4_modern_dense_curves.png, three_era_comparative_curves.png, phase3_vs_phase4.png
- Pass all 10 Phase 4 pre-flight checks, 10/10 master verification checks, and 62/62 pytest unit tests
- Maintain 100% non-destructive coexistence with Phase 1, Phase 2, and Phase 3 baselines"
git push origin main
```

---

## 📅 Approach 2: Granular Day-by-Day Commits (Optional)

If you prefer a detailed commit history reflecting each individual day's work, use these commands step by step.

### Phase 1: Foundation (Days 1–5)

#### Day 1: Dual-Folder Scaffolding & Sync Automation
```bash
git add src/config.py scripts/sync_to_upload.py requirements.txt docs/design.md docs/roadmap.md
git commit -m "feat(day-01): scaffold dual-folder architecture and sync automation"
git push origin main
```

#### Day 2: Character & Byte-Level BPE Tokenizers
```bash
git add src/tokenizer/ tests/test_tokenizer.py
git commit -m "feat(day-02): implement pure-Python Byte-Level BPE and character tokenizers"
git push origin main
```

#### Day 3: Smart Google Drive Dataset Cache Engine
```bash
git add src/data/drive_cache.py
git commit -m "feat(day-03): build smart Drive dataset check and caching pipeline"
git push origin main
```

#### Day 4: Zero-RAM `np.memmap` Dataset Streaming
```bash
git add src/data/dataset.py tests/test_training_and_data.py
git commit -m "feat(day-04): implement zero-RAM np.memmap dataset streaming with CUDA prefetching"
git push origin main
```

#### Day 5: Telemetry Logger & Pre-Flight Diagnostic Suites
```bash
git add src/training/observer.py scripts/verify_all.py scripts/extensive_verification_battery.py tests/
git commit -m "feat(day-05): add telemetry observer and extensive verification test batteries"
git push origin main
```

---

### Phase 2: Era 1 — GPT-2 Baseline (Days 6–10)

#### Day 6: Causal Attention & Positional Embeddings
```bash
git add src/model/attention.py src/model/positional.py tests/test_attention.py tests/test_causal_leakage.py
git commit -m "feat(day-06): implement causal multi-head attention and learned positional embeddings"
git push origin main
```

#### Day 7: GELU MLP & Pre-LN vs. Post-LN Blocks
```bash
git add src/model/ffn.py src/model/transformer.py tests/test_ffn.py tests/test_transformer.py
git commit -m "feat(day-07): implement GELU MLP and Pre-LN Transformer blocks"
git push origin main
```

#### Day 8: Weight Tying & Depth-Scaled Initialization
```bash
git add src/model/norms.py src/model/model.py tests/test_norms.py tests/test_numerical_parity.py
git commit -m "feat(day-08): implement weight tying and residual projection depth initialization"
git push origin main
```

#### Day 9: End-to-End 30M Pre-Training & Single-Best Checkpointing
```bash
git add src/training/checkpoint.py src/training/train.py notebooks/phase2_gpt2_baseline/01_fresh_training.ipynb notebooks/phase2_gpt2_baseline/02_resume_training.ipynb tests/test_checkpoint.py
git commit -m "feat(day-09): pre-train 30M GPT-2 on TinyStories to step 13,000 (Val Loss 1.3903, PPL 4.02) with 20-batch validation and cosine annealing"
git push origin main
```

#### Day 10: Dedicated Evaluation Suite, Top-P Sampling & Universal Visualizer
```bash
git add src/model/transformer.py notebooks/phase2_gpt2_baseline/03_evaluate_best_model.ipynb notebooks/evaluate_all_models.ipynb scripts/visualize_training.py docs/assets/phase2_gpt2_baseline_curves.png logs/observations/ notebooks/README.md docs/ README.md
git commit -m "feat(day-10): complete Phase 2 evaluation, Top-P sampling, universal visualization telemetry dashboard, and documentation"
git push origin main
```

---

### Phase 3: Era 2 — Modern Training Dynamics & Efficiency (Days 11–15)

#### Day 11: Experiment Contract & Precision Policy Architecture
```bash
git add src/training/trainer_phase3.py docs/future_phase_design.md docs/future_experiments.md
git commit -m "feat(day-11): define Phase 3 experiment contracts, precision policy (BF16/FP16/FP32), and non-destructive replication"
git push origin main
```

#### Day 12: Optimizer Parameter Partitioning & Fused AdamW Auditing
```bash
git add src/training/optimizer_phase3.py src/training/__init__.py
git commit -m "feat(day-12): implement disjoint AdamW parameter partitioning and dynamic PyTorch fused kernel detection"
git push origin main
```

#### Day 13: Gradient Accumulation Mathematical Equivalence & VRAM Tracking
```bash
git add src/training/trainer_phase3.py tests/test_phase3_training_dynamics.py
git commit -m "feat(day-13): implement microbatch gradient accumulation with exact mathematical equivalence and peak VRAM tracking"
git push origin main
```

#### Day 14: Attention Reference Suite & Three-Way SDPA Equivalence
```bash
git add src/model/attention_audit.py
git commit -m "feat(day-14): build attention reference suite verifying output and backward gradient parity across Explicit, Tiled, and SDPA"
git push origin main
```

#### Day 15: Efficiency Benchmark Suite, Colab Pre-Training, Evaluation, Visualizations & Observations
```bash
git add src/training/benchmark_phase3.py scripts/verify_phase3.py scripts/visualize_training.py notebooks/phase3_training_dynamics/ checkpoints/phase3_training_dynamics/ docs/assets/phase3_training_dynamics_curves.png docs/assets/phase2_gpt2_baseline_vs_phase3_training_dynamics.png logs/observations/phase3_training_dynamics.md logs/observations/phase3_training_dynamics_steps.csv logs/observations/metrics_history.csv README.md docs/roadmap.md docs/git_commit_guide.md
git commit -m "feat(day-15): complete Phase 3 GPU pre-training (Val Loss 1.4218, PPL 4.14), evaluation (+28.1% inference speedup), visualization dashboards, and observations"
git push origin main
```

---

### Phase 4: Era 3 — Modern Frontier Dense Architecture (Days 16–21)

#### Day 16: RMSNorm Implementation & Scale-Invariance Ablation
```bash
git add src/model/norms.py src/model/ablation_phase4.py
git commit -m "feat(day-16): implement RMSNorm with float32 reduction and scale invariance ablation"
git push origin main
```

#### Day 17: RoPE Rotary Positional Embeddings & Cache Offset Parity
```bash
git add src/model/positional.py
git commit -m "feat(day-17): implement RoPE with relative distance invariance and KV-cache start_pos offset parity"
git push origin main
```

#### Day 18: Gated SwiGLU FFN & Exact Iso-Parameter Matching
```bash
git add src/model/ffn.py
git commit -m "feat(day-18): implement Gated SwiGLU FFN with exact iso-parameter matching (1,179,648 weights) at d=384"
git push origin main
```

#### Day 19: Grouped-Query Attention (GQA / MQA) & KV Cache Scaling
```bash
git add src/model/attention.py
git commit -m "feat(day-19): implement Grouped-Query Attention (GQA/MQA) with 3.0x KV-cache footprint savings"
git push origin main
```

#### Day 20: QK-Norm Head Vector Stabilization & Modern Dense Assembly
```bash
git add src/model/transformer.py src/config.py
git commit -m "feat(day-20): implement QK-Norm head stabilization and assemble full Era 3 Modern Dense model"
git push origin main
```

#### Day 21: Phase 4 Pre-Training, 3-Era Showdown, Visualizations & Documentation
```bash
git add src/training/trainer_phase4.py src/training/optimizer_phase4.py src/training/benchmark_phase4.py scripts/verify_phase4.py scripts/verify_all.py scripts/visualize_training.py tests/test_phase4_modern_dense.py notebooks/phase4_modern_dense/ checkpoints/phase4_modern_dense/ logs/observations/ docs/assets/ README.md docs/roadmap.md notebooks/README.md docs/git_commit_guide.md
git commit -m "feat(day-21): complete Phase 4 GPU pre-training (Val Loss 1.3308, PPL 3.78, 57,750 tok/s), 3-era comparative showdown, and visualization dashboards"
git push origin main
```

---

## 🛠️ Initial Repository Setup (If Not Yet Connected to GitHub)

If this is the first time pushing this repository to GitHub:

```bash
# 1. Initialize local git repository
git init

# 2. Rename default branch to main
git branch -M main

# 3. Add your remote repository URL
git remote add origin https://github.com/<your-username>/<your-repo-name>.git

# 4. Stage, commit, and push
git add .
git commit -m "feat: initial commit of gpt-from-scratch (Phases 1, 2, 3, and 4 complete)"
git push -u origin main
```
