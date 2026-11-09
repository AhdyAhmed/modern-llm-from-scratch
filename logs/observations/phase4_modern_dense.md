# Observation Report: phase4_modern_dense

| Metric | Observed Value |
| :--- | :--- |
| **Phase Tag** | `phase4_modern_dense` |
| **Era / Architecture** | **Era 3 Modern Frontier Dense LLM** (RMSNorm + RoPE + Gated SwiGLU + GQA + QK-Norm + FlashAttention) |
| **Hardware Compute Device** | `cuda` (NVIDIA L4 / A100 GPU with native BF16) |
| **Total Parameters** | `28,741,632` (~28.7M parameters) |
| **Precision Policy** | `bf16` (native bfloat16 autocast with TF32 enabled) |
| **Attention Architecture** | Grouped-Query Attention (GQA) with $H_Q=6, H_{KV}=2$ ($3.0\times$ KV-cache memory bandwidth savings) |
| **Positional Encoding** | Rotary Position Embeddings (RoPE, $\theta=10,000.0$) with exact start_pos cache offset parity |
| **Normalization** | RMSNorm with float32 reduction and scale invariance + QK-Norm head vector bounding |
| **Feed-Forward Network** | Gated SwiGLU FFN with exact iso-parameter matching to GELU MLP at $d=384$ ($d_{ffn}=\frac{8}{3}d = 1024$) |
| **Optimizer** | Disjoint AdamW (2D weights decayed at 0.1 vs. 1D RMSNorm scales non-decayed at 0.0) |
| **Best Validation Loss / Perplexity** | **`1.3308`** / **`3.78`** (checkpoint saved at step 8,666) |
| **Post-Training 20-Batch Eval Loss / PPL**| **`1.3307`** / **`3.78`** |
| **Tokens Processed** | `212,975,616` (~213.0M tokens, iso-token match with Phase 3) |
| **Micro-Batch Size / Grad Accum** | `96` sequences $\times 256$ context $\times 1$ accum = `24,576` tokens/step (Adaptive VRAM Tuner) |
| **Training Throughput** | **`57,750 tokens/sec`** (+496% vs Phase 3's 9,681 tok/s, +2,663% vs Phase 2's 2,090 tok/s) |
| **Peak Training VRAM Allocated** | `15,917 MB` (Reserved: `20,494 MB` / 91% of 22.5GB device) |
| **Elapsed Training Wall-Clock** | `3,686.3 s` (**`61.4 min`** / ~1.02 hours vs. Phase 3's 366.7 min) |
| **Inference Throughput (KV-Cache)** | `125.0 tokens/sec` (Inter-Token Latency: `8.00 ms/token` with RoPE & GQA dynamic rotation) |
| **Checkpoint Destination** | `checkpoints/phase4_modern_dense/best/best_model.pt` (`345 MB`) |

---

## 📊 3-Era Cross-Architectural Leaderboard

All three phases evaluated under the exact same $213\text{M token}$ compute budget on the TinyStories dataset:

| Architectural Dimension | Era 1: Phase 2 (GPT-2 Baseline) | Era 2: Phase 3 (Modern Dynamics) | Era 3: Phase 4 (Modern Dense) | Empirical Delta (P4 vs P2 / P3) |
| :--- | :--- | :--- | :--- | :--- |
| **Normalization** | LayerNorm (mean + var) | LayerNorm (mean + var) | **RMSNorm (no mean, FP32 red)** | Zero mean-centering, $O(d)$ speedup |
| **Position Encoding** | Learned Absolute (WPE) | Learned Absolute (WPE) | **RoPE (Rotary, Relative Inv)** | Relative distance invariant, cache-aligned |
| **Feed-Forward Network** | GELU MLP ($4d=1536$) | GELU MLP ($4d=1536$) | **Gated SwiGLU FFN ($\frac{8}{3}d=1024$)** | Gated non-linear representation |
| **Attention Heads** | MHA ($H_Q=6, H_{KV}=6$) | MHA ($H_Q=6, H_{KV}=6$) | **GQA ($H_Q=6, H_{KV}=2$)** | **$3.0\times$ KV-cache memory savings** |
| **QK Normalization** | None (Logit growth risk) | None (Logit growth risk) | **QK-Norm (RMS bounded)** | Head-vector bounded, zero entropy collapse |
| **Attention Engine** | Explicit $O(T^2)$ PyTorch | FlashAttention SDPA | **FlashAttention SDPA** | Fused kernel, $O(T)$ memory |
| **Training Precision** | FP32 Full Precision | Mixed Precision (BF16) | **Mixed Precision (BF16)** | Native Ampere/Ada Tensor Core speed |
| **Tokens Processed** | 212,992,000 | 212,992,000 | **212,975,616** | **Exact Iso-Token Budget** |
| **Best Validation Loss** | 1.3903 | 1.4218 | **`1.3308`** | **$-0.0910$ vs P3 ($-0.0595$ vs P2)** |
| **Validation Perplexity** | 4.02 | 4.14 | **`3.78`** | **$-8.7\%$ lower perplexity** |
| **Training Throughput** | 2,090 tokens/sec | 9,681 tokens/sec | **`57,750 tokens/sec`** | **$+496\%$ vs P3 ($5.9\times$ speedup)** |
| **Total Wall-Clock Time** | ~14 hours | 366.7 minutes | **`61.4 minutes`** | **$6.0\times$ faster time-to-solution** |

---

## 📈 Visual Telemetry Dashboards

### 1. Phase 4 Modern Dense Training Telemetry Dashboard
![Phase 4 Training Dashboard](../../docs/assets/phase4_modern_dense_curves.png)

### 2. 3-Era Empirical Showdown: Era 1 vs. Era 2 vs. Era 3
![3-Era Comparative Showdown](../../docs/assets/three_era_comparative_curves.png)

### 3. Modern Dynamics vs. Modern Dense Showdown
![Phase 3 vs Phase 4 Showdown](../../docs/assets/phase3_training_dynamics_vs_phase4_modern_dense.png)

---

## 🔍 Key Architectural & Empirical Insights

1. **Superior Convergence per Token (Loss $1.3308$, PPL $3.78$)**:
   Under the identical 213M token budget, Phase 4 achieved a record validation loss of **1.3308** and perplexity of **3.78**, significantly outperforming both the Phase 2 baseline (1.3903 / 4.02 PPL) and the Phase 3 model (1.4218 / 4.14 PPL). The gated SwiGLU representation and RoPE relative distance encoding allowed the network to learn rich semantic grammar with higher sample efficiency.

2. **Hardware-Adaptive VRAM Utilization ($57,750\text{ tok/s}$)**:
   By automatically detecting the GPU memory and scaling to `micro_batch_size = 96` (24,576 tokens/step) on an L4 GPU, training reached **57,750 tokens per second** while utilizing **20.5 GB of VRAM** (91% of device memory). This reduced total training wall-clock time from **366.7 minutes (Phase 3) down to 61.4 minutes (Phase 4)** — a **$6.0\times$ acceleration**.

3. **Grouped-Query Attention ($3.0\times$ Footprint Compression)**:
   GQA with $H_Q=6, H_{KV}=2$ was verified to compress the per-token KV-cache footprint from $1,536\text{ B/token}$ (MHA) down to $512\text{ B/token}$ — an exact **$3.0\times$ memory footprint reduction** with zero loss degradation.

4. **Zero-Contamination Non-Destructive Modularity**:
   All Phase 1, Phase 2, and Phase 3 codebases, trainer implementations, checkpoints, and unit tests remain 100% operational, untouched, and independently verifiable side-by-side.
