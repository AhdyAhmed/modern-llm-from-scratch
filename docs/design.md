# System Design: Progressive GPT Decoder-Only Transformer in Pure Python & PyTorch (`gpt-from-scratch`)

> **Future-phase design update (2026-10-20):** For Phases 3–7, use the [future design specification](future_phase_design.md), [experiment and acceptance protocol](future_experiments.md), and revised [roadmap](roadmap.md). They supersede the forward-looking feature, performance, dataset-scale, and completion assumptions below. The original design body is retained to preserve the completed Phase 1/2 record; it is not evidence that all planned components exist. See Section 6 for the future design decisions.

## 1. Project Philosophy & Core Objectives Drive Transparent From-Scratch Engineering

This project implements the complete architectural, training, memory-optimization, inference, and alignment evolution of **GPT decoder-only Transformers** from first principles using **Python and PyTorch only**. Rather than relying on black-box high-level abstractions such as `transformers.Trainer`, every core mechanism—from Byte-Pair Encoding (BPE) tokenization and memory-mapped data streaming to causal self-attention, Rotary Position Embeddings ([RoPE](https://arxiv.org/abs/2104.09864)), Grouped-Query Attention ([GQA](https://arxiv.org/abs/2305.13245)), Multi-Head Latent Attention ([MLA](https://arxiv.org/abs/2405.04434)), Sparse Mixture-of-Experts ([DeepSeekMoE](https://arxiv.org/abs/2405.04434)), KV-caching, quantization, and reinforcement learning post-training ([DPO](https://arxiv.org/abs/2305.18290) and [GRPO](https://arxiv.org/abs/2402.03300))—is built transparently in modular PyTorch.

Every architectural milestone is paired with **empirical training and inference runs on real datasets** (starting with TinyShakespeare for fast verification, scaling to [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) shards on Google Colab GPUs). Each phase records quantitative observations across four dimensions:
1. **Training Dynamics & Convergence**: Loss curves, validation perplexity, gradient norms, and learning-rate sensitivity.
2. **Compute Throughput**: Tokens processed per second (`tokens/sec`) and Model FLOPs Utilization (`MFU`).
3. **Memory Footprint**: Peak GPU VRAM (`torch.cuda.max_memory_allocated()`) split across parameters, gradients, optimizer states, activations, and KV cache.
4. **Inference Latency & Generation Quality**: Time-to-First-Token (`TTFT`), Inter-Token Latency (`ITL`), and qualitative generation coherence.

## 2. Dual-Folder Workspace Architecture Separates Heavy Local Data from Lightweight Cloud Sync

To enable rapid local development while training on high-end Google Colab GPUs (T4, L4, A100) without uploading gigabytes of raw datasets over a local internet connection, the workspace is split into two synchronized folders.

| Workspace Folder | Purpose & Execution Target | Included Contents | Excluded Contents |
| :--- | :--- | :--- | :--- |
| `gpt-from-scratch/` | Full local development, unit testing, CPU/local-GPU debugging, and offline dataset exploration | All source code (`src/`), docs (`docs/`), configs (`configs/`), unit tests (`tests/`), full local datasets (`data/raw/`, `data/tokenized/`), local checkpoints (`checkpoints/`), and observation logs (`logs/`) | Nothing excluded locally |
| `gpt-from-scratch-upload/` | Lightweight mirror synced to Google Drive (`MyDrive/gpt-from-scratch-upload/`) for Google Colab GPU execution | Pure source code (`src/`), configs (`configs/`), docs (`docs/design.md`, `docs/roadmap.md`), sync & data scripts (`scripts/`), Colab runner notebooks (`notebooks/`), and structured Markdown/CSV observation logs (`logs/observations/`) | Raw datasets (`data/raw/`), local `.bin` shards, `.venv/`, `__pycache__/`, and heavy scratch checkpoints |

### Directory Layout Breakdown

| Relative Path | Workspace Presence | Component Responsibility |
| :--- | :--- | :--- |
| `docs/design.md` | Both (`local` & `upload`) | Architectural blueprint, mathematical formulations, data pipeline design, and benchmark protocol |
| `docs/roadmap.md` | Both (`local` & `upload`) | Phase-by-phase, day-by-day implementation, training, and observation schedule |
| `configs/` | Both (`local` & `upload`) | Central base configuration (`base.py`) + dedicated phase-specific presets (`phase1.py` through `phase7.py`) |
| `src/config.py` | Both (`local` & `upload`) | Central configuration re-export facade maintaining 100% backward compatibility |
| `src/tokenizer/` | Both (`local` & `upload`) | Character-level tokenizer and pure-Python Byte-Level BPE tokenizer + fast batch encoder |
| `src/data/base_dataset.py` | Both (`local` & `upload`) | Central base dataset utilities: zero-RAM memmap loading, causal token slicing ($y = x[1:]$), and padding collation |
| `src/data/phase1_data.py` | Both (`local` & `upload`) | Phase 1 token streaming pipelines (Char & BPE) |
| `src/data/phase2_data.py` | Both (`local` & `upload`) | Phase 2 `MemmapDataset` and random batch sampling with safe buffer `close()` |
| `src/data/phase7_data.py` | Both (`local` & `upload`) | Phase 7 SFT prompt-masked dataset and collator |
| `src/data/drive_cache.py` | Both (`local` & `upload`) | Smart dataset resolution engine for Google Drive caching and NVMe staging |
| `src/data/dataset.py` | Both (`local` & `upload`) | Central backward-compatible data facade delegating to base and phase modules |
| `src/model/base.py` | Both (`local` & `upload`) | Central `BaseTransformerBlock` and `BaseGPTModel` (weight tying, scaled init, residual routing, KV dispatch, generate()) |
| `src/model/norms.py` | Both (`local` & `upload`) | LayerNorm (Pre-LN / Post-LN) and [RMSNorm](https://arxiv.org/abs/1910.07467) implementations |
| `src/model/positional.py` | Both (`local` & `upload`) | Learned absolute positional embeddings, Sinusoidal, [RoPE](https://arxiv.org/abs/2104.09864), and NTK-aware context scaling |
| `src/model/attention.py` | Both (`local` & `upload`) | Causal MHA ([Vaswani et al.](https://arxiv.org/abs/1706.03762)), [FlashAttention](https://arxiv.org/abs/2205.14135) / SDPA, MQA, [GQA](https://arxiv.org/abs/2305.13245), and QK-Norm |
| `src/model/ffn.py` | Both (`local` & `upload`) | Standard GELU MLP, gated [SwiGLU](https://arxiv.org/abs/2002.05202) FFN, and Sparse Top-K Mixture-of-Experts ([DeepSeekMoE](https://arxiv.org/abs/2405.04434)) |
| `src/model/phase*_model.py` | Both (`local` & `upload`) | Dedicated phase model files (`phase2_model.py` through `phase7_model.py`) extending the central base |
| `src/model/transformer.py` | Both (`local` & `upload`) | Modular `GPTModel` and `GPTBlock` facade supporting dynamic era configuration |
| `src/training/base_trainer.py` | Both (`local` & `upload`) | Central `BaseTrainer` handling precision resolution (`bf16`/`fp16`/`fp32`), microbatch accumulation, independent RNG eval, single-best checkpointing |
| `src/training/optimizer_base.py` | Both (`local` & `upload`) | Central optimizer parameter partitioning (`partition_parameter_groups()`), AdamW factory, and fused AdamW detection |
| `src/training/benchmark_base.py` | Both (`local` & `upload`) | Central benchmarking base handling CUDA synchronization, warmup discarding, and statistical latency aggregation |
| `src/training/trainer_phase*.py` | Both (`local` & `upload`) | Dedicated phase trainers (`trainer_phase2.py`, `phase3`, `phase4`, `phase6`, `phase7`) subclassing `BaseTrainer` |
| `src/training/optimizer*.py` | Both (`local` & `upload`) | Phase-specific optimizer configurations delegating to `optimizer_base.py` |
| `src/training/benchmark_phase*.py`| Both (`local` & `upload`) | Phase-specific benchmark execution scripts |
| `src/inference/` | Both (`local` & `upload`) | Autoregressive generator, Static/Paged KV-Cache engine, INT8 weight quantizer, and speculative decoding |
| `src/alignment/` | Both (`local` & `upload`) | SFT prompt-masked trainer, from-scratch LoRA linear wrappers, [DPO](https://arxiv.org/abs/2305.18290) loss, and [GRPO](https://arxiv.org/abs/2402.03300) group rollout trainer |
| `scripts/verify_common.py` | Both (`local` & `upload`) | Central verification engine powering all pre-flight check suites |
| `scripts/verify_phase*.py` | Both (`local` & `upload`) | Dedicated pre-flight verification scripts for Phases 1 through 7 |
| `scripts/verify_all.py` | Both (`local` & `upload`) | Master pre-flight verification suite auditing all mathematical, causal, and architectural invariants |
| `scripts/sync_to_upload.py` | `local` only | One-command Python utility that mirrors code, configs, docs, and notebooks from `gpt-from-scratch/` into `gpt-from-scratch-upload/` while stripping heavy artifacts |
| `notebooks/` | Both (`local` & `upload`) | Dedicated phase notebook folders (`phase1_foundation/` through `phase7_alignment_and_reasoning/`) |

### Automated One-Way Code Synchronization (`scripts/sync_to_upload.py`)

Whenever code or documentation is updated locally in `gpt-from-scratch/`, running `python scripts/sync_to_upload.py` performs a deterministic filter-copy to `gpt-from-scratch-upload/`:
- **Included extensions**: `.py`, `.md`, `.yaml`, `.json`, `.ipynb`, `.txt` (requirements only).
- **Excluded directories**: `data/`, `checkpoints/`, `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, `wandb/`.
- **Bi-directional Observation Sync**: When Colab finishes a training run and writes a new daily benchmark report into `gpt-from-scratch-upload/logs/observations/phase_X_day_Y.md`, running `python scripts/sync_to_upload.py --pull-logs` copies the new observation logs back into `gpt-from-scratch/logs/observations/`.

## 3. Smart Google Drive & Colab Dataset Pipeline Eliminates Redundant Downloads

Because `gpt-from-scratch-upload/` is uploaded to Google Drive without heavy datasets, the Colab environment manages dataset acquisition, tokenization, and persistent caching directly inside Google Drive (`MyDrive/gpt-from-scratch-upload/data_cache/`).

### Dataset Resolution & Caching Lifecycle

1. **Mount & Path Resolution**: The Colab notebook mounts Google Drive at `/content/drive` and sets `PROJECT_ROOT = Path("/content/drive/MyDrive/gpt-from-scratch-upload")`.
2. **Cache Existence & Integrity Check**: Before any phase or day starts training, `ensure_dataset_ready(dataset_name, tokenizer_id, config)` inspects `PROJECT_ROOT / "data_cache" / dataset_name / tokenizer_id`:
   - Checks for `train.bin`, `val.bin`, `meta.pkl`, and `manifest.json`.
   - Validates that `manifest.json` matches the requested `vocab_size`, `dtype` (`uint16` for vocab $< 65535$), and expected minimum token count, and verifies non-zero file sizes.
3. **Branch A — Cache Hit (Subsequent Days & Phases)**:
   - If the artifacts exist and pass validation, the download and tokenization pipeline is **completely skipped**.
   - **Colab NVMe Fast-Copy Optimization**: Reading random batches directly over the Google Drive FUSE mount can bottleneck GPU utilization. On a cache hit, `ensure_dataset_ready()` copies `train.bin` and `val.bin` from Google Drive (`PROJECT_ROOT/data_cache/...`) to Colab's local ephemeral NVMe disk (`/content/local_data_cache/...`) in a single sequential read (taking ~2–5 seconds for a 500MB binary shard), and returns the local NVMe paths for `np.memmap` training.
4. **Branch B — Cache Miss (First Run of a Dataset in Any Phase)**:
   - If the dataset is missing or incomplete in Google Drive, the pipeline automatically downloads the raw dataset directly onto Colab's ephemeral disk using Python (`urllib` / `huggingface_hub` / `datasets` in streaming mode).
   - Runs the multi-process tokenization pipeline to pack token IDs with `<|endoftext|>` document separators into flat contiguous binary files (`train.bin` and `val.bin`) on `/content/local_data_cache/`.
   - Atomically copies the finalized `train.bin`, `val.bin`, `meta.pkl`, and `manifest.json` into `PROJECT_ROOT / "data_cache" / dataset_name / tokenizer_id /` on Google Drive so all future days and phases immediately get a **Cache Hit**.

```python
# Reference Implementation Pattern: src/data/drive_cache.py
import json
import shutil
from pathlib import Path
from typing import Tuple, Callable
import numpy as np

REQUIRED_FILES = ("train.bin", "val.bin", "meta.pkl", "manifest.json")

def is_cache_valid(cache_dir: Path, expected_vocab_size: int) -> bool:
    if not cache_dir.exists():
        return False
    for fname in REQUIRED_FILES:
        fpath = cache_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            return False
    try:
        manifest = json.loads((cache_dir / "manifest.json").read_text())
        return (
            manifest.get("vocab_size") == expected_vocab_size
            and manifest.get("status") == "complete"
            and manifest.get("train_tokens", 0) > 0
        )
    except Exception:
        return False

def ensure_dataset_ready(
    dataset_name: str,
    tokenizer_name: str,
    vocab_size: int,
    drive_root: Path,
    local_scratch_root: Path,
    build_pipeline_fn: Callable[[Path], dict],
) -> Tuple[Path, Path, dict]:
    \"\"\"
    Checks if tokenized dataset exists in Google Drive project folder.
    - If found: reuses it (stages to local Colab NVMe for fast memmap I/O).
    - If missing: runs download + tokenization pipeline and saves to Google Drive for future days/phases.
    \"\"\"
    drive_cache_dir = drive_root / "data_cache" / dataset_name / tokenizer_name
    local_cache_dir = local_scratch_root / "data_cache" / dataset_name / tokenizer_name
    local_cache_dir.mkdir(parents=True, exist_ok=True)

    if is_cache_valid(drive_cache_dir, vocab_size):
        print(f"[CACHE HIT] Found verified dataset in Drive: {drive_cache_dir}")
        for fname in REQUIRED_FILES:
            src, dst = drive_cache_dir / fname, local_cache_dir / fname
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
    else:
        print(f"[CACHE MISS] Dataset not found in Drive ({drive_cache_dir}). Running download & tokenization pipeline...")
        manifest_data = build_pipeline_fn(local_cache_dir)
        manifest_data["vocab_size"] = vocab_size
        manifest_data["status"] = "complete"
        (local_cache_dir / "manifest.json").write_text(json.dumps(manifest_data, indent=2))

        drive_cache_dir.mkdir(parents=True, exist_ok=True)
        for fname in REQUIRED_FILES:
            shutil.copy2(local_cache_dir / fname, drive_cache_dir / fname)
        print(f"[CACHE SAVED] Persisted tokenized dataset to Google Drive: {drive_cache_dir}")

    manifest = json.loads((local_cache_dir / "manifest.json").read_text())
    return local_cache_dir / "train.bin", local_cache_dir / "val.bin", manifest
```

### Progressive Dataset Tiers Across Project Phases

| Dataset Tier | Target Phases | Approximate Size (Tokenized `.bin`) | Purpose in Project |
| :--- | :--- | :--- | :--- |
| **Tier 1: TinyShakespeare** | Phase 1 – Phase 2 | ~2 MB (~300K–1M tokens) | Instant pipeline verification, overfitting sanity checks, and initial GPT-1 / GPT-2 baseline ablation |
| **Tier 2: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)** | Phase 2 – Phase 5 | ~950 MB (~470M tokens in `uint16`) | Training 15M–85M parameter models on a single Colab GPU to produce fluent, grammatically coherent story generation and run controlled architectural comparisons |
| **Tier 3: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (Sample-10BT Shard)** | Phase 6 – Phase 7 | ~2 GB shard subset (~1B tokens in `uint16`) | Pre-training dense vs. Mixture-of-Experts (MoE) models on high-educational-quality web text before SFT, DPO, and GRPO alignment |

## 4. Architectural Evolution of the GPT Decoder-Only Transformer

The core goal of `gpt-from-scratch` is to implement and benchmark every milestone in the evolution of autoregressive decoder-only Transformers from 2018 to the present. All variants are controlled via a unified `ModelConfig` dataclass so that controlled A/B experiments can isolate the exact impact of each innovation.

### Master Architectural Evolution Matrix

| Component / Dimension | Era 1: Original GPT-1 / GPT-2 (2018–2019) | Era 2: Scaling & Efficient Training (GPT-3 / FlashAttention, 2020–2022) | Era 3: Modern Dense Frontier (LLaMA / GPT-4 Dense Backbone, 2023–2024) | Era 4: Sparse MoE, Latent Attention & Reasoning (DeepSeek-V2/V3 & RLVR Era, 2024–2026) |
| :--- | :--- | :--- | :--- | :--- |
| **Tokenization** | Byte-Level BPE (50,257 vocab in GPT-2) | Byte-Level BPE with split regex rules | Larger vocabulary BPE (100K–128K tokens) for higher compression | 128K+ BPE with dedicated chat, tool, and reasoning (`<think>`) tokens |
| **Positional Encoding** | Learned Absolute Positional Embeddings ($W_{pe} \in \mathbb{R}^{T \times d}$) | Learned Absolute or ALiBi linear biases | [Rotary Position Embedding (RoPE)](https://arxiv.org/abs/2104.09864) applied to $Q, K$ + NTK/YaRN scaling | Decoupled RoPE (in [MLA](https://arxiv.org/abs/2405.04434)) carrying rotary position on a dedicated sub-vector |
| **Normalization** | Post-LN (GPT-1) $\rightarrow$ Pre-LN LayerNorm with mean centering & bias (GPT-2) | Pre-LN LayerNorm (`eps=1e-5`) | Pre-LN [RMSNorm](https://arxiv.org/abs/1910.07467) (no mean centering, no bias, ~10–15% faster kernel) + QK-Norm | Pre-LN [RMSNorm](https://arxiv.org/abs/1910.07467) on residuals and low-rank latent KV bottlenecks |
| **Attention Mechanism** | Standard Causal Multi-Head Attention ([MHA](https://arxiv.org/abs/1706.03762)) with explicit $T \times T$ matrix | IO-Aware [FlashAttention](https://arxiv.org/abs/2205.14135) / Fused SDPA + Sliding Window / Alternating Sparse Attention | [Grouped-Query Attention (GQA)](https://arxiv.org/abs/2305.13245) sharing $K, V$ heads across $G$ query groups | [Multi-Head Latent Attention (MLA)](https://arxiv.org/abs/2405.04434) compressing $K, V$ into a low-rank latent vector $c_t^{KV}$ |
| **Feed-Forward Network (FFN)** | 2-layer MLP with GELU activation ($d \rightarrow 4d \rightarrow d$) | 2-layer GELU MLP with bias removal | 3-projection gated [SwiGLU](https://arxiv.org/abs/2002.05202) ($d_{ff} \approx \frac{8}{3}d$, rounded to multiple of 256, no bias) | Fine-Grained Sparse Mixture-of-Experts ([DeepSeekMoE](https://arxiv.org/abs/2405.04434)) with Shared + Routed SwiGLU Experts |
| **Training Precision & Memory** | FP32 full precision | Mixed Precision (`FP16`/`BF16`), Gradient Accumulation, Activation Checkpointing | `BF16` + `torch.compile` kernel fusion + Chunked Cross-Entropy Loss | `BF16`/`FP8` hybrid concepts, Auxiliary-Loss-Free MoE router bias updates, Multi-Token Prediction (MTP) |
| **Inference & Serving** | Naive full-sequence recomputation per token ($O(T^3)$ total generation) | Contiguous KV Cache ($O(T^2)$ total generation) | GQA KV-Cache compression + Speculative Decoding + INT8/INT4 Quantization | Paged KV Block Management + Compressed Latent KV Cache ($c_t^{KV}$) + Reasoning rollout caches |

### Detailed Mathematical & PyTorch Formulation by Component

#### 4.1 Normalization: LayerNorm vs. RMSNorm
- **Standard LayerNorm (GPT-1 / GPT-2)**: Computes both mean $\mu$ and variance $\sigma^2$ across the hidden dimension $d$:
  $$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$
  In **GPT-1 (Post-LN)**, normalization is applied *after* the residual addition: $x_{l+1} = \text{LN}(x_l + F(x_l))$, which causes large gradient norms near the output layer and requires careful warm-up. In **GPT-2 (Pre-LN)**, normalization moves *inside* the residual branch: $x_{l+1} = x_l + F(\text{LN}(x_l))$, creating an unimpeded identity highway for gradients from output to input.
- **[RMSNorm](https://arxiv.org/abs/1910.07467) (Modern Frontier)**: Drops mean-centering and the bias parameter $\beta$, normalizing purely by the Root Mean Square:
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
  **Expected Observation**: Eliminates one reduction pass per normalization layer, reducing memory bandwidth pressure and accelerating step time by ~7–12% with identical or slightly superior validation perplexity.

#### 4.2 Positional Encoding: Learned Absolute vs. Rotary Position Embedding (RoPE)
- **Learned Absolute Embeddings (GPT-1/2/3)**: Adds a lookup table $W_{pe}[t]$ to token embeddings at the input layer. Cannot extrapolate beyond the trained `block_size` $T$.
- **[RoPE](https://arxiv.org/abs/2104.09864) (Modern Frontier)**: Rotates pairs of features $(q_{2i}, q_{2i+1})$ and $(k_{2i}, k_{2i+1})$ at each attention layer by angle $m \theta_i$, where $m$ is the token position and $\theta_i = \text{base}^{-2i/d_{\text{head}}}$ (typically $\text{base} = 10,000$ or $500,000$):
  $$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$
  Because the inner product $\langle R_m q, R_n k \rangle$ depends solely on the relative distance $(m - n)$ and decays naturally with distance, RoPE injects relative position awareness at every layer without consuming parameters. We also implement **NTK-Aware Dynamic Scaling** to test training at $T=512$ and evaluating at $T=1024$ or $2048$.

#### 4.3 Feed-Forward Networks: GELU MLP vs. SwiGLU
- **Standard GELU MLP (GPT-2)**:
  $$\text{MLP}(x) = W_{\text{proj}}\left(\text{GELU}(W_{\text{fc}} x + b_1)\right) + b_2, \quad d_{\text{ff}} = 4d$$
- **[SwiGLU](https://arxiv.org/abs/2002.05202) (LLaMA / Modern GPTs)**: Uses three bias-free linear projections ($W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ff}}}$ and $W_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d}$) with $\text{Swish}_1(z) = z \cdot \sigma(z) = \text{SiLU}(z)$:
  $$\text{SwiGLU}(x) = W_{\text{down}}\left(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\right)$$
  To keep parameter count and FLOPs matched with a $4d$ standard MLP ($8d^2$ params per layer), the intermediate dimension is scaled to $d_{\text{ff}} = \text{round\_multiple}\left(\frac{2}{3} \cdot 4d, 256\right) = \text{round\_multiple}\left(\frac{8}{3}d, 256\right)$.

#### 4.4 Attention Mechanisms: MHA $\rightarrow$ FlashAttention $\rightarrow$ MQA/GQA $\rightarrow$ MLA
1. **Naive Causal MHA ([Vaswani et al.](https://arxiv.org/abs/1706.03762))**: Explicitly computes $S = \frac{QK^\top}{\sqrt{d_k}} + M_{\text{causal}} \in \mathbb{R}^{B \times H \times T \times T}$, applies `softmax`, dropout, and multiplies by $V$. Materializing the $T \times T$ matrix in GPU High Bandwidth Memory (HBM) creates a quadratic $O(T^2)$ memory bottleneck.
2. **IO-Aware [FlashAttention](https://arxiv.org/abs/2205.14135) (and Pure-Python Tiled Online Softmax Educational Kernel)**: Uses online softmax rescaling (maintaining running row maximum $m(x)$ and normalization sum $\ell(x)$) to compute exact attention in SRAM tiles without writing the $T \times T$ attention matrix to HBM. In training runs, we compare our explicit MHA against PyTorch's fused `F.scaled_dot_product_attention(..., is_causal=True)` and a pure-PyTorch tiled online-softmax reference implementation.
3. **Multi-Query Attention (MQA) & [Grouped-Query Attention (GQA)](https://arxiv.org/abs/2305.13245)**: Reduces the number of Key and Value heads from $H_Q$ to $H_{KV} = H_Q / G$ (where $H_{KV}=1$ is MQA and $1 < H_{KV} < H_Q$ is GQA). During autoregressive decoding, this shrinks the KV cache memory footprint and HBM bandwidth bottleneck by a factor of $G$ (e.g., $4\times$ or $8\times$) with negligible perplexity degradation.
4. **[Multi-Head Latent Attention (MLA)](https://arxiv.org/abs/2405.04434)**: Introduced in DeepSeek-V2/V3, MLA projects the input $h_t \in \mathbb{R}^d$ into a compressed low-rank latent vector $c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$ (where $d_c \ll H_K d_h$) and caches **only $c_t^{KV}$** (plus a small decoupled RoPE key $k_t^R$) during inference. Furthermore, during inference, the up-projection matrices $W^{UK}$ and $W^{UV}$ can be absorbed into $W^Q$ and $W^O$, avoiding expanding keys and values back out at runtime.

#### 4.5 Sparse Mixture-of-Experts (MoE)
- Replaces the single dense SwiGLU FFN with $N_s$ **shared experts** (always active to capture common syntactic/world knowledge) and $N_r$ **routed experts** where a linear router selects Top-$K$ experts per token:
  $$y = \sum_{i=1}^{N_s} \text{FFN}_i^{(s)}(x) + \sum_{j \in \text{TopK}(g(x))} g_j(x) \text{FFN}_j^{(r)}(x)$$
- Implements both **Classical Auxiliary Load-Balancing Loss** (Switch/GShard style) and **Auxiliary-Loss-Free Load Balancing** (DeepSeek-V3 style, dynamically adjusting a non-gradient router bias term $b_j$ based on expert token-load moving averages so routing stays balanced without distorting language modeling gradients).

#### 4.6 Post-Training & Reasoning Pipeline (SFT, LoRA, DPO, GRPO)
- **Supervised Fine-Tuning (SFT) & LoRA**: Implements chat formatting (`<|im_start|>user...<|im_end|><|im_start|>assistant...<|im_end|>`) with target masking (`ignore_index = -100` on prompt tokens) and from-scratch Low-Rank Adaptation ($W' = W_0 + \frac{\alpha}{r} B A$).
- **[Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290)**: Optimizes the policy $\pi_\theta$ directly on preference pairs $(x, y_w, y_l)$ relative to a frozen SFT reference model $\pi_{\text{ref}}$ without training a separate reward model:
  $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma \left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$
- **[Group Relative Policy Optimization (GRPO)](https://arxiv.org/abs/2402.03300)**: Eliminates the value/critic network of PPO (halving memory usage) by sampling a group of $G$ outputs $\{o_1, \dots, o_G\}$ for each prompt $q$, scoring them with a deterministic verifier (e.g., arithmetic/logic problem checker), and computing group-normalized advantages:
  $$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

#### 4.7 Streamlined Checkpointing & Autoregressive Sampling Engine
- **Single-Best Model Architecture (`CheckpointManager`)**:
  - Eliminates redundant intermediate step snapshots (`history/`) and periodic copies (`latest/`), preventing multi-gigabyte cloud drive synchronization congestion.
  - Checkpoint writes trigger **only** when validation loss beats the all-time phase record:
    ```
    checkpoints/<phase_tag>/best/
    ├── best_model.pt          # Full model state dict, optimizer state dict, GradScaler, config
    └── best_meta.json         # Step count, validation loss, perplexity, tokens processed, elapsed time
    ```
  - Resuming training seamlessly loads `best_model.pt`, restores step count and tokens seen, and only saves if the validation loss improves further.
- **Top-$P$ (Nucleus) & Top-$K$ Sampling**:
  - `GPTModel.generate()` combines temperature scaling, Top-$K$ truncation, and Top-$P$ nucleus filtering:
    $$\sum_{i \in V^{(p)}} P(x_i) \ge p$$
  - Truncates the low-probability tail dynamically based on cumulative mass, re-normalizes softmax probabilities, and samples via `torch.multinomial`.

## 5. Standardized Experiment & Observation Logging Framework

Because documenting empirical progress across phases is a primary deliverable of this project, every run uses `src/training/observer.py` to record standardized metrics into `logs/observations/phase_XX_day_YY.md` and `logs/observations/metrics_history.csv`.

### Standard Observation Metrics Captured on Every Run

| Metric Category | Specific Tracked Signals | Measurement Method in PyTorch |
| :--- | :--- | :--- |
| **Model Footprint** | Total Parameters ($P_{\text{total}}$), Active Parameters per Token ($P_{\text{active}}$), Non-Embedding Parameters | Custom module inspection summing `p.numel()` |
| **Training Speed** | Step latency (`ms/step`), Throughput (`tokens/sec`), Model FLOPs Utilization (`MFU %`) | `torch.cuda.Event(enable_timing=True)` synchronized timers + $6 N D$ FLOPs formula |
| **Memory Profile** | Peak Allocated VRAM (`MB`), Peak Reserved VRAM (`MB`), Activation Memory Delta (`MB`) | `torch.cuda.reset_peak_memory_stats()` & `torch.cuda.max_memory_allocated()` |
| **Convergence** | Train Loss, Validation Loss, Validation Perplexity ($\exp(\mathcal{L}_{\text{val}})$), Global Gradient Norm | Periodic evaluation loop over fixed validation shards with `torch.no_grad()` |
| **Inference Efficiency** | Time-to-First-Token (`TTFT ms`), Decoding Speed (`tokens/sec` @ context 128, 512, 1024, 2048), KV-Cache Size (`MB`) | Isolated generation benchmark comparing naive vs. KV-cached vs. GQA/MLA/Quantized |

## 6. Governing Design Decisions for Future Phases 3–7

These decisions apply to future work only. This revision changes documentation; no implementation, completed-phase notebook, checkpoint, cache, observation, or historical result is modified.

| Decision | Future design | Reason |
| :--- | :--- | :--- |
| Preserve completed work | Treat Phase 1/2 records and artifacts as immutable inputs. Use new run identities and opt-in adapters. | Future experiments must not overwrite the completed baseline or silently change its meaning. |
| Separate plan from evidence | Track source-present, integration-pending, experimentally validated and deferred work separately. | SDPA, AMP, dense components and a MoE prototype already exist; notebook names alone do not establish functionality. |
| Make training reproducible | Persist complete run plans, RNG/data state, fixed evaluation windows, schedule horizons and exact checkpoint selection metrics. | Current resume behavior and random evaluation do not establish faithful continuation or fair comparisons. |
| Measure efficiency | Record actual backend/precision, warmed timing distributions, end-to-end cost and peak allocated/reserved memory. | Hardware-specific speedups, exact memory savings and quality gains cannot be promised in advance. |
| Qualify dense variants independently | Compare RMSNorm, RoPE, SwiGLU, GQA and QK normalization before combining accepted changes. | Attribution requires controlled experiments; actual parameter counts and budget differences must be visible. |
| Define cache correctness first | Track capacity, absolute positions and request ownership; test multi-token cached causality and overflow before advanced decoding. | Single-token parity does not establish safe chunked verification, long-context behavior or serving isolation. |
| Distinguish reference code from kernels | Label packed/dequantized weights, paged allocation simulations and optimized runtime backends precisely. | A transparent Python demonstration can teach the algorithm without providing the kernel's speed. |
| Isolate sparse-model effects | Update routing state once per successful optimizer step and compare matched data/compute assumptions. | Forward mutations conflict with recomputation; the existing MoE preset is not compute-matched to the dense model. |
| Gate data scale and research tracks | Start with bounded pilots; keep FineWeb-Edu scale-up, MLA, MTP, context extension and speculative decoding as independent extensions. | Single-GPU time and memory need measurement before committing to larger experiments. |
| Use task-appropriate post-training | Establish correct assistant labels, LoRA and DPO references; gate GRPO on validated rollouts, a verifier and usable reward variation. | The current small-model demonstrations do not establish instruction-following or reasoning capability. |

The [future design specification](future_phase_design.md) defines module responsibilities, tensor/state contracts, notebook gaps, algorithm references and handoff requirements. The [experiment protocol](future_experiments.md) defines data identity, numerical tolerances, compute caps, artifact schemas and completion evidence. The [roadmap](roadmap.md) assigns those requirements to Days 11–36 and preserves the completed phases.

## 7. Mandatory Codebase Architecture: Central Base & Phase-Isolated Extension Standard (DRY Rule)

To prevent code redundancy, eliminate copy-paste drift, and guarantee that earlier phase baselines remain 100% frozen and operational when advancing through the roadmap, all code in this repository strictly adheres to the **Central Base & Phase-Isolated Extension Standard**.

### 7.1 Core Invariants for Current and Future Work

1. **Zero Redundancy / DRY Across Everything**:
   - Shared mechanics, mathematical helpers, base loops, parameter partitioning, device discovery, and collation routines must reside in central base modules.
   - Never duplicate training loops, optimizer group extractors, or forward dispatch methods across phase files.
2. **Phase-Specific Files for Extensions Only**:
   - Each phase maintains its own dedicated file containing *only* what differentiates that phase from the base abstraction.
   - Phase-specific classes must inherit from the corresponding central base class (e.g., `TrainerPhaseX(BaseTrainer)`, `GPTPhaseXBlock(BaseTransformerBlock)`).
3. **Non-Destructive Coexistence & Immutability**:
   - Phase $N$ must NEVER modify, monkey-patch, or break Phase $< N$ code, presets, or checkpoints.
   - Baseline models from previous phases must be able to load, train, and evaluate alongside newer phases in the same environment.
4. **Mandatory Full-Stack Symmetry**:
   Every project phase (Phases 1 through 7 and any future phase/experiment) must feature symmetrical, phase-specific entry points across all repository subsystems:

| Subsystem | Central Base File (Shared Logic) | Phase-Specific Extension Files | Responsibility & Rule |
| :--- | :--- | :--- | :--- |
| **Configurations** | `configs/base.py` | `configs/phase1.py` ... `configs/phase7.py`, `phase7_day34_dpo.py` | Central dataclass `ModelConfig` with validation; phase files define era presets. Re-exported via `src/config.py`. |
| **Models** | `src/model/base.py` | `src/model/phase2_model.py` ... `phase7_model.py`, `phase7_day34_model.py` | `BaseTransformerBlock` & `BaseGPTModel` (weight tying, scaled init, residual dispatch, KV logic); phase files define block layers and DPO wrapper. |
| **Trainers** | `src/training/base_trainer.py` | `src/training/trainer_phase2.py` ... `trainer_phase7.py`, `trainer_phase7_day34.py` | `BaseTrainer` handles precision (`bf16`/`fp16`/`fp32`), microbatch accumulation, independent eval RNG, checkpoint saving, telemetry; phase trainers hook phase-specific objectives. |
| **Optimizers** | `src/training/optimizer_base.py` | `src/training/optimizer_phase3.py` ... `optimizer_phase6.py` | `partition_parameter_groups()`, `build_adamw_optimizer()`, fused detection; phase files provide thin aliases/specializations. |
| **Benchmarks** | `src/training/benchmark_base.py` | `src/training/benchmark_phase2.py` ... `benchmark_phase7.py` | `run_isolated_benchmark()` provides warmup discarding, CUDA synchronization, and statistical latency aggregation. |
| **Data Pipelines** | `src/data/base_dataset.py` | `src/data/phase1_data.py`, `phase2_data.py`, `phase7_data.py` | Memmap loading, causal offset slicing ($y = x[1:]$), padding collation; phase files implement dataset classes. |
| **Post-Training** | `src/alignment/` | `src/alignment/dataset.py`, `trainer.py`, `lora.py`, `dpo.py` | Common SFT collator, prompt masking fixtures, LoRA wrappers, DPO loss formulation, and GRPO rollout framework. |
| **Pre-Flight Audits** | `scripts/verify_common.py` | `scripts/verify_phase1.py` ... `scripts/verify_phase7.py`, `verify_phase7_day34.py` | Unified `run_check` and `execute_audit_suite`; each phase provides its self-contained pre-flight audit. |
| **Master Audit** | `scripts/verify_all.py` | Aggregates all phase audits | Must pass 100% prior to any cloud GPU dispatch (17 master checks). |
| **Unit Tests** | `tests/` | `tests/test_phase1_foundation.py` ... `test_phase7_day36_capstone.py` | Symmetrical test coverage across all 7 phases with zero test regression (215 unit tests). |

### 7.2 Protocol for Future AI Assistants and Developers

When continuing work in another chat or session:
1. **Never copy-paste existing code into a new file.** If logic is shared, refactor or locate it in the appropriate central `base_*.py` module.
2. **When implementing a new phase or feature (e.g., Phase 7 Day 33 LoRA, Day 34 DPO, Day 35 GRPO):**
   - Place configuration presets in `configs/phase7.py` (or new phase config).
   - Place dataset logic in `src/data/phaseX_data.py` or `src/alignment/`.
   - Place trainer specializations in `src/training/trainer_phaseX.py` or `src/alignment/`.
   - Place model variations in `src/model/phaseX_model.py` inheriting from `BaseTransformerBlock` / `BaseGPTModel`.
   - Implement or extend `scripts/verify_phaseX.py` using `scripts/verify_common.py`.
   - Add unit tests in `tests/test_phaseX_*.py`.
3. **Run the complete test and verification suite** (`pytest tests -v` and `python scripts/verify_all.py`) to confirm zero regressions across prior phases.
4. **Synchronize lightweight code** using `python scripts/sync_to_upload.py` and verify upload size remains strictly $< 5.0\text{ MB}$.
5. **Strict Secret Management & Zero Credential Leaks**:
   - Never hardcode API keys or Hugging Face tokens in code, configs, or notebooks.
   - Store secrets locally in `.env` (which is strictly ignored by `.gitignore`).
   - Provide clean `.env.example` templates with redacted placeholder values.
   - Resolve credentials at runtime using `resolve_hf_token()`, falling back to Google Colab userdata secrets (`from google.colab import userdata; userdata.get('HF_TOKEN')`) when running in cloud runtimes.

---

## 8. Phase 7 Post-Training Alignment Architecture (SFT, LoRA, DPO, GRPO & Capstone Showdown)

Phase 7 defines the post-training alignment stack targeting the 42.8M parameter **Era 4 Sparse DeepSeekMoE** base model pre-trained in Phase 6.

### 8.1 Supervised Fine-Tuning (SFT) with Strict Prompt Masking
- **Causal Offset & Target Alignment**: SFT requires formatting inputs as `x = tokens[:-1]` and targets as `y = tokens[1:]`.
- **Zero Prompt Gradient Leakage**: Prompt tokens are masked with label `-100`. The loss is evaluated strictly over assistant completion tokens:
  $$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|Y|} \sum_{t \in Y} \log \pi_\theta(y_t \mid x, y_{<t})$$
  Verified with exact $0.00\text{e+}00$ backward gradient leakage onto prompt embeddings.
- **Empirical Validation**: Converged from baseline NLL 1.8181 to **`1.3052` (PPL `3.69`)** on 5,000 instruction-story pairs (`checkpoints/phase7_sft_moe/best/best_model.pt`).

### 8.2 Parameter-Efficient Fine-Tuning (LoRA on Sparse DeepSeekMoE)
- **Low-Rank Decomposition**: Injects low-rank adapter matrices $W = W_0 + \frac{\alpha}{r} B A$, where $B \in \mathbb{R}^{d_{\text{out}} \times r}$ is initialized to zero and $A \in \mathbb{R}^{r \times d_{\text{in}}}$ is initialized from $\mathcal{N}(0, \sigma^2)$.
- **Parameter Footprint**: With rank $r=8$ and $\alpha=16.0$ on `q_proj` and `v_proj` across all 6 Transformer layers, only **`61,440` parameters (0.143% of the base model)** are trained while $42.8\text{M}$ base parameters remain strictly frozen.
- **In-Place Weight Merging**: Merges adapter weights into the base projections with zero inference latency overhead and numerical parity $< 6\times 10^{-8}$.
- **Empirical Validation**: Converged to **`1.4469` (PPL `4.25`)**, capturing 78.9% of full SFT gain with a **`248.6 KB`** adapter checkpoint (2,071x compression).

### 8.3 Direct Preference Optimization (DPO) Architecture
- **Implicit Bradley-Terry Reward Parameterization**: DPO (Rafailov et al., 2023) reparameterizes the latent reward function directly through the policy $\pi_\theta$ and an immutable reference model $\pi_{\text{ref}}$:
  $$r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$
- **Closed-Form Loss Objective**:
  $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \left( \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right) \right]$$
- **Step-0 Theoretical Invariant**: When $\pi_\theta \equiv \pi_{\text{ref}}$, the log ratios vanish and the loss equals:
  $$\mathcal{L}_{\text{DPO}}\big|_{t=0} = -\log \sigma(0) = \ln(2) \approx 0.693147$$
  Verified mathematically and empirically before optimization begins ($1.90\text{e-}9$ numerical discrepancy $< 1\text{e-}6$).
- **Reference Policy Freezing**: The reference model is frozen with `requires_grad=False` and placed in `eval()` mode. Backpropagation produces strictly $0.00\text{e+}00$ reference gradient.
- **Completion-Only Log-Probabilities**: All prompt tokens and padding positions are masked with label `-100`, computing $\log \pi(y \mid x)$ exclusively across response tokens to prevent prompt length bias.
- **Empirical Validation**: Converged to **`1.26e-6`** loss, achieving **`100.0%` pairwise validation preference accuracy** and **`+17.84` implicit reward margin** across 150 optimization steps on NVIDIA L4 GPU (`checkpoints/phase7_dpo_moe/best/best_model.pt`).

### 8.4 Group Relative Policy Optimization (GRPO) Mathematical Formulations
- **Group-Relative Normalized Advantage**: Eliminates critic/value networks by sampling $G$ diverse rollouts $\{y_i\}_{i=1}^G$ per prompt $x$ and standardizing rewards relative to the group empirical mean and standard deviation:
  $$\hat{A}_i = \frac{R(x, y_i) - \text{mean}(\{R_j\}_{j=1}^G)}{\text{std}(\{R_j\}_{j=1}^G) + \epsilon}$$
- **Clipped PPO-Style Surrogate with Analytical Token-Level KL**:
  $$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left[ \min\left( r_{i,t}(\theta) \hat{A}_i, \, \text{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_i \right) - \beta \, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})_t \right]$$
  where $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x, y_{i,<t})}$ and the unbiased token KL divergence is:
  $$D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})_t = \frac{\pi_{\text{ref}}(y_{i,t} \mid \dots)}{\pi_\theta(y_{i,t} \mid \dots)} - \log \frac{\pi_{\text{ref}}(y_{i,t} \mid \dots)}{\pi_\theta(y_{i,t} \mid \dots)} - 1$$
- **Zero-Variance Cold Start Elimination**: When group rewards are uniform, raw sample variance drops to 0. A composite reward combining format shaping ($R_{\text{format}} \in \{0.0, 0.5, 0.8, 1.0\}$) and deterministic answer correctness ($R_{\text{acc}} \in \{0.0, 1.0\}$) guarantees active advantage updates across all training iterations.
- **Degenerate Rollout Bounding**: Bounding `min_new_tokens=14` eliminates premature `<think><|endoftext|>` reward hacking and stabilizes completion lengths at $\sim 87\text{ tokens}$.
- **Empirical Validation**: Achieved **`2.50%`** held-out validation Pass@1 accuracy (5.2% peak training accuracy) and **`82.5%`** format adherence on `openai/gsm8k` with **`3.82 PPL`** on TinyStories (confirming zero alignment tax).

### 8.5 Capstone Multi-Track Qualification & Era-Spanning Showdown (Day 36)
- **Model Lineage Registry & Checkpoint Provenance**: Standardizes provenance tracking across all 9 canonical models from Phase 2 through Phase 7 Day 35.
- **Adaptive Dimension Reconciliation Across Eras**: Resolves architectural dimension variations between eras dynamically from checkpoint metadata and state dict shapes (`block_size`, `vocab_size`, `n_embd`, `expert_hidden_dim`) prior to model instantiation.
- **Alignment Tax Auditor**: Enforces the contract $\Delta\text{PPL}_{\text{tax}} = \text{PPL}_{\text{post-align}} - \text{PPL}_{\text{pre-align}} \le +0.50$ relative to the 3.64 PPL anchor model, confirming zero catastrophic forgetting across SFT ($+0.05$), DPO ($+0.07$), and GRPO ($+0.18$).
- **Standardized Multi-Track Evaluation Protocol**: Orchestrates side-by-side automated qualitative generation and scoring across 8 standardized prompts spanning Fluency, SFT, DPO, and Math tracks.
- **Artifact Export & Leaderboard**: Formats and exports master CSV leaderboards (`capstone_leaderboard.csv`), structured evaluation summaries (`phase7_day36_capstone.md`), and full side-by-side completion catalogs (`phase7_day36_showdown_completions.md`).
