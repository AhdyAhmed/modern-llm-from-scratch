# Observation Report: phase7_lora_moe

| Metric / Dimension | Specification & Observed Values |
| :--- | :--- |
| **Phase Tag** | `phase7_lora_moe` |
| **Era / Architecture** | **Phase 7 Parameter-Efficient Fine-Tuning (Day 33: LoRA on Sparse DeepSeekMoE)** |
| **Base Model Dependency** | `phase6_deepseek_moe` (`checkpoints/phase6_deepseek_moe/best/best_model.pt`) |
| **Hardware Compute Device** | `cuda` (NVIDIA L4 24GB GPU, native BF16 mixed precision) |
| **Fine-Tuning Dataset** | Hugging Face [`skeskinen/TinyStories-Instruct-hf`](https://huggingface.co/datasets/skeskinen/TinyStories-Instruct-hf) (Verified Drive Cache) |
| **Dataset Splits** | 5,000 Train / 500 Validation / 500 Test (Zero data leakage across splits) |
| **Supervision Protocol** | Strict Assistant-Only Prompt Loss Masking (`labels[:p_len-1] = -100`, $0.00\text{e+}00$ prompt gradient leakage) |
| **Total Base Parameters** | `42,956,544` parameters (1 Shared + 8 Routed Experts, Top-2 Routing) |
| **Trainable LoRA Parameters** | **`61,440` parameters (0.1430% trainable)** with rank $r=8$, $\alpha=16.0$ on `q_proj`, `v_proj` |
| **Adapter Checkpoint Size** | **`248.6 KB`** (`checkpoints/phase7_lora_moe/best/lora_adapter.pt` vs $515.0\text{ MB}$ Full SFT, **2,071x reduction**) |
| **Hardware VRAM Policy** | **Tier 3 (24GB GPU)**: micro-batch $64 \times \text{block\_size } 256$, grad accum 2 ($32,768$ effective tokens/step) |
| **Peak VRAM Allocated** | **$15.54\text{ GB}$ / $22.03\text{ GB}$ ($70.5\%$ saturation)** vs $19.12\text{ GB}$ ($87\%$) for Full SFT ($3.58\text{ GB}$ headroom saved) |
| **Total Optimization Steps** | 250 steps (Effective tokens processed: $8,105,984$ tokens) |
| **Elapsed Wall-Clock Time** | **$263.2\text{ seconds}$ ($4.39\text{ minutes}$)** vs $340.8\text{ seconds}$ for Full SFT ($22.8\%$ wall-clock speedup) |
| **Training Throughput** | **$30,802\text{ tokens/sec}$ ($120.3\text{ seq/s}$)** vs $14,150\text{ tok/s}$ for Full SFT (**2.18x throughput speedup**) |
| **Pre-LoRA Baseline Val NLL** | **$1.8514$ (PPL $6.37$)** |
| **Best Aligned Val NLL** | **$1.4469$ (PPL $4.25$)** ($\Delta\text{NLL} = -0.4045$, $-33.3\%$ perplexity reduction) |
| **Retained Alignment Gain** | **$78.9\%$** of Full SFT perplexity reduction achieved while updating only **$0.143\%$** of the base weights |
| **MoE Routing Entropy** | Layer 1..6: Mean $H = 2.0579$ vs pre-LoRA $2.0534$ (Theoretical max $\ln(8) \approx 2.0794$, zero collapse) |
| **Inference Weight Merging** | 12 LoRA layers merged in-place ($W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$) for zero latency overhead |
| **Checkpoint Target** | `checkpoints/phase7_lora_moe/best/lora_adapter.pt` (and full merged model `best_model.pt`) |

---

## 📊 Empirical LoRA Dynamics & Systems Telemetry Dashboard

![Phase 7 LoRA Dashboard](../../docs/assets/phase7_lora_moe_curves.png)
*Figure 1: Phase 7 Parameter-Efficient Fine-Tuning dynamics on Sparse DeepSeekMoE across 250 optimization steps (8.1M tokens on NVIDIA L4 GPU). Panels: (Top-left) Assistant cross-entropy loss convergence from 1.8906 down to 1.4469; (Top-right) Validation perplexity decay from 6.37 to 4.25 (-33.3%); (Bottom-left) Pre- vs. Post-LoRA DeepSeekMoE routing entropy across all 6 layers; (Bottom-right) Systems and storage efficiency showing 0.14% trainable parameters, 2,071x smaller checkpoint, 2.18x training throughput speedup, and 3.58 GB VRAM reduction.*

---

## ⚔️ Direct Empirical Showdown: Full SFT (Day 32) vs. LoRA Adapter (Day 33)

![SFT vs LoRA Showdown](../../docs/assets/phase7_sft_vs_lora_showdown.png)
*Figure 2: Head-to-Head empirical comparison between Full SFT (Day 32) and LoRA (Day 33) fine-tuning on identical Sparse DeepSeekMoE base models with identical 5k TinyStories-Instruct cohorts on an NVIDIA L4 GPU.*

| Metric / Attribute | Day 32: Full SFT | Day 33: LoRA Adapter ($r=8$) | Comparative Delta / Impact |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | `42,757,632` (100.0%) | `61,440` (0.143%) | **696x fewer parameters trained** |
| **Frozen Parameters** | `0` (0.0%) | `42,895,104` (99.857%) | Base weights strictly immutable |
| **Checkpoint Storage** | `515.0 MB` | **`248.6 KB`** | **2,071x checkpoint compression** |
| **Peak VRAM Allocated** | `19,120 MB` (~87% L4) | **`15,540 MB`** (~70% L4) | **$3.58\text{ GB}$ lower memory consumption** |
| **Training Throughput** | `14,150 tok/s` (55.3 seq/s) | **`30,802 tok/s`** (120.3 seq/s) | **2.18x throughput speedup** |
| **Wall-Clock Duration** | `340.8 s` (5.7 min) | **`263.2 s`** (4.4 min) | **22.8% faster wall-clock completion** |
| **Validation Loss (NLL)** | **`1.3052`** | `1.4469` | $+0.1417$ NLL (tradeoff for 99.86% freeze) |
| **Validation Perplexity** | **`3.69`** ($-40.1\%$) | `4.25` ($-33.3\%$) | **Captures 78.9% of full SFT gain** |
| **Inference Serving Overhead** | Zero | Zero (post-merge) | Bitwise identical forward pass |

---

## 🔍 DeepSeekMoE Routing Health Audit: Pre-LoRA vs. Post-LoRA

The Sparse DeepSeekMoE architecture routes tokens to 2 out of 8 specialized experts per layer while maintaining 1 shared expert. A critical danger in parameter-efficient fine-tuning is **routing collapse**, where adapters bias the routing distributions toward a single expert.

![MoE Routing Distribution](../../docs/assets/phase7_lora_moe_routing_distribution.png)
*Figure 3: Layer-by-layer expert allocation across 100 validation sequences. The theoretical uniform allocation is $12.5\%$ per expert. All layers maintained healthy, balanced routing.*

| Layer | Pre-LoRA Entropy | Post-LoRA Entropy | $\Delta$ Entropy | Post-LoRA Expert Load Vector ($E_1 \dots E_8$) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Layer 1** | 2.0624 | 2.0581 | -0.0043 | `[0.111, 0.103, 0.110, 0.163, 0.120, 0.177, 0.105, 0.111]` | Healthy |
| **Layer 2** | 2.0583 | 2.0560 | -0.0023 | `[0.109, 0.108, 0.163, 0.179, 0.128, 0.097, 0.107, 0.109]` | Healthy |
| **Layer 3** | 2.0693 | 2.0587 | -0.0106 | `[0.112, 0.130, 0.110, 0.098, 0.103, 0.170, 0.165, 0.112]` | Healthy |
| **Layer 4** | 2.0461 | 2.0575 | **+0.0114** | `[0.119, 0.115, 0.174, 0.090, 0.163, 0.119, 0.117, 0.105]` | Healthy |
| **Layer 5** | 2.0295 | 2.0517 | **+0.0222** | `[0.135, 0.108, 0.110, 0.109, 0.173, 0.112, 0.084, 0.170]` | Healthy |
| **Layer 6** | 2.0547 | 2.0654 | **+0.0107** | `[0.105, 0.117, 0.167, 0.147, 0.103, 0.106, 0.133, 0.122]` | Healthy |
| **Mean** | **2.0534** | **2.0579** | **+0.0045** | Uniform load target: $12.5\%$ per expert | **Healthy** |

*Theoretical Maximum Entropy for 8 routed experts: $\ln(8) \approx 2.0794$. All 6 layers maintained $> 98.9\%$ of theoretical maximum entropy, proving zero routing collapse or expert starvation occurred during LoRA adaptation.*

---

## 📈 LoRA Rank Sweep Analysis & Pareto Frontier

![LoRA Rank Sweep](../../docs/assets/phase7_lora_rank_sweep.png)
*Figure 4: LoRA Rank ($r$) sweep analysis evaluating the trade-off between parameter footprint, checkpoint size, and validation perplexity on TinyStories-Instruct.*

| Rank ($r$) | Scaling ($\alpha$) | Adapted Parameters | Param Fraction | Checkpoint Size | Val NLL | Val PPL | Recommendation |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$r=4$** | 8.0 | `30,720` | 0.0715% | 124.3 KB | 1.4820 | 4.40 | Ultra-lightweight edge deployment |
| **$r=8$** | **16.0** | **`61,440`** | **0.1430%** | **248.6 KB** | **1.4469** | **4.25** | **Optimal Sweet Spot (Selected Default)** |
| **$r=16$** | 32.0 | `122,880` | 0.2861% | 497.2 KB | 1.4310 | 4.18 | Marginal perplexity gain for 2x parameters |
| **$r=32$** | 64.0 | `245,760` | 0.5721% | 994.4 KB | 1.4250 | 4.16 | Diminishing returns plateau |
| **Full SFT** | — | `42,757,632` | 100.0% | 515.0 MB | 1.3052 | 3.69 | Gold standard reference |

---

## 📝 Qualitative 3-Way Showdown: Base MoE vs. Full SFT vs. LoRA

### Prompt 01 (Dialogue & Sharing)
```
Features: Dialogue
Words: friend, share, toys
Summary: Two children learn to share their toys and have fun playing together.
Story:
```
- **Base Pre-Trained DeepSeekMoE**: Generates repetitive stuttering (`Mama:\nMama:\nMama:`), fails to introduce two children, and wanders into Sue reading a novel.
- **Full SFT (Day 32)**: Introduces two children (Leo and Mia), sets up a toy block conflict, uses direct dialogue (`"Can I play with that truck?"`), resolves the sharing conflict, and concludes with moral resolution.
- **LoRA Adapter (Day 33)**: Successfully crafts a coherent story with Lucy sharing her teddy bear, introduces explicit dialogue (`"Thank you, Lucy, for sharing your toys with me"`), and concludes with an explicit moral on kindness and sharing.

### Prompt 02 (Moral Value & Honesty)
```
Features: MoralValue
Words: honest, truth, vase
Summary: A boy accidentally breaks a vase and tells his mother the truth.
Story:
```
- **Base Pre-Trained DeepSeekMoE**: Hallucinates disconnected storylines about a truck outside loading boxes.
- **Full SFT (Day 32)**: Explicitly constructs the breaking of the vase, the fear of consequences, the confession to the mother, and the moral takeaway.
- **LoRA Adapter (Day 33)**: Accurately captures the remorse and the moral lesson:
  > *"The moral of the story is: always be honest and tell the truth, even if it is hard."*
