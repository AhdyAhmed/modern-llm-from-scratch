# Phase 7: Post-Training Alignment, Preferences & Reasoning (`notebooks/phase7_alignment_and_reasoning/`)

This directory contains the Colab GPU execution notebooks for **Phase 7 (Days 32–36)**.

### Architectural Focus: Frontier Sparse DeepSeekMoE
Phase 7 focuses exclusively on aligning and post-training the frontier **Phase 6 Sparse DeepSeekMoE Model** (42.8M parameters, 1 Shared + 8 Routed Experts, Top-2 Routing with Dynamic Selection Bias), advancing it into an instruction-following and reasoned assistant.

---

## 📅 Phase 7 Milestone Roadmap

| Milestone | Dedicated MoE Notebook | Hugging Face Dataset | Target Checkpoint | Status & Ground-Truth Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Day 32: SFT with Prompt Masking** | [`01b_sft_phase6_moe.ipynb`](./01b_sft_phase6_moe.ipynb) | [`skeskinen/TinyStories-Instruct-hf`](https://huggingface.co/datasets/skeskinen/TinyStories-Instruct-hf) | `checkpoints/phase7_sft_moe/best/` | **COMPLETED & VALIDATED** (Val NLL `1.3052`, PPL `3.69`, 5,000 examples, 515.0 MB) |
| **Day 33: LoRA Adapters vs. Full SFT** | [`02_lora_phase6_moe.ipynb`](./02_lora_phase6_moe.ipynb) | [`skeskinen/TinyStories-Instruct-hf`](https://huggingface.co/datasets/skeskinen/TinyStories-Instruct-hf) | `checkpoints/phase7_lora_moe/best/` | **COMPLETED & VALIDATED** (Val NLL `1.4469`, PPL `4.25`, 61.4K params, **248.6 KB adapter**) |
| **Day 34: Direct Preference Optimization (DPO)** | [`03_dpo_phase6_moe.ipynb`](./03_dpo_phase6_moe.ipynb) | [`tanquangduong/TinyStories_Preference`](https://huggingface.co/datasets/tanquangduong/TinyStories_Preference) | `checkpoints/phase7_dpo_moe/best/` | **COMPLETED & VALIDATED** (DPO Loss `1.26e-6`, **100.0% Pref Acc**, `+17.84` margin, 9,000 pairs) |
| **Day 35: Deterministic Verifier & GRPO** | `04_grpo_phase6_moe.ipynb` | [`ChilleD/SVAMP`](https://huggingface.co/datasets/ChilleD/SVAMP) + [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | `checkpoints/phase7_grpo_moe/best/` | **NEXT MILESTONE** (Group reward normalization & policy ratio clipping) |
| **Day 36: Capstone Showdown** | `05_final_alignment_evaluation.ipynb` | Multi-benchmark held-out test splits | N/A | Alignment tax evaluation & base retention scorecard |

---

## 🚀 Day 34 DPO Execution & Configuration Guide

Notebook: [`03_dpo_phase6_moe.ipynb`](./03_dpo_phase6_moe.ipynb)

### 1. Dataset Configuration
The DPO training pipeline streams the verified [`tanquangduong/TinyStories_Preference`](https://huggingface.co/datasets/tanquangduong/TinyStories_Preference) dataset with the following split sizes:
```python
splits = build_dpo_dataset(
    dataset_name='tanquangduong/TinyStories_Preference',
    max_train=9000,
    max_val=500,
    max_test=500,
    use_huggingface=True,
)
```

### 2. Model Initialization & Invariants
- **Policy Model**: Initialized from `checkpoints/phase7_sft_moe/best/best_model.pt` (fallback: `phase6_deepseek_moe`). Fully trainable (`requires_grad=True`).
- **Reference Model**: Initialized with identical weights from the SFT checkpoint. Strictly frozen (`requires_grad=False`, `eval()` mode).
- **Step-0 Theoretical Invariant**: At step 0 when $\pi_\theta = \pi_{\text{ref}}$, loss is strictly verified to match $\ln(2) \approx 0.693147$ within $< 10^{-6}$.
- **Temperature Hyperparameter**: $\beta = 0.1$.
- **Implicit Reward Function**: $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$.
- **Supervision Masking**: Prompt tokens masked with `-100`, log-probabilities computed strictly over completion tokens.

### 3. Empirical Results Summary (NVIDIA L4 24GB GPU)
- **Optimization Steps**: 150 steps (Tier 3 VRAM policy: micro-batch 24, grad accum 2).
- **Validation DPO Loss**: Converged from $0.6931$ down to **$1.2621 \times 10^{-6}$**.
- **Validation Preference Accuracy**: **`100.0%`** (zero held-out pairwise inversions).
- **Implicit Reward Margin ($\Delta r$)**: **`+17.8383`** ($+8.92$ on chosen vs. $-8.92$ on rejected).
- **Completion Lengths**: Chosen average **$185.35\text{ tokens}$**, Rejected average **$68.94\text{ tokens}$**.
- **Routing Health**: Stable load distribution across all 8 routed experts (entropy $H \approx 2.06$).

---

## 🛡️ Execution & Invariant Contracts

1. **Prompt Loss Masking**: All SFT stages enforce `input_ids = tokens[:-1]`, `labels = masked_tokens[1:]` with prompt tokens and padding set to `-100`. Backprop produces strictly $0.00\text{e+}00$ gradient on prompt tokens.
2. **MoE Routing Health**: Monitored across all 8 routed experts before and after alignment over 100 validation sequences to guarantee zero routing collapse (maintaining entropy $\sim \ln(8) \approx 2.079$).
3. **EOS Early Termination**: Generates with native `eos_token_id=50256` up to `max_new_tokens=200` to prevent truncation.
4. **Base-Task Retention**: Continuous evaluation of standard language modeling perplexity on pre-training validation data to guard against catastrophic forgetting.
