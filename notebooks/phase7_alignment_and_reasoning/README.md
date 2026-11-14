# Phase 7: Post-Training Alignment, Preferences & Reasoning (`notebooks/phase7_alignment_and_reasoning/`)

This directory contains the Colab GPU execution notebooks for **Phase 7 (Days 32–36)**.

### Architectural Focus: Frontier Sparse DeepSeekMoE
Phase 7 focuses exclusively on aligning and post-training the frontier **Phase 6 Sparse DeepSeekMoE Model** (42.8M parameters, 1 Shared + 8 Routed Experts, Top-2 Routing with Dynamic Selection Bias), advancing it into an instruction-following and reasoned assistant.

---

## 📅 Phase 7 Milestone Roadmap

| Milestone | Dedicated MoE Notebook | Hugging Face Dataset | Target Checkpoint | Core Health Audit |
| :--- | :--- | :--- | :--- | :--- |
| **Day 32: SFT with Prompt Masking** | [`01b_sft_phase6_moe.ipynb`](./01b_sft_phase6_moe.ipynb) | [`roneneldan/TinyStoriesInstruct`](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) | `checkpoints/phase7_sft_moe/best/` | 100-sequence router entropy before vs. after SFT |
| **Day 33: LoRA Adapters vs. Full SFT** | [`02_lora_phase6_moe.ipynb`](./02_lora_phase6_moe.ipynb) | [`roneneldan/TinyStoriesInstruct`](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) | `checkpoints/phase7_lora_moe/best/` | MoE router/shared/expert LoRA adapter gradient isolation |
| **Day 34: Direct Preference Optimization (DPO)** | `03_dpo_phase6_moe.ipynb` | [`Richard-Sieg-TH-Koln/anlp-tinystories-dpo-gpt2`](https://huggingface.co/datasets/Richard-Sieg-TH-Koln/anlp-tinystories-dpo-gpt2) | `checkpoints/phase7_dpo_moe/best/` | Frozen SFT reference policy & completion-only implicit reward |
| **Day 35: Deterministic Verifier & GRPO** | `04_grpo_phase6_moe.ipynb` | [`ChilleD/SVAMP`](https://huggingface.co/datasets/ChilleD/SVAMP) + [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | `checkpoints/phase7_grpo_moe/best/` | Group reward normalization & policy ratio clipping |
| **Day 36: Capstone Showdown** | `05_final_alignment_evaluation.ipynb` | Multi-benchmark held-out test splits | N/A | Alignment tax evaluation & base retention scorecard |

---

## 🛡️ Execution & Invariant Contracts

1. **Prompt Loss Masking**: All SFT stages enforce `input_ids = tokens[:-1]`, `labels = masked_tokens[1:]` with prompt tokens and padding set to `-100`. Backprop produces strictly $0.00\text{e+}00$ gradient on prompt tokens.
2. **MoE Routing Health**: Monitored across all 8 routed experts before and after alignment over 100 validation sequences to guarantee zero routing collapse (maintaining entropy $\sim \ln(8) \approx 2.079$).
3. **EOS Early Termination**: Generates with native `eos_token_id=50256` up to `max_new_tokens=200` to prevent truncation.
4. **Base-Task Retention**: Continuous evaluation of standard language modeling perplexity on pre-training validation data to guard against catastrophic forgetting.
