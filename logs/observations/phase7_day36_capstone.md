# Project Master Leaderboard & Capstone Lineage

| Phase / Tag | Era / Description | Total Params | Trainable Params | Checkpoint Size | Best Step | Primary Metric | Base PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase2_gpt2_baseline` | Era 1: Baseline GPT-2 | 30,018,816 | 30,018,816 (100.0%) | 343.6 MB | 13,000 | val_loss: **1.39** | 4.02 |
| `phase3_training_dynamics` | Era 2: Flash SDPA & Fused AdamW | 30,018,816 | 30,018,816 (100.0%) | 343.6 MB | 13,000 | val_loss: **1.42** | 4.14 |
| `phase4_modern_dense` | Era 3: Modern Frontier Dense | 28,741,632 | 28,741,632 (100.0%) | 329.0 MB | 8,666 | val_loss: **1.33** | 3.78 |
| `phase6_deepseek_moe` | Era 4: Sparse DeepSeekMoE Pre-Train | 42,895,104 | 42,895,104 (100.0%) | 491.2 MB | 8,666 | val_loss: **1.29** | 3.64 |
| `phase7_sft_moe` | Era 4 Post-Train: Full SFT | 42,757,632 | 42,757,632 (100.0%) | 491.2 MB | 250 | assistant_nll: **1.31** | 3.69 |
| `phase7_lora_moe` | Era 4 Post-Train: LoRA Adapter | 42,895,104 | 61,440 (0.14%) | 248.6 KB | 250 | assistant_nll: **1.45** | 4.25 |
| `phase7_dpo_moe` | Era 4 Post-Train: Direct Preference (DPO) | 42,757,632 | 42,757,632 (100.0%) | 491.2 MB | 150 | dpo_loss: **0.0000** | 3.71 |
| `phase7_advanced_math_sft_moe` | Era 4 Post-Train: CoT SFT Warmup | 42,757,632 | 42,757,632 (100.0%) | 491.2 MB | 425 | val_loss: **2.09** | 8.08 |
| `phase7_grpo_moe` | Era 4 Post-Train: Pure GRPO Reasoning | 42,757,632 | 42,757,632 (100.0%) | 491.2 MB | 75 | pass@1_accuracy: **0.0250** | 3.82 |
