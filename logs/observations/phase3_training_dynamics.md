# Observation Report: phase3_training_dynamics

| Metric | Observed Value |
| :--- | :--- |
| Phase Tag | `phase3_training_dynamics` |
| Era / Architecture | Era 2 GPT-2 + FlashAttention SDPA + Mixed Precision |
| Device | `cuda` (GPU runtime with native BF16) |
| Total Parameters | `30,018,816` |
| Precision Policy | `bf16` (autocast without loss scaler) |
| Attention Mechanism | Fused `scaled_dot_product_attention` (`use_flash_sdp=True`) |
| Optimizer | Fused AdamW with Disjoint Parameter Grouping |
| Best Validation Loss / Perplexity | `1.4218` / `4.14` (checkpoint saved at step 13,000) |
| Post-Training 20-Batch Eval Loss / PPL | `1.4183` / `4.13` |
| Tokens Processed | `212,992,000` |
| Training Throughput | `9,681.0 tokens/sec` |
| Peak Training VRAM Allocated | `10,693 MB` (Reserved: `13,700 MB`) |
| Elapsed Training Wall-Clock | `22,000.9 s` (`366.7 min` / ~6.1 hours) |
| Inference Throughput | `267.7 tokens/sec` (+28.1% vs Phase 2's 209.0 tok/s) |
| Inference Inter-Token Latency | `3.74 ms/token` (vs Phase 2's 4.77 ms/token) |
| Checkpoint Destination | `checkpoints/phase3_training_dynamics/best/best_model.pt` |

---

## 📈 Visual Telemetry Dashboards

### 1. Phase 3 Training Dynamics Dashboard
![Phase 3 Training Dashboard](../../docs/assets/phase3_training_dynamics_curves.png)

### 2. Cross-Era Comparative Showdown (Phase 2 Baseline vs. Phase 3 FlashAttention + BF16)
![Phase 2 vs Phase 3 Showdown](../../docs/assets/phase2_gpt2_baseline_vs_phase3_training_dynamics.png)

---

## 🔍 Key Empirical Takeaways

1. **Numerical Stability & Convergence**: Native `bf16` mixed precision trained stably across 13,000 steps without NaN/Inf overflows and without needing dynamic loss scaling (`GradScaler`). Validation loss converged from $10.97 \to 1.4218$ (Perplexity 4.14).
2. **Inference Acceleration**: FlashAttention SDPA kernel fusion delivered a **+28.1% generation speedup** during inference (267.7 tokens/sec vs 209.0 tokens/sec in Phase 2 baseline), dropping per-token decode latency from **4.77 ms/token down to 3.74 ms/token**.
3. **Disjoint Weight Decay**: Optimizer grouping strictly partitioned 2D+ weights (decayed at 0.1) from 1D biases and LayerNorm parameters (0.0 weight decay), preserving normalizer dynamic range.
4. **Zero-Contamination Preservation**: All Phase 2 baseline models, notebooks, checkpoints, and code artifacts remain completely intact and independently verifiable.
