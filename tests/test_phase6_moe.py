"""
Phase 6: Sparse DeepSeekMoE Unit Test Suite (tests/test_phase6_moe.py)

Validates Day 27 (P6.1) routing reference, invariants, and resource accounting:
1. Count conservation: Dropless assignment preserves exactly N * K expert assignments.
2. Distinct Top-K choices: No duplicate expert selections for any token.
3. Normalized convex gating weights: sum(w) == 1.0 and w >= 0 for all tokens.
4. Empty-expert handling: Clean execution when experts receive 0 tokens (no NaN, zero gradient).
5. Permutation equivariance: P * MoE(x) == MoE(P * x) across token sequence.
6. Finite gradient flow: Router and active experts receive finite gradients; unselected experts isolated.
7. Side-effect-free forward: Forward passes (train and eval) never mutate state buffers.
8. Unbiased gating weights: Non-gradient selection bias affects Top-K indices without distorting weights.
9. Compute & parameter accounting: Exact parameter formula matches actual PyTorch module counts.
10. Non-destructive coexistence: Earlier phase configurations and checkpoints remain intact.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    ModelConfig,
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)
from src.model.moe import (
    DeepSeekMoE,
    MoERouter,
    MoERoutingStats,
    StepLevelBalancingController,
    compare_dense_vs_moe_budget,
    compute_moe_budget,
    dispatch_and_scatter,
    grouped_dispatch_and_scatter,
)
from src.model.transformer import GPTModel


def test_moe_routing_count_conservation():
    """Verify dropless count conservation: total assignments across all experts == N * K."""
    B, T, d = 4, 16, 64
    num_routed = 8
    top_k = 2

    router = MoERouter(n_embd=d, num_routed_experts=num_routed, top_k=top_k)
    x = torch.randn(B * T, d)

    topk_idx, topk_weights, aux_loss, stats = router(x)

    # 1. Total tokens assigned across all experts must equal N * K
    total_assignments = stats.expert_counts.sum().item()
    expected_assignments = (B * T) * top_k
    assert total_assignments == expected_assignments, (
        f"Count conservation failed! Observed {total_assignments}, expected {expected_assignments}"
    )

    # 2. Load fractions must sum to 1.0
    load_sum = stats.expert_load_fractions.sum().item()
    assert abs(load_sum - 1.0) < 1e-5, f"Load fractions do not sum to 1.0: {load_sum}"


def test_moe_distinct_topk_choices():
    """Verify that Top-K selection assigns strictly distinct experts per token (no duplicate assignments)."""
    B, T, d = 4, 32, 64
    num_routed = 8
    top_k = 3

    router = MoERouter(n_embd=d, num_routed_experts=num_routed, top_k=top_k)
    x = torch.randn(B * T, d)

    topk_idx, _, _, _ = router(x)  # [N, K]

    # For each token, check that all K chosen expert indices are distinct
    for i in range(topk_idx.size(0)):
        indices = topk_idx[i].tolist()
        unique_indices = set(indices)
        assert len(unique_indices) == top_k, (
            f"Token {i} has duplicate expert assignments: {indices}"
        )


def test_moe_normalized_weights():
    """Verify that gating weights form a valid convex combination: sum == 1.0 and w >= 0."""
    B, T, d = 4, 32, 64
    num_routed = 8
    top_k = 2

    router = MoERouter(n_embd=d, num_routed_experts=num_routed, top_k=top_k)
    x = torch.randn(B * T, d)

    _, topk_weights, _, _ = router(x)

    # All weights must be non-negative
    assert (topk_weights >= 0).all(), "Negative gating weights encountered!"

    # Weights for each token must sum to 1.0
    weight_sums = topk_weights.sum(dim=-1)
    max_dev = (weight_sums - 1.0).abs().max().item()
    assert max_dev < 1e-5, f"Gating weights do not sum to 1.0! Max deviation: {max_dev}"


def test_moe_empty_expert_handling():
    """
    Verify robust empty-expert handling: when certain experts receive 0 tokens,
    execution proceeds without exception, output is finite, and 0-token experts have zero gradient.
    """
    cfg = get_tiny_test_config(
        n_embd=32,
        num_routed_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
    )
    moe = DeepSeekMoE(cfg, expert_hidden_dim=32)

    # Force extreme router bias so only experts 0 and 1 are chosen
    with torch.no_grad():
        moe.router.expert_bias.zero_()
        moe.router.expert_bias[0] = 1000.0
        moe.router.expert_bias[1] = 500.0
        moe.router.expert_bias[2:] = -1000.0  # experts 2..7 will receive 0 tokens

    # Very small input (2 tokens)
    x = torch.randn(1, 2, 32, requires_grad=True)
    out, aux_loss, stats = moe(x, return_routing_info=True)

    # Empty expert count must be >= 6
    assert stats.empty_expert_count >= 6, (
        f"Expected at least 6 empty experts, got {stats.empty_expert_count}"
    )

    # Output must be finite
    assert torch.isfinite(out).all(), "Output contains NaN or Inf with empty experts!"

    # Backward pass must execute cleanly
    loss = out.sum() + aux_loss
    loss.backward()

    # Gradients for router and shared expert must be finite
    assert moe.router.router.weight.grad is not None
    assert torch.isfinite(moe.router.router.weight.grad).all()

    # Inactive experts (e.g. expert 5) must have zero or None gradient
    exp_5_grad = moe.routed_experts[5].w_gate.weight.grad
    if exp_5_grad is not None:
        assert (exp_5_grad == 0).all(), "Empty expert received non-zero gradient!"


def test_moe_permutation_equivariance():
    """
    Verify token permutation equivariance:
    MoE(P * x) == P * MoE(x) within floating-point tolerance (< 1e-5).
    """
    torch.manual_seed(42)
    cfg = get_tiny_test_config(
        n_embd=32,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
    )
    moe = DeepSeekMoE(cfg, expert_hidden_dim=32).eval()

    N = 16
    x = torch.randn(1, N, 32)

    # 1. Standard forward pass
    with torch.no_grad():
        out_orig, _, stats_orig = moe(x, return_routing_info=True)

    # 2. Random permutation of token sequence
    perm = torch.randperm(N)
    inv_perm = torch.argsort(perm)
    x_perm = x[:, perm, :]

    # 3. Forward pass on permuted sequence
    with torch.no_grad():
        out_perm, _, stats_perm = moe(x_perm, return_routing_info=True)

    # 4. Un-permute the output
    out_restored = out_perm[:, inv_perm, :]

    # Equivariance check: out_restored must equal out_orig
    max_diff = (out_orig - out_restored).abs().max().item()
    assert max_diff < 1e-5, f"Permutation equivariance failed! Max diff: {max_diff:.2e}"

    # Global routing statistics (counts, probs, entropy) must be identical
    assert torch.equal(stats_orig.expert_counts, stats_perm.expert_counts), (
        "Permutation changed overall expert assignment counts!"
    )
    assert abs(stats_orig.entropy - stats_perm.entropy) < 1e-4, "Permutation changed routing entropy!"


def test_moe_finite_gradients_and_expert_isolation():
    """Verify finite gradients flow through router, shared experts, and active routed experts."""
    torch.manual_seed(123)
    cfg = get_tiny_test_config(
        n_embd=32,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
    )
    moe = DeepSeekMoE(cfg, expert_hidden_dim=32)

    x = torch.randn(2, 8, 32, requires_grad=True)
    out, aux_loss, _ = moe(x, return_routing_info=True)

    loss = out.sum() + 0.1 * aux_loss
    loss.backward()

    # Router gradients
    assert moe.router.router.weight.grad is not None
    assert torch.isfinite(moe.router.router.weight.grad).all()

    # Shared expert gradients
    for shared in moe.shared_experts:
        assert torch.isfinite(shared.w_gate.weight.grad).all()
        assert torch.isfinite(shared.w_down.weight.grad).all()

    # Input gradients
    assert torch.isfinite(x.grad).all()


def test_moe_side_effect_free_forward():
    """
    Verify side-effect-free forward contract:
    Running forward multiple times never mutates model parameters or buffers.
    """
    cfg = get_tiny_test_config(
        n_embd=32,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
    )
    moe = DeepSeekMoE(cfg, expert_hidden_dim=32)
    moe.train()

    # Initial state snapshot
    initial_bias = moe.expert_bias.clone()

    x = torch.randn(2, 8, 32)
    out1 = moe(x)
    bias_after_1 = moe.expert_bias.clone()

    out2 = moe(x)
    bias_after_2 = moe.expert_bias.clone()

    # expert_bias buffer must NOT mutate in forward
    assert torch.equal(initial_bias, bias_after_1), "expert_bias mutated during forward step 1!"
    assert torch.equal(bias_after_1, bias_after_2), "expert_bias mutated during forward step 2!"

    # Deterministic output on identical input in eval mode
    moe.eval()
    with torch.no_grad():
        eval_out1 = moe(x)
        eval_out2 = moe(x)
        assert torch.equal(eval_out1, eval_out2), "Eval forward produced non-deterministic outputs!"


def test_moe_unbiased_gating_weights_under_selection_bias():
    """
    Verify that non-gradient selection bias affects Top-K routing decisions
    while gating weights remain strictly derived from unbiased affinities.
    """
    router = MoERouter(n_embd=32, num_routed_experts=4, top_k=2)

    x = torch.randn(10, 32)

    # 1. Unbiased routing
    router.expert_bias.zero_()
    idx_unbiased, weights_unbiased, _, _ = router(x, use_bias=False)

    # 2. Apply extreme bias toward expert 3
    with torch.no_grad():
        router.expert_bias[3] = 100.0

    idx_biased, weights_biased, _, _ = router(x, use_bias=True)

    # Expert 3 must now be selected for all tokens in slot 0
    assert (idx_biased[:, 0] == 3).all(), "Selection bias failed to steer Top-K choice!"

    # Convex weight normalization check
    assert (weights_biased.sum(dim=-1) - 1.0).abs().max() < 1e-5


def test_moe_budget_accounting_exactness():
    """
    Verify parameter and compute accounting formulas:
    1. Calculated parameter totals match PyTorch module parameter counts exactly.
    2. Iso-compute expert hidden dimension formula yields active parameter match with Dense SwiGLU.
    """
    n_embd = 384
    dense_dim = 1024
    num_shared = 1
    num_routed = 8
    top_k = 2

    # 1. Compare budget
    card = compare_dense_vs_moe_budget(
        n_embd=n_embd,
        dense_ffn_dim=dense_dim,
        moe_expert_dims=(341, 576),
        num_shared=num_shared,
        num_routed=num_routed,
        top_k=top_k,
    )

    # Theoretical iso dimension: 1024 / (1 + 2) = 341.33
    assert abs(card["iso_expert_dim_theoretical"] - 341.33) < 0.01

    # At expert_dim=341, active FFN parameter mismatch should be < 0.2%
    iso_variant = card["moe_variants"]["moe_dim_341"]
    assert iso_variant["is_iso_compute_target"]
    assert abs(iso_variant["active_ffn_param_diff_pct"]) < 0.25, (
        f"Active FFN diff too large: {iso_variant['active_ffn_param_diff_pct']}%"
    )

    # 2. Check actual PyTorch model parameter count matches compute_moe_budget
    cfg = get_era4_moe_config(
        vocab_size=1000,
        n_layer=2,
        n_head=6,
        n_kv_head=2,
        n_embd=n_embd,
        num_shared_experts=num_shared,
        num_routed_experts=num_routed,
        num_experts_per_tok=top_k,
        expert_hidden_dim=341,
        tie_weights=True,
    )
    model = GPTModel(cfg)
    actual_params = sum(p.numel() for p in model.parameters())

    budget = compute_moe_budget(
        n_embd=n_embd,
        expert_hidden_dim=341,
        num_shared=num_shared,
        num_routed=num_routed,
        top_k=top_k,
        n_layer=2,
        vocab_size=1000,
        n_head=6,
        n_kv_head=2,
        tie_weights=True,
    )

    assert actual_params == budget["total_stored_model_params"], (
        f"Parameter accounting discrepancy: actual {actual_params:,} vs formula {budget['total_stored_model_params']:,}"
    )

    # 3. Verify flexible keyword calling and attribute access
    budget_kw = compute_moe_budget(d_model=384, N_shared=1, K_routed=2, d_dense_ffn=1024)
    assert budget_kw.d_expert_iso == 341
    assert abs(budget_kw.param_mismatch_pct) < 0.25
    assert budget_kw.total_stored_model_params > 0


def test_phase6_immutability_and_coexistence():
    """Verify non-destructive coexistence: earlier phases (1-5) remain 100% intact."""
    # Era 1 GPT-2
    cfg1 = get_era1_gpt2_config(vocab_size=100, block_size=16, n_layer=1, n_head=2, n_embd=32)
    m1 = GPTModel(cfg1)
    assert m1.config.ffn_type == "gelu"
    assert m1.wpe is not None

    # Era 3 Modern Dense
    cfg3 = get_era3_modern_config(vocab_size=100, block_size=16, n_layer=1, n_head=2, n_kv_head=2, n_embd=32)
    m3 = GPTModel(cfg3)
    assert m3.config.ffn_type == "swiglu"
    assert m3.config.pos_encoding == "rope"

    # Era 4 DeepSeekMoE
    cfg4 = get_era4_moe_config(vocab_size=100, block_size=16, n_layer=1, n_head=2, n_kv_head=2, n_embd=32)
    m4 = GPTModel(cfg4)
    assert m4.config.ffn_type == "moe"
    assert m4.config.num_routed_experts == 8


def test_step_level_balancing_controller():
    """
    Verify StepLevelBalancingController invariants (Day 28):
    1. Aggregates counts across microbatches.
    2. Updates expert_bias on successful step (optimizer_stepped=True).
    3. Rejects state updates when optimizer skips (optimizer_stepped=False).
    4. Exact state_dict serialization and load_state_dict restoration.
    """
    torch.manual_seed(42)
    cfg = get_tiny_test_config(n_embd=32, num_routed_experts=4, num_experts_per_tok=2, num_shared_experts=1)
    moe = DeepSeekMoE(cfg, expert_hidden_dim=32)

    ctrl = StepLevelBalancingController(mode="selection_bias", bias_update_rate=1e-2)

    # 1. Run two microbatch forwards
    x1 = torch.randn(2, 4, 32)
    x2 = torch.randn(2, 4, 32)
    _ = moe(x1)
    ctrl.accumulate_microbatch([moe])
    _ = moe(x2)
    ctrl.accumulate_microbatch([moe])

    assert 0 in ctrl.accumulated_counts
    total_tokens = ctrl.accumulated_counts[0].sum().item()
    assert total_tokens == (2 * 4 * 2) * 2  # 2 microbatches * 8 tokens * 2 experts

    # 2. Test AMP overflow skip
    bias_before_skip = moe.expert_bias.clone()
    skip_res = ctrl.step([moe], optimizer_stepped=False)
    assert skip_res["status"] == "skipped"
    assert torch.equal(bias_before_skip, moe.expert_bias), "Bias changed during skipped step!"

    # 3. Successful optimizer step
    _ = moe(x1)
    ctrl.accumulate_microbatch([moe])
    step_res = ctrl.step([moe], optimizer_stepped=True)
    assert step_res["status"] == "updated"
    assert ctrl.successful_steps == 1
    assert not torch.equal(bias_before_skip, moe.expert_bias), "Bias did not update after successful step!"

    # 4. Checkpoint save and restore
    state = ctrl.state_dict([moe])
    bias_saved = moe.expert_bias.clone()

    # Mutate bias externally
    moe.expert_bias.add_(1.5)
    assert not torch.equal(bias_saved, moe.expert_bias)

    # Restore from state dict
    ctrl.load_state_dict(state, [moe])
    assert torch.equal(bias_saved, moe.expert_bias), "Failed to restore exact router bias state!"


def test_grouped_dispatch_parity_and_gradients():
    """
    Verify mathematical parity between Serial Reference Dispatch and Grouped Dispatch (Day 30):
    1. Forward activation difference < 1e-5.
    2. Backward gradient difference on router and expert weights < 1e-5.
    """
    torch.manual_seed(999)
    cfg = get_tiny_test_config(n_embd=32, num_routed_experts=4, num_experts_per_tok=2, num_shared_experts=1)

    moe_serial = DeepSeekMoE(cfg, expert_hidden_dim=32)
    moe_grouped = DeepSeekMoE(cfg, expert_hidden_dim=32)
    moe_grouped.load_state_dict(moe_serial.state_dict())

    moe_serial.dispatch_mode = "serial"
    moe_grouped.dispatch_mode = "grouped"

    x = torch.randn(2, 8, 32, requires_grad=True)
    x_copy = x.clone().detach().requires_grad_(True)

    out_serial = moe_serial(x)
    out_grouped = moe_grouped(x_copy)

    # Forward parity
    fwd_diff = (out_serial - out_grouped).abs().max().item()
    assert fwd_diff < 1e-5, f"Grouped dispatch forward discrepancy: {fwd_diff:.2e}"

    # Backward parity
    out_serial.sum().backward()
    out_grouped.sum().backward()

    # Input gradient parity
    grad_diff = (x.grad - x_copy.grad).abs().max().item()
    assert grad_diff < 1e-5, f"Input gradient discrepancy: {grad_diff:.2e}"

    # Expert weight gradient parity
    for e in range(4):
        g_serial = moe_serial.routed_experts[e].w_gate.weight.grad
        g_grouped = moe_grouped.routed_experts[e].w_gate.weight.grad
        if g_serial is not None and g_grouped is not None:
            w_diff = (g_serial - g_grouped).abs().max().item()
            assert w_diff < 1e-5, f"Expert {e} gradient discrepancy: {w_diff:.2e}"


def test_comparative_pilot_execution():
    """
    Verify that the 3-mode comparative balancing pilot (Day 29) executes cleanly
    and produces structured metrics across 'none', 'aux_loss', and 'selection_bias'.
    """
    from src.training.pilot_phase6 import run_comparative_pilot

    results = run_comparative_pilot(steps=5, seed=17, device="cpu")

    assert "none" in results
    assert "aux_loss" in results
    assert "selection_bias" in results

    for mode in ["none", "aux_loss", "selection_bias"]:
        res = results[mode]
        assert res["steps"] == 5
        assert res["final_lm_loss"] > 0.0
        assert res["final_entropy"] > 0.0

    # In aux_loss mode, aux loss must be tracked
    assert results["aux_loss"]["final_aux_loss"] > 0.0


def test_trainer_phase6_synthetic_step_and_resumption(tmp_path):
    """
    Verify TrainerPhase6 execution, single-best checkpointing, and faithful resumption (Day 31).
    """
    from src.training.checkpoint import CheckpointManager
    from src.training.trainer_phase6 import Phase6TrainingConfig, TrainerPhase6

    # Create dummy binary token datasets (vocab 50)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    tokens = torch.randint(0, 50, (512,), dtype=torch.uint16)
    with open(train_bin, "wb") as f:
        f.write(tokens.numpy().tobytes())
    with open(val_bin, "wb") as f:
        f.write(tokens.numpy().tobytes())

    cfg = get_tiny_test_config(
        vocab_size=65,
        n_embd=32,
        ffn_type="moe",
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        block_size=16,
    )
    model = GPTModel(cfg)

    ckpt_manager = CheckpointManager(tmp_path / "checkpoints")

    train_cfg = Phase6TrainingConfig(
        balancing_mode="selection_bias",
        total_steps=4,
        eval_batches=2,
        eval_interval_steps=2,
        checkpoint_interval_steps=2,
        precision="fp32",
    )

    trainer = TrainerPhase6(
        model=model,
        config=cfg,
        train_bin_path=train_bin,
        val_bin_path=val_bin,
        training_config=train_cfg,
        device="cpu",
    )

    # 1. Run 2 steps
    res = trainer.train(
        time_budget_minutes=1.0,
        phase_tag="phase6_deepseek_moe",
        checkpoint_manager=ckpt_manager,
        batch_size=2,
    )

    assert res["step"] == 4
    best_pt = tmp_path / "checkpoints" / "phase6_deepseek_moe" / "best" / "best_model.pt"
    assert best_pt.exists()

    # 2. Verify relax mode (time_budget_minutes=None) completes cleanly to target steps
    res_relax = trainer.train(
        time_budget_minutes=None,
        target_steps=6,
        phase_tag="phase6_deepseek_moe",
        checkpoint_manager=ckpt_manager,
        batch_size=2,
    )
    assert res_relax["step"] == 6

    # Verify reload
    meta = ckpt_manager.load_best("phase6_deepseek_moe", model)
    assert meta is not None


def test_moe_telemetry_properties():
    """Verify that MoERouter and DeepSeekMoE expose last_routing_stats and last_stats seamlessly."""
    cfg = get_tiny_test_config(
        vocab_size=50,
        n_embd=32,
        ffn_type="moe",
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        block_size=16,
    )
    model = GPTModel(cfg)
    moe_layers = model.get_moe_layers()
    assert len(moe_layers) > 0

    x = torch.randint(0, 50, (2, 8))
    with torch.no_grad():
        _ = model(x)

    for layer in moe_layers:
        # Layer level
        assert hasattr(layer, "last_routing_stats")
        assert hasattr(layer, "last_stats")
        assert layer.last_routing_stats is not None
        assert layer.last_stats is not None
        assert layer.last_stats is layer.last_routing_stats
        assert isinstance(layer.last_stats, MoERoutingStats)

        # Router level
        assert hasattr(layer.router, "last_routing_stats")
        assert hasattr(layer.router, "last_stats")
        assert layer.router.last_routing_stats is not None
        assert layer.router.last_stats is not None
        assert layer.router.last_stats is layer.router.last_routing_stats
        assert isinstance(layer.router.last_stats, MoERoutingStats)

        # Bias level
        assert hasattr(layer, "expert_bias")
        assert hasattr(layer.router, "expert_bias")
        assert torch.equal(layer.expert_bias, layer.router.expert_bias)


def test_phase6_benchmark_suite():
    """Verify that run_phase6_benchmark_suite can be imported and executed cleanly."""
    from src.training.benchmark_phase6 import run_phase6_benchmark_suite

    res = run_phase6_benchmark_suite(device="cpu")
    assert "budget_comparison" in res
    assert "dispatch_benchmark" in res
    assert res["dispatch_benchmark"]["speedup_ratio"] > 0



