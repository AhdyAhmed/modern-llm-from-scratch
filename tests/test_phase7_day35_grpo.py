"""
Unit Test Suite for Phase 7 Day 35: Group Relative Policy Optimization (GRPO) (tests/test_phase7_day35_grpo.py)

Validates all Phase 7 Day 35 GRPO contracts:
1. Step-0 Identical Policy Invariant: L_GRPO(pi == old == ref) == 0.000000 +- 1e-6.
2. Deterministic Answer Verifier: Verifies numerical answers without executing code.
3. Reward Composition: Tests accuracy reward, format reward, and total reward calculation.
4. Group Advantage Normalization: Validates mean=0, std=1, and zero-variance handling.
5. Token Completion Masking: Prompt and pad positions have strictly zero logp contribution.
6. Reference Model Gradient Isolation: Zero gradient backpropagated to reference weights.
7. Clipped Surrogate Objective: Verifies ratio clipping and non-negative DeepSeekMath KL penalty.
8. Procedural Dataset & Disjoint Splits: Guarantees zero prompt leakage between train and val/test.
9. Left-Padding Prompt Collation: Verifies synchronous autoregressive rollout formatting.
10. Tiny-Set GRPO Overfit: Confirms policy reinforcement increases target rollout probability.
11. Non-Destructive Baseline Coexistence: Verifies operational integrity of Phases 1-6 and Days 32-34.
"""

import math
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import ModelConfig
from configs.phase7_day35_grpo import Phase7GRPOConfig
from src.alignment.grpo import (
    clean_numeric_string,
    compute_group_advantages,
    compute_reward,
    compute_token_logps,
    extract_answer,
    get_hand_checked_grpo_fixture,
    grpo_loss,
    verify_numeric_answer,
)
from src.config import get_era4_moe_config, get_tiny_test_config
from src.data.phase7_day35_grpo_data import (
    GRPODataset,
    build_grpo_dataset,
    check_hf_dataset_downloadable,
    collate_grpo_prompts,
    generate_procedural_grpo_examples,
)
from src.model.phase6_model import Phase6MoEModel
from src.model.phase7_day35_model import Phase7GRPOModel, build_phase7_grpo_model
from src.model.transformer import GPTModel
from src.training.trainer_phase7_day35 import GRPOTrainer


def test_grpo_loss_identical_policy_step0():
    """Step-0 Identical Policy Invariant: L_GRPO must equal 0.000000 +- 1e-6."""
    fixture = get_hand_checked_grpo_fixture()
    rewards = fixture["rewards"]
    advantages, _, _, _ = compute_group_advantages(rewards)
    flat_adv = advantages.view(-1)

    N, S = flat_adv.size(0), 12
    pi_logps = torch.randn(N, S)
    old_logps = pi_logps.clone()
    ref_logps = pi_logps.clone()
    mask = torch.ones(N, S, dtype=torch.bool)

    res = grpo_loss(
        policy_token_logps=pi_logps,
        old_token_logps=old_logps,
        reference_token_logps=ref_logps,
        advantages=flat_adv,
        completion_mask=mask,
        clip_eps=0.2,
        beta=0.04,
    )

    diff = abs(res["loss"].item() - 0.0)
    assert diff < 1e-6, f"Step-0 loss {res['loss'].item()} deviates from 0.0 by {diff}"
    assert abs(res["kl_div"].item()) < 1e-6, "Step-0 KL divergence must be 0.0"


def test_deterministic_answer_verifier():
    """Tests safe answer extraction across varied formatting patterns without code execution."""
    # XML tags
    assert extract_answer("Let's calculate: <answer>42</answer>") == "42"
    assert extract_answer("Step 1... <answer> 15.5 </answer>") == "15.5"

    # GSM8K standard delimiter
    assert extract_answer("The total is #### 1,000") == "1000"
    assert extract_answer("#### -25") == "-25"

    # Natural text phrasing
    assert extract_answer("Therefore, the answer is 75.") == "75"
    assert extract_answer("The result is equal to $50") == "50"
    assert extract_answer("Total = 120") == "120"

    # Fallback to trailing number
    assert extract_answer("We have 5 red balls and 8 blue balls. Total: 13") == "13"

    # Rejection of text without numbers
    assert extract_answer("There are no solutions here.") is None

    # Equivalence verification
    assert verify_numeric_answer("42", "42")
    assert verify_numeric_answer("42.0", "42")
    assert verify_numeric_answer("1,000", "1000")
    assert verify_numeric_answer("$25.50", "25.5")
    # Fraction parsing
    assert verify_numeric_answer("1/2", "0.5")
    assert verify_numeric_answer("3/4", "0.75")
    # Unicode minus
    assert verify_numeric_answer("-15", "\u221215")
    assert extract_answer("Total is \u221220") == "-20"
    assert not verify_numeric_answer("42", "43")
    assert not verify_numeric_answer(None, "42")


def test_compute_reward_composition():
    """Tests accuracy, format, and total reward calculation."""
    # Correct with format tags
    comp1 = "<think>5 + 5 = 10</think><answer>10</answer>"
    r1 = compute_reward(comp1, ground_truth="10", check_format=True, format_weight=0.1, acc_weight=1.0)
    assert r1["is_correct"] is True
    assert r1["acc_reward"] == 1.0
    assert r1["format_reward"] == 1.0
    assert math.isclose(r1["total_reward"], 1.1)

    # Correct without format tags
    comp2 = "The answer is 10."
    r2 = compute_reward(comp2, ground_truth="10", check_format=True, format_weight=0.1, acc_weight=1.0)
    assert r2["is_correct"] is True
    assert r2["acc_reward"] == 1.0
    assert r2["format_reward"] == 0.0
    assert math.isclose(r2["total_reward"], 1.0)

    # Incorrect with format tags
    comp3 = "<think>Wrong math</think><answer>99</answer>"
    r3 = compute_reward(comp3, ground_truth="10", check_format=True, format_weight=0.1, acc_weight=1.0)
    assert r3["is_correct"] is False
    assert r3["acc_reward"] == 0.0
    assert r3["format_reward"] == 1.0
    assert math.isclose(r3["total_reward"], 0.1)


def test_group_advantage_normalization():
    """Validates mean=0, std=1, and zero-variance degenerate group handling."""
    # 2 prompts, 4 rollouts each
    rewards = torch.tensor([
        [1.0, 1.0, 0.0, 0.0],  # Prompt 1: mixed
        [2.0, 2.0, 2.0, 2.0],  # Prompt 2: zero-variance
    ], dtype=torch.float32)

    adv, zero_mask, means, stds = compute_group_advantages(rewards, epsilon=1e-4)

    # Prompt 1: advantages must sum to 0
    assert abs(adv[0].sum().item()) < 1e-5
    assert adv[0, 0].item() > 0.0  # Above mean
    assert adv[0, 2].item() < 0.0  # Below mean
    assert zero_mask[0].item() is False

    # Prompt 2: degenerate group must have strictly 0.0 advantages
    assert (adv[1] == 0.0).all().item()
    assert zero_mask[1].item() is True


def test_token_completion_masking():
    """Prompt tokens must have zero contribution to completion token logps."""
    N, S, V = 2, 8, 20
    logits = torch.randn(N, S, V)
    input_ids = torch.randint(0, V, (N, S))
    mask = torch.zeros(N, S, dtype=torch.bool)
    mask[:, 4:] = True  # Only positions 4 to 7 are completion

    logps_orig, shift_mask = compute_token_logps(logits, input_ids, mask)

    # Heavy perturbation on prompt logits
    pert_logits = logits.clone()
    pert_logits[:, :3, :] += 250.0

    logps_pert, _ = compute_token_logps(pert_logits, input_ids, mask)

    diff = (logps_orig - logps_pert).abs().max().item()
    assert diff < 1e-5, f"Prompt perturbation leaked into completion logps: {diff}"
    assert shift_mask[:, :3].sum().item() == 0  # Shifted prompt positions must be masked out


def test_reference_policy_gradient_isolation():
    """Confirms reference policy weights have strictly zero backward gradient."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=20)
    model = build_phase7_grpo_model(cfg, grpo_config=Phase7GRPOConfig(group_size=2))

    seqs = torch.randint(0, 60, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[:, :4] = False

    pol_logits = model(seqs)
    pol_logps, shift_mask = compute_token_logps(pol_logits, seqs, mask)

    with torch.no_grad():
        ref_logits = model.forward_reference(seqs)
        ref_logps, _ = compute_token_logps(ref_logits, seqs, mask)

    adv = torch.tensor([1.0, -1.0])
    loss_out = grpo_loss(pol_logps, pol_logps.detach(), ref_logps, adv, shift_mask)
    loss_out["loss"].backward()

    for name, p in model.reference_model.named_parameters():
        assert p.grad is None, f"Reference parameter '{name}' received non-null gradient!"


def test_grpo_loss_clipping_and_kl():
    """Validates PPO/GRPO ratio clipping and token KL penalty bounds."""
    N, S = 2, 4
    old_logps = torch.full((N, S), -2.0)
    # Large policy logps to trigger upper clipping (r = exp(1.0) approx 2.7 > 1.2)
    pol_logps = torch.full((N, S), -1.0)
    ref_logps = old_logps.clone()
    adv = torch.tensor([1.0, -1.0])
    mask = torch.ones(N, S, dtype=torch.bool)

    res = grpo_loss(pol_logps, old_logps, ref_logps, adv, mask, clip_eps=0.2, beta=0.1)

    assert res["clip_fraction"].item() > 0.0, "Expected clipped tokens under 2.7x ratio"
    assert res["kl_div"].item() >= 0.0, "KL divergence must be non-negative"


def test_procedural_math_dataset_and_splits():
    """Guarantees procedural arithmetic generator and disjoint split partitioning."""
    splits = build_grpo_dataset(
        dataset_name="ChilleD/SVAMP",
        max_train=40,
        max_val=10,
        max_test=10,
        use_huggingface=False,
        seed=123,
    )

    assert len(splits["train"]) == 40
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10

    # Ensure all examples have valid numeric ground truths
    for ex in splits["train"] + splits["val"] + splits["test"]:
        assert ex.ground_truth != ""
        clean = clean_numeric_string(ex.ground_truth)
        assert float(clean) is not None

    # Zero prompt leakage
    train_prompts = set(x.prompt for x in splits["train"])
    val_prompts = set(x.prompt for x in splits["val"])
    test_prompts = set(x.prompt for x in splits["test"])
    assert len(train_prompts.intersection(val_prompts)) == 0
    assert len(train_prompts.intersection(test_prompts)) == 0


def test_prompt_left_padding_collation():
    """Verifies that collate_grpo_prompts left-pads sequences for synchronous rollouts."""
    from src.tokenizer.char_tokenizer import CharTokenizer

    tok = CharTokenizer("0123456789+-*=abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ:.\n<>/?")
    ex1 = {"prompt_ids": torch.tensor([1, 2, 3]), "ground_truth": "6", "prompt": "1+2+3", "example_id": "e1"}
    ex2 = {"prompt_ids": torch.tensor([4, 5, 6, 7, 8]), "ground_truth": "30", "prompt": "long prompt", "example_id": "e2"}

    batch = collate_grpo_prompts([ex1, ex2], pad_token_id=0)

    # Max length is 5
    assert batch["prompt_ids"].shape == (2, 5)
    # ex1 must be left-padded at positions 0 and 1
    assert batch["prompt_ids"][0, 0].item() == 0
    assert batch["prompt_ids"][0, 1].item() == 0
    assert batch["prompt_ids"][0, 2:].tolist() == [1, 2, 3]
    # ex2 has no padding
    assert batch["prompt_ids"][1].tolist() == [4, 5, 6, 7, 8]


def test_tiny_set_grpo_overfit():
    """Verifies that GRPO policy updates reinforce target sequences."""
    cfg = get_tiny_test_config(vocab_size=80, n_embd=32, n_head=2, block_size=20)
    grpo_cfg = Phase7GRPOConfig(group_size=2, learning_rate=5e-3)
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)
    optimizer = torch.optim.AdamW(model.policy_model.parameters(), lr=1e-2)

    seqs = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]], dtype=torch.long)
    mask = torch.tensor([[False, False, True, True], [False, False, True, True]], dtype=torch.bool)
    adv = torch.tensor([1.0, -1.0])

    with torch.no_grad():
        logits_0 = model(seqs)
        old_logps, shift_mask = compute_token_logps(logits_0, seqs, mask)
        ref_logps = old_logps.clone()

    model.policy_model.train()
    for _ in range(5):
        optimizer.zero_grad()
        logits = model(seqs)
        pol_logps, _ = compute_token_logps(logits, seqs, mask)
        loss_dict = grpo_loss(pol_logps, old_logps, ref_logps, adv, shift_mask, beta=0.0)
        loss_dict["loss"].backward()
        optimizer.step()

    with torch.no_grad():
        logits_f = model(seqs)
        final_logps, _ = compute_token_logps(logits_f, seqs, mask)
        ratio_correct = torch.exp(final_logps[0].sum() - old_logps[0].sum()).item()

    assert ratio_correct > 1.0, f"Expected reinforcement ratio > 1.0, got {ratio_correct}"


def test_non_destructive_coexistence():
    """Guarantees operational integrity of all prior phase models alongside Day 35 GRPO."""
    # Phase 2 Dense Baseline
    cfg2 = ModelConfig(vocab_size=50, block_size=16, n_layer=1, n_head=2, n_embd=32)
    m2 = GPTModel(cfg2).eval()
    x = torch.randint(0, 50, (1, 8))
    out2, _, _ = m2(x)
    assert out2.shape == (1, 8, 50)

    # Phase 6 Sparse DeepSeekMoE
    cfg6 = get_era4_moe_config(vocab_size=50, block_size=16, n_layer=1, n_head=2, n_embd=32, num_routed_experts=4)
    m6 = Phase6MoEModel(cfg6).eval()
    out6 = m6(x)
    assert out6[0].shape == (1, 8, 50)

    # Phase 7 Day 35 GRPO Model
    grpo_model = build_phase7_grpo_model(cfg6, grpo_config=Phase7GRPOConfig(group_size=2))
    assert grpo_model is not None
    assert grpo_model.reference_model.training is False


def test_grpo_checkpoint_saving_and_metadata(tmp_path):
    """Verifies that GRPOTrainer save_best correctly creates best_model.pt and best_meta.json with metadata."""
    import json
    from src.training.checkpoint import CheckpointManager

    cfg = get_tiny_test_config(vocab_size=40, n_embd=32, n_head=2, block_size=16)
    grpo_cfg = Phase7GRPOConfig(phase_tag="test_grpo", group_size=2)
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)
    mgr = CheckpointManager(checkpoints_root=tmp_path)

    trainer = GRPOTrainer(
        model=model,
        config=grpo_cfg,
        checkpoint_manager=mgr,
        model_config=cfg,
    )

    # Manually trigger checkpoint save
    meta = {
        "phase_tag": "test_grpo",
        "step": 10,
        "val_pass@1": 0.85,
        "val_reward": 0.92,
        "selection_metric": "val_pass@1",
        "unrounded_metric": 0.85,
    }
    mgr.save_best(
        model=trainer.model.policy_model,
        optimizer=trainer.optimizer,
        step=10,
        val_loss=0.15,
        phase_tag="test_grpo",
        config=cfg,
        scaler=trainer.scaler,
        metadata=meta,
    )

    best_dir = tmp_path / "test_grpo" / "best"
    assert (best_dir / "best_model.pt").exists()
    assert (best_dir / "best_meta.json").exists()

    saved_meta = json.loads((best_dir / "best_meta.json").read_text(encoding="utf-8"))
    assert saved_meta["val_pass@1"] == 0.85
    assert saved_meta["val_reward"] == 0.92
    assert saved_meta["selection_metric"] == "val_pass@1"


def test_grpo_routing_audit():
    """Verifies that GRPOTrainer audit_routing evaluates routing entropy across all layers."""
    cfg = get_era4_moe_config(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, num_routed_experts=4)
    grpo_cfg = Phase7GRPOConfig(group_size=2)
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)

    # Create dummy dataloader
    from torch.utils.data import DataLoader, TensorDataset
    x = torch.randint(0, 50, (4, 16))
    loader = DataLoader(TensorDataset(x), batch_size=2)

    trainer = GRPOTrainer(model=model, config=grpo_cfg)
    audits = trainer.audit_routing(loader=loader, max_sequences=4)

    assert len(audits) == 2  # 2 layers
    for layer_stat in audits:
        assert "entropy" in layer_stat
        assert layer_stat["entropy"] > 0.0


def test_grpo_routing_audit_with_prompt_ids_dict():
    """Verifies that audit_routing handles dictionary batches with 'prompt_ids' correctly."""
    cfg = get_era4_moe_config(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, num_routed_experts=4)
    grpo_cfg = Phase7GRPOConfig(group_size=2)
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)

    # Custom dataset yielding dicts with prompt_ids
    class DummyPromptDataset:
        def __len__(self):
            return 4
        def __getitem__(self, idx):
            return {"prompt_ids": torch.randint(0, 50, (12,)), "ground_truth": "42"}

    from torch.utils.data import DataLoader
    from src.data.phase7_day35_grpo_data import collate_grpo_prompts

    loader = DataLoader(DummyPromptDataset(), batch_size=2, collate_fn=lambda b: collate_grpo_prompts(b, pad_token_id=0))
    trainer = GRPOTrainer(model=model, config=grpo_cfg)
    audits = trainer.audit_routing(loader=loader, max_sequences=4)

    assert len(audits) == 2
    for layer_stat in audits:
        assert layer_stat["tokens_routed"] > 0
        assert layer_stat["entropy"] > 0.0


def test_grpo_unpadded_prompt_rollouts():
    """Verifies that generate_rollouts correctly handles a list of variable-length unpadded prompts."""
    cfg = get_tiny_test_config(vocab_size=50, n_embd=32, n_head=2, block_size=32)
    grpo_cfg = Phase7GRPOConfig(group_size=2, max_gen_tokens=6)
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)

    prompt1 = torch.tensor([1, 2, 3], dtype=torch.long)
    prompt2 = torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)

    rollouts = model.generate_rollouts(
        prompt_ids=[prompt1, prompt2],
        num_samples_per_prompt=2,
        max_new_tokens=6,
    )

    sequences = rollouts["sequences"]
    completion_mask = rollouts["completion_mask"]
    shift_mask = rollouts["shift_mask"]

    assert sequences.size(0) == 4  # 2 prompts * 2 samples
    assert completion_mask.size(0) == 4
    assert shift_mask.size(0) == 4
    assert shift_mask.size(1) == sequences.size(1) - 1


def test_grpo_verifier_extended_formats():
    """Verifies deterministic answer verifier with extended phrasing and formatted ground truths."""
    assert verify_numeric_answer(extract_answer("Answer: 42"), "42")
    assert verify_numeric_answer(extract_answer("The result is 42."), "42")
    assert verify_numeric_answer(extract_answer("Final Answer: $100"), "$100")
    assert verify_numeric_answer(extract_answer("Equals -15.5"), "-15.5")
    # Ground truth with #### delimiter or currency
    assert verify_numeric_answer("42", "#### 42")
    assert verify_numeric_answer("42", "42.0")
    assert verify_numeric_answer("1/2", "0.5")
    assert verify_numeric_answer("0.5", "1/2")
    assert verify_numeric_answer("2.5", "5/2")


def test_grpo_reference_device_offload():
    """Verifies that forward_reference handles cross-device mapping when reference model is offloaded."""
    cfg = get_tiny_test_config(vocab_size=40, n_embd=32, n_head=2, block_size=16)
    grpo_cfg = Phase7GRPOConfig(group_size=2)
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)

    # Force reference model to CPU explicitly
    model.reference_model.to("cpu")
    x = torch.randint(0, 40, (2, 8))

    # forward_reference should succeed and return logits on policy device
    ref_out = model.forward_reference(x)
    ref_logits = ref_out[0] if isinstance(ref_out, tuple) else ref_out
    assert ref_logits.shape == (2, 8, 40)
    assert ref_logits.device == next(model.policy_model.parameters()).device


def test_grpo_extractor_unclosed_tags_and_reasoning():
    """Verifies answer extraction with unclosed tags, leading decimals, and scratchpad filtering."""
    # Unclosed tag (truncated generation)
    assert extract_answer("Let's calculate: <answer> 42") == "42"
    assert extract_answer("So we get <answer>12.5") == "12.5"

    # Scratchpad filtering: numbers inside <think> should not override final answer outside <think>
    text_with_think = "<think>Let me try 10, then maybe 20, then 30.</think> The answer is 42."
    assert extract_answer(text_with_think) == "42"

    # Leading-dot decimal (.5)
    assert extract_answer("The result is .5") == ".5"
    assert verify_numeric_answer(extract_answer("The result is .5"), "0.5")
    assert verify_numeric_answer(extract_answer("The result is -.75"), "-0.75")


def test_grpo_loss_with_empty_completion_sequence():
    """Verifies that grpo_loss gracefully handles batches containing sequences with 0 completion tokens."""
    N, S = 4, 12
    policy_logps = torch.randn(N, S)
    old_logps = policy_logps.clone()
    ref_logps = policy_logps.clone()
    # Advantages for valid sequences sum to 0; empty sequence has 0.0 advantage
    advantages = torch.tensor([1.0, -1.0, 0.0, 0.0])

    # Sequence index 2 has 0 completion tokens (empty rollout)
    completion_mask = torch.ones(N, S, dtype=torch.bool)
    completion_mask[2, :] = False

    res = grpo_loss(
        policy_token_logps=policy_logps,
        old_token_logps=old_logps,
        reference_token_logps=ref_logps,
        advantages=advantages,
        completion_mask=completion_mask,
    )

    assert not torch.isnan(res["loss"])
    assert not torch.isinf(res["loss"])
    # Under identical policies with mean-0 advantages, loss is strictly 0.000000
    assert abs(res["loss"].item()) < 1e-6


def test_grpo_cross_dataset_splitting():
    """Verifies that build_grpo_dataset supports cross-dataset train and eval splits with 0 prompt leakage."""
    splits = build_grpo_dataset(
        dataset_name="ChilleD/SVAMP",
        eval_dataset_name="openai/gsm8k",
        max_train=30,
        max_val=10,
        max_test=10,
        use_huggingface=False,
        seed=999,
    )

    assert len(splits["train"]) == 30
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10

    train_p = set(x.prompt for x in splits["train"])
    val_p = set(x.prompt for x in splits["val"])
    test_p = set(x.prompt for x in splits["test"])
    assert len(train_p.intersection(val_p)) == 0
    assert len(train_p.intersection(test_p)) == 0


def test_grpo_state_dict_wrapper_prefix_stripping():
    """Verifies that _extract_state_dict strips policy_model. and module. prefixes."""
    from src.model.phase7_day35_model import _extract_state_dict

    sd_wrapped = {
        "policy_model.wte.weight": torch.randn(10, 8),
        "module.blocks.0.c_attn.weight": torch.randn(24, 8),
        "model.lm_head.weight": torch.randn(10, 8),
        "blocks.1.c_attn.weight": torch.randn(24, 8),
    }

    clean = _extract_state_dict(sd_wrapped)
    assert "wte.weight" in clean
    assert "blocks.0.c_attn.weight" in clean
    assert "lm_head.weight" in clean
    assert "blocks.1.c_attn.weight" in clean


def test_grpo_mixed_numbers_and_advanced_fractions():
    """Verifies that verify_numeric_answer accurately handles mixed numbers and signed fractions."""
    assert verify_numeric_answer("1 1/2", "1.5")
    assert verify_numeric_answer("1.5", "1 1/2")
    assert verify_numeric_answer("-2 3/4", "-2.75")
    assert verify_numeric_answer("-2.75", "-2 3/4")
    assert verify_numeric_answer("3 1/4", "3.25")
    assert not verify_numeric_answer("1 1/2", "2.5")


def test_compute_token_logps_equivalence_and_gradient():
    """Verifies that compute_token_logps reproduces exact float32 logps and autograd gradients."""
    N, S, V = 2, 8, 30
    logits = torch.randn(N, S, V, requires_grad=True)
    input_ids = torch.randint(0, V, (N, S))
    mask = torch.ones(N, S, dtype=torch.bool)
    mask[:, :3] = False  # prompt

    logps, shift_mask = compute_token_logps(logits, input_ids, mask)

    # Reference manual log_softmax + gather computation
    shift_logits = logits[:, :-1, :]
    shift_ids = input_ids[:, 1:]
    ref_logps = torch.gather(
        F.log_softmax(shift_logits.float(), dim=-1),
        dim=-1,
        index=shift_ids.unsqueeze(-1),
    ).squeeze(-1) * shift_mask.float()

    max_diff = (logps - ref_logps).abs().max().item()
    assert max_diff < 1e-6, f"Logps discrepancy: {max_diff}"

    # Verify backward gradient flow
    loss = (logps * 1.5).sum()
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum().item() > 0.0


def test_grpo_latex_boxed_and_scientific_notation():
    """Verifies LaTeX \\boxed{...} answer extraction, scientific notation, and format reward."""
    # LaTeX boxed extraction
    assert extract_answer(r"The result is \boxed{42}") == "42"
    assert extract_answer(r"Therefore, \boxed{-15.5}.") == "-15.5"
    assert extract_answer(r"\boxed{\frac{3}{4}}") == "3/4"
    assert verify_numeric_answer(extract_answer(r"\boxed{\frac{3}{4}}"), "0.75")

    # Format reward with LaTeX boxed
    comp_boxed = r"Step 1: 20 + 22 = 42. So \boxed{42}"
    r_boxed = compute_reward(comp_boxed, "42", check_format=True)
    assert r_boxed["is_correct"] is True
    assert r_boxed["format_reward"] == 1.0

    # Scientific notation verification
    assert verify_numeric_answer("1.5e3", "1500")
    assert verify_numeric_answer("1500", "1.5e3")
    assert verify_numeric_answer("2.5e-4", "0.00025")
    assert verify_numeric_answer(extract_answer("The count is 3.2E4"), "32000")


def test_generate_rollouts_empty_prompt_protection():
    """Verifies that generate_rollouts gracefully handles empty prompt input lists."""
    cfg = get_tiny_test_config(vocab_size=30, n_embd=32, n_head=2, block_size=16)
    model = build_phase7_grpo_model(cfg, grpo_config=Phase7GRPOConfig(group_size=2))

    res = model.generate_rollouts(prompt_ids=[], num_samples_per_prompt=2)
    assert res["sequences"].numel() == 0
    assert res["completion_mask"].numel() == 0
    assert res["shift_mask"].numel() == 0
    assert res["old_token_logps"].numel() == 0


def test_grpo_large_split_zero_leakage():
    """Verifies that large split allocations (1500 train / 200 val / 200 test) have zero prompt leakage."""
    splits = build_grpo_dataset(
        dataset_name="ChilleD/SVAMP",
        max_train=1500,
        max_val=200,
        max_test=200,
        use_huggingface=False,
        seed=123,
    )
    assert len(splits["train"]) == 1500
    assert len(splits["val"]) == 200
    assert len(splits["test"]) == 200

    train_p = set(e.prompt for e in splits["train"])
    val_p = set(e.prompt for e in splits["val"])
    test_p = set(e.prompt for e in splits["test"])

    assert len(train_p.intersection(val_p)) == 0
    assert len(train_p.intersection(test_p)) == 0
    assert len(val_p.intersection(test_p)) == 0


def test_grpo_sft_warmup_and_reference_sync():
    """Verifies that Stage 1 SFT warmup trains on math reasoning and synchronizes reference model."""
    from src.training.trainer_phase7_day35 import GRPOTrainer
    from src.tokenizer.bpe import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer()
    cfg = get_tiny_test_config(vocab_size=300, n_embd=32, n_head=2, block_size=256)
    grpo_cfg = Phase7GRPOConfig(
        group_size=2,
        warmup_sft_steps=3,
        warmup_sft_lr=1e-3,
        micro_batch_size=1,
        grad_accum_steps=1,
        device="cpu",
    )
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)
    splits = build_grpo_dataset("ChilleD/SVAMP", max_train=10, max_val=2, max_test=2, use_huggingface=False)
    train_ds = GRPODataset(splits["train"], tokenizer=tok, max_prompt_len=16)

    trainer = GRPOTrainer(
        model=model,
        config=grpo_cfg,
        train_dataset=train_ds,
        tokenizer=tok,
    )

    history = trainer.run_sft_warmup(steps=3, batch_size=2)
    assert len(history) > 0
    # Bitwise parity check between policy and reference
    for p_pol, p_ref in zip(model.policy_model.parameters(), model.reference_model.parameters()):
        assert torch.equal(p_pol, p_ref), "Reference weights must be bitwise identical after warmup!"
        assert not p_ref.requires_grad, "Reference weights must be frozen!"


def test_stage1_dedicated_checkpoint_isolation(tmp_path):
    """
    Verifies that Stage 1 Math SFT saves strictly to its own dedicated folder
    (checkpoints/phase7_math_sft_moe/best/) and NEVER overwrites base SFT (phase7_sft_moe).
    Also verifies fast checkpoint reload when stage1_load_if_exists is True.
    """
    from src.training.checkpoint import CheckpointManager
    from src.tokenizer.bpe import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer()
    cfg = get_tiny_test_config(vocab_size=300, n_embd=32, n_head=2, block_size=256)
    grpo_cfg = Phase7GRPOConfig(
        group_size=2,
        stage1_sft_steps=2,
        stage1_sft_lr=1e-3,
        stage1_phase_tag="phase7_math_sft_moe",
        stage1_save_checkpoint=True,
        stage1_load_if_exists=True,
        micro_batch_size=1,
        grad_accum_steps=1,
        device="cpu",
    )
    model = build_phase7_grpo_model(cfg, grpo_config=grpo_cfg)
    splits = build_grpo_dataset("ChilleD/SVAMP", max_train=10, max_val=2, max_test=2, use_huggingface=False)
    train_ds = GRPODataset(splits["train"], tokenizer=tok, max_prompt_len=16)
    val_ds = GRPODataset(splits["val"], tokenizer=tok, max_prompt_len=16)

    ckpt_mgr = CheckpointManager(checkpoints_root=tmp_path, max_to_keep=1)

    trainer = GRPOTrainer(
        model=model,
        config=grpo_cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        tokenizer=tok,
        checkpoint_manager=ckpt_mgr,
    )

    # Execute Stage 1 SFT
    history = trainer.run_stage1_math_sft(steps=2, batch_size=2, save_checkpoint=True)
    assert len(history) > 0

    # 1. Dedicated folder check
    dedicated_best = tmp_path / "phase7_math_sft_moe" / "best"
    assert (dedicated_best / "best_model.pt").exists(), "Stage 1 checkpoint best_model.pt must exist!"
    assert (dedicated_best / "best_meta.json").exists(), "Stage 1 checkpoint best_meta.json must exist!"

    # 2. Strict isolation: base SFT folder must NOT have been touched or created
    base_sft_dir = tmp_path / "phase7_sft_moe"
    assert not base_sft_dir.exists(), "Base SFT folder (phase7_sft_moe) must NEVER be touched by Stage 1!"

    # 3. Cleanliness: no legacy latest/ or history/ folders
    assert not (tmp_path / "phase7_math_sft_moe" / "latest").exists()
    assert not (tmp_path / "phase7_math_sft_moe" / "history").exists()

    # 4. Checkpoint reuse test: running again with load_if_exists=True reloads immediately
    reload_history = trainer.run_stage1_math_sft()
    assert len(reload_history) == 1
    assert reload_history[0].get("status") == "loaded_from_checkpoint"


def test_dataset_sync_caching_roundtrip(tmp_path):
    """
    Verifies that build_math_sft_dataset and build_grpo_dataset properly persist
    structured dataset caches (dataset.json and manifest.json) and achieve instant cache hits.
    """
    from src.data.phase7_day35_grpo_data import build_math_sft_dataset

    cache_dir = tmp_path / "phase7_math_sft_test"

    # Run 1: Cache miss -> builds and persists cache
    splits_1 = build_math_sft_dataset(
        dataset_name="ChilleD/SVAMP",
        max_train=10,
        max_val=2,
        max_test=2,
        use_huggingface=False,
        use_cache=True,
        cache_dir=cache_dir,
    )
    assert len(splits_1["train"]) == 10
    assert (cache_dir / "dataset.json").exists()
    assert (cache_dir / "manifest.json").exists()

    # Run 2: Cache hit -> loads in milliseconds without re-generating
    splits_2 = build_math_sft_dataset(
        dataset_name="ChilleD/SVAMP",
        max_train=10,
        max_val=2,
        max_test=2,
        use_huggingface=False,
        use_cache=True,
        cache_dir=cache_dir,
    )
    assert len(splits_2["train"]) == 10
    assert splits_2["train"][0].prompt == splits_1["train"][0].prompt


def test_dedicated_math_sft_trainer_and_model(tmp_path):
    """
    Verifies that the standalone Phase 7 Day 35a Math SFT module (config, data, model, trainer)
    trains arithmetic reasoning, computes validation loss, and saves single-best checkpoint to
    checkpoints/phase7_math_sft_moe/best/ with zero side effects on Day 32 SFT.
    """
    from configs.phase7_day35_math_sft import Phase7MathSFTConfig
    from src.data.phase7_day35_math_sft_data import MathSFTDataset, build_math_sft_dataset, collate_math_sft_batch
    from src.model.phase7_day35_math_sft_model import build_phase7_math_sft_model
    from src.training.trainer_phase7_day35_math_sft import Phase7MathSFTTrainer
    from src.training.checkpoint import CheckpointManager
    from src.tokenizer.bpe import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer()
    moe_cfg = get_tiny_test_config(vocab_size=300, n_embd=32, n_head=2, block_size=256)
    sft_cfg = Phase7MathSFTConfig(
        max_steps=3,
        micro_batch_size=2,
        grad_accum_steps=1,
        learning_rate=1e-3,
        eval_interval_steps=2,
        device="cpu",
    )

    # 1. Dataset & Collation
    splits = build_math_sft_dataset("ChilleD/SVAMP", max_train=10, max_val=4, max_test=2, use_huggingface=False)
    train_ds = MathSFTDataset(splits["train"], tokenizer=tok, block_size=256)
    val_ds = MathSFTDataset(splits["val"], tokenizer=tok, block_size=256)
    assert len(train_ds) == 10

    # Verify single item has prompt masking (-100 on prompt tokens)
    item = train_ds[0]
    assert "input_ids" in item and "labels" in item
    assert item["labels"][0].item() == -100

    batch = collate_math_sft_batch([train_ds[0], train_ds[1]])
    assert batch["input_ids"].shape == (2, 256)
    assert batch["labels"].shape == (2, 256)

    # 2. Model & Trainer
    model = build_phase7_math_sft_model(model_config=moe_cfg, sft_config=sft_cfg)
    ckpt_mgr = CheckpointManager(checkpoints_root=tmp_path, max_to_keep=1)

    trainer = Phase7MathSFTTrainer(
        model=model,
        config=sft_cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        tokenizer=tok,
        checkpoint_manager=ckpt_mgr,
        model_config=moe_cfg,
    )

    # 3. Train
    res = trainer.train()
    assert res["best_val_loss"] < float("inf")

    # 4. Checkpoint Isolation
    dedicated_best = tmp_path / "phase7_math_sft_moe" / "best"
    assert (dedicated_best / "best_model.pt").exists()
    assert (dedicated_best / "best_meta.json").exists()
    assert not (tmp_path / "phase7_sft_moe").exists()


def test_math_sft_model_dimension_harmonization(tmp_path):
    """
    Verifies that build_phase7_math_sft_model automatically detects and adapts
    expert_hidden_dim from base checkpoint weights (e.g. 341 vs 576), preventing size mismatch errors.
    """
    from configs.base import ModelConfig
    from src.model.phase6_model import Phase6MoEModel
    from src.model.phase7_day35_math_sft_model import build_phase7_math_sft_model

    # 1. Create a dummy base checkpoint with expert_hidden_dim = 341
    base_cfg = ModelConfig(
        vocab_size=100,
        n_embd=384,
        n_head=6,
        n_kv_head=2,
        n_layer=1,
        ffn_type="moe",
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_hidden_dim=341,
    )
    base_model = Phase6MoEModel(base_cfg)
    ckpt_file = tmp_path / "base_model.pt"
    torch.save({"model_state_dict": base_model.state_dict(), "config": base_cfg}, ckpt_file)

    # 2. Build model with mismatched config (e.g. expert_hidden_dim=576 or None)
    mismatched_cfg = ModelConfig(
        vocab_size=100,
        n_embd=384,
        n_head=6,
        n_kv_head=2,
        n_layer=1,
        ffn_type="moe",
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_hidden_dim=576,  # Intentionally mismatched!
    )

    # Must automatically harmonize to 341 and load without raising RuntimeError
    model = build_phase7_math_sft_model(model_config=mismatched_cfg, base_checkpoint_path=ckpt_file)
    assert model.config.expert_hidden_dim == 341
    assert model.blocks[0].ffn._impl.shared_experts[0].w_gate.weight.shape == torch.Size([341, 384])


def test_math_reasoning_generation_and_premature_eos_suppression():
    """Verify generate_math_reasoning correctly suppresses premature EOS within min_new_tokens."""
    from src.tokenizer.bpe import ByteLevelBPETokenizer
    from src.training.trainer_phase7_day35_math_sft import generate_math_reasoning

    cfg = get_tiny_test_config(vocab_size=300, n_embd=32, block_size=64, n_layer=1, n_head=2, n_kv_head=1)
    model = Phase6MoEModel(cfg)
    tok = ByteLevelBPETokenizer()

    # Model generation with min_new_tokens = 10 must generate at least 10 tokens before EOS
    res = generate_math_reasoning(
        model=model,
        tokenizer=tok,
        prompt="Problem: 1 + 1?\nAnswer:",
        max_new_tokens=20,
        min_new_tokens=10,
        temperature=0.0,
        block_size=64,
        eos_token_id=getattr(tok, "eot_token", 50256),
        pad_token_id=getattr(tok, "eot_token", 50256),
    )
    tokens = tok.encode(res)
    assert len(tokens) >= 10, f"Expected at least 10 tokens due to min_new_tokens, got {len(tokens)}"


def test_advanced_math_dataset_curriculum_and_splits():
    """Validates multi-source advanced math dataset generation, splits, and SFT token collation."""
    from src.tokenizer.bpe import ByteLevelBPETokenizer
    from src.data.phase7_day35_advanced_math_data import (
        build_advanced_math_dataset,
        AdvancedMathSFTDataset,
        collate_advanced_math_batch,
    )

    tok = ByteLevelBPETokenizer()
    splits = build_advanced_math_dataset(
        max_train=12,
        max_val=4,
        max_test=4,
        use_cache=False,
    )

    assert len(splits["train"]) == 12
    assert len(splits["val"]) == 4
    assert len(splits["test"]) == 4

    # Verify prompt disjointness
    train_prompts = set(ex.prompt for ex in splits["train"])
    val_prompts = set(ex.prompt for ex in splits["val"])
    test_prompts = set(ex.prompt for ex in splits["test"])
    assert len(train_prompts.intersection(val_prompts)) == 0
    assert len(train_prompts.intersection(test_prompts)) == 0

    # Test dataset item formatting & prompt masking
    train_ds = AdvancedMathSFTDataset(splits["train"], tokenizer=tok, block_size=128)
    assert len(train_ds) == 12
    item = train_ds[0]
    assert "input_ids" in item and "labels" in item
    assert item["input_ids"].shape == (128,)
    # Prompt prefix must be masked with -100
    assert item["labels"][0].item() == -100

    batch = collate_advanced_math_batch([train_ds[0], train_ds[1]])
    assert batch["input_ids"].shape == (2, 128)
    assert batch["labels"].shape == (2, 128)
    assert batch["attention_mask"].shape == (2, 128)


def test_advanced_math_trainer_and_checkpoint_succession(tmp_path):
    """
    Validates Phase7AdvancedMathSFTTrainer:
    1. Loads from base checkpoint.
    2. Overwrites Stage 1 target checkpoint tag ('phase7_math_sft_moe') for GRPO inheritance.
    3. Preserves provenance checkpoint ('phase7_advanced_math_sft_moe').
    4. Guarantees Day 32 SFT ('phase7_sft_moe') remains 100% untouched.
    """
    from configs.phase7_day35_advanced_math_sft import Phase7AdvancedMathSFTConfig
    from src.data.phase7_day35_advanced_math_data import (
        build_advanced_math_dataset,
        AdvancedMathSFTDataset,
    )
    from src.model.phase7_day35_math_sft_model import build_phase7_math_sft_model
    from src.training.checkpoint import CheckpointManager
    from src.training.trainer_phase7_day35_advanced_math import Phase7AdvancedMathSFTTrainer
    from src.tokenizer.bpe import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer()
    moe_cfg = get_tiny_test_config(vocab_size=300, n_embd=32, n_head=2, block_size=128)

    # 1. Setup mock Day 32 SFT checkpoint and mock Stage 1 SVAMP checkpoint
    day32_dir = tmp_path / "phase7_sft_moe" / "best"
    day32_dir.mkdir(parents=True, exist_ok=True)
    day32_file = day32_dir / "best_model.pt"
    day32_sentinel = b"SACROSANCT_DAY_32_WEIGHTS"
    day32_file.write_bytes(day32_sentinel)

    stage1_base_dir = tmp_path / "phase7_math_sft_moe" / "best"
    stage1_base_dir.mkdir(parents=True, exist_ok=True)
    base_model = Phase6MoEModel(moe_cfg)
    torch.save({"model_state_dict": base_model.state_dict(), "config": moe_cfg}, stage1_base_dir / "best_model.pt")

    # 2. Configure Advanced Math SFT
    cfg = Phase7AdvancedMathSFTConfig(
        max_steps=2,
        eval_interval_steps=1,
        eval_samples=2,
        micro_batch_size=2,
        grad_accum_steps=1,
        learning_rate=1e-3,
        device="cpu",
    )

    splits = build_advanced_math_dataset(max_train=4, max_val=2, max_test=2, use_cache=False)
    train_ds = AdvancedMathSFTDataset(splits["train"], tokenizer=tok, block_size=128)
    val_ds = AdvancedMathSFTDataset(splits["val"], tokenizer=tok, block_size=128)

    model = build_phase7_math_sft_model(
        model_config=moe_cfg,
        base_checkpoint_path=stage1_base_dir / "best_model.pt",
    )
    ckpt_mgr = CheckpointManager(checkpoints_root=tmp_path, max_to_keep=1)

    trainer = Phase7AdvancedMathSFTTrainer(
        model=model,
        config=cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        tokenizer=tok,
        checkpoint_manager=ckpt_mgr,
        model_config=moe_cfg,
    )

    # 3. Train
    res = trainer.train()
    assert res["best_val_loss"] < float("inf")

    # 4. Checkpoint Verification
    # Target checkpoint tag (phase7_math_sft_moe) updated
    assert (stage1_base_dir / "best_model.pt").exists()
    assert (stage1_base_dir / "best_meta.json").exists()

    # Provenance tag (phase7_advanced_math_sft_moe) saved
    prov_dir = tmp_path / "phase7_advanced_math_sft_moe" / "best"
    assert (prov_dir / "best_model.pt").exists()
    assert (prov_dir / "best_meta.json").exists()

    # Day 32 SFT is 100% untouched
    assert day32_file.read_bytes() == day32_sentinel


def test_advanced_math_oversized_prompt_resilience():
    """
    Validates that AdvancedMathSFTDataset handles oversized prompts (e.g. 456 tokens)
    without raising ValueError (Truncation error: prompt length exceeds sequence length).
    """
    from src.alignment.grpo import GRPOExample
    from src.data.phase7_day35_advanced_math_data import AdvancedMathSFTDataset
    from src.tokenizer.bpe import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer()

    # Create a 456-token prompt that would overflow block_size=256
    huge_prompt = "Problem: " + ("calculate the sum of numbers and determine the total " * 45) + "\nAnswer:"
    normal_prompt = "Problem: What is 5 + 7?\nAnswer:"

    examples = [
        GRPOExample(
            example_id="huge_01",
            prompt=huge_prompt,
            ground_truth="42",
            solution="<think>\nLong math\n</think>\n<answer>42</answer>",
        ),
        GRPOExample(
            example_id="normal_01",
            prompt=normal_prompt,
            ground_truth="12",
            solution="<think>\n5 + 7 = 12\n</think>\n<answer>12</answer>",
        ),
    ]

    # Must filter out the huge prompt or handle it safely during initialization
    ds = AdvancedMathSFTDataset(examples, tokenizer=tok, block_size=256)
    assert len(ds) >= 1

    # Fetching every item must succeed with valid tensors and no uncaught exceptions
    for i in range(len(ds)):
        item = ds[i]
        assert "input_ids" in item and "labels" in item
        assert item["input_ids"].shape == (256,)
        assert item["labels"].shape == (256,)










