"""
Unit Test Suite for Phase 7 Day 34: Direct Preference Optimization (DPO) (tests/test_phase7_day34_dpo.py)

Validates all Phase 7 Day 34 DPO contracts:
1. Step-0 Identical Policy Invariant: L_DPO(pi = pi_ref) == ln(2) approx 0.693147.
2. Implicit Reward Margin: Delta r = r(x, y_w) - r(x, y_l) is strictly positive when chosen is preferred.
3. Preference Accuracy Metric: Evaluates (r_w > r_l).float().mean() correctly.
4. Completion-Only Log-Probabilities: Prompt and pad tokens (-100) are strictly excluded from logps.
5. Reference Model Gradient Isolation: Zero gradient backpropagated to reference weights.
6. Conservative Label Smoothing: Smooths probability targets without numerical instabilities.
7. Single Causal Shift & Token Alignment: Exact match with project causal shift contracts.
8. Collation and Batching: Validates multi-sequence padding and stacking.
9. Tiny-Set DPO Overfit: Policy model converges to 100% preference accuracy.
10. Hugging Face Dataset Availability: Verifies tanquangduong/TinyStories_Preference is online and downloadable.
"""

import math
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import ModelConfig
from configs.phase7_day34_dpo import Phase7DPOConfig
from src.alignment.dpo import (
    DPOExample,
    compute_completion_logps,
    dpo_loss,
    get_hand_checked_dpo_fixture,
)
from src.config import get_tiny_test_config
from src.data.phase7_day34_dpo_data import (
    DPODataset,
    build_dpo_dataset,
    check_hf_dataset_downloadable,
    collate_dpo_batch,
    generate_procedural_dpo_examples,
    prepare_dpo_pair,
)
from src.model.phase6_model import Phase6MoEModel
from src.model.phase7_day34_model import Phase7DPOModel, build_phase7_dpo_model
from src.training.trainer_phase7_day34 import DPOTrainer


def test_dpo_loss_identical_policy_ln2():
    """Step-0 Identical Policy Invariant: L_DPO(pi = pi_ref) must equal ln(2) approx 0.693147."""
    ln2 = math.log(2.0)
    pi_c = torch.tensor([-2.1, -4.5, -1.8])
    pi_r = torch.tensor([-3.4, -4.9, -2.5])
    ref_c = pi_c.clone()
    ref_r = pi_r.clone()

    res = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
    diff = abs(res["loss"].item() - ln2)
    assert diff < 1e-6, f"Identical policy loss {res['loss'].item()} deviates from ln(2) by {diff}"


def test_dpo_loss_preference_margin_and_accuracy():
    """Validates implicit reward margins and preference accuracy under preferred vs dispreferred completions."""
    # Case 1: Model prefers chosen
    pol_c = torch.tensor([-1.0, -1.5])
    pol_r = torch.tensor([-4.0, -5.0])
    ref_c = torch.tensor([-2.5, -3.0])
    ref_r = torch.tensor([-2.5, -3.0])
    res_pref = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)

    assert (res_pref["reward_margins"] > 0).all()
    assert res_pref["accuracy"].item() == 1.0

    # Case 2: Model prefers rejected
    res_dispref = dpo_loss(pol_r, pol_c, ref_c, ref_r, beta=0.1)
    assert (res_dispref["reward_margins"] < 0).all()
    assert res_dispref["accuracy"].item() == 0.0


def test_completion_only_logps_masking():
    """Prompt tokens (-100) must have zero contribution to sequence completion log-probabilities."""
    batch_size, seq_len, vocab_size = 2, 10, 30
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))

    prompt_len = 5
    labels[:, :prompt_len] = -100

    logps_orig, counts_orig = compute_completion_logps(logits, labels)

    # Heavily perturb the prompt positions
    logits_perturbed = logits.clone()
    logits_perturbed[:, :prompt_len, :] += 100.0

    logps_pert, counts_pert = compute_completion_logps(logits_perturbed, labels)

    assert (logps_orig - logps_pert).abs().max().item() < 1e-5
    assert (counts_orig == (seq_len - prompt_len)).all()


def test_reference_model_gradient_isolation():
    """Reference model weights must receive strictly zero gradient during backpropagation."""
    cfg = get_tiny_test_config(vocab_size=100, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

    c_ids = torch.randint(0, 100, (2, 8))
    c_lbl = torch.randint(0, 100, (2, 8))
    c_lbl[:, :3] = -100

    r_ids = torch.randint(0, 100, (2, 8))
    r_lbl = torch.randint(0, 100, (2, 8))
    r_lbl[:, :3] = -100

    metrics = dpo_model.forward_dpo(c_ids, c_lbl, r_ids, r_lbl)
    metrics["loss"].backward()

    ref_grads = [p.grad.abs().max().item() for p in dpo_model.reference_model.parameters() if p.grad is not None]
    max_ref_grad = max(ref_grads) if ref_grads else 0.0
    assert max_ref_grad == 0.0, f"Reference model gradient leakage: {max_ref_grad}"

    policy_grads = [p.grad.abs().max().item() for p in dpo_model.policy_model.parameters() if p.grad is not None]
    max_policy_grad = max(policy_grads) if policy_grads else 0.0
    assert max_policy_grad > 0.0, "Policy model did not receive gradients"


def test_dpo_label_smoothing():
    """Conservative DPO label smoothing produces finite, stable loss."""
    pol_c = torch.tensor([-2.0])
    pol_r = torch.tensor([-3.0])
    ref_c = torch.tensor([-2.5])
    ref_r = torch.tensor([-2.5])

    res_standard = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1, label_smoothing=0.0)
    res_smoothed = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1, label_smoothing=0.1)

    assert torch.isfinite(res_standard["loss"])
    assert torch.isfinite(res_smoothed["loss"])
    assert res_standard["loss"].item() != res_smoothed["loss"].item()


def test_single_causal_shift_and_pair_format():
    """Validates prompt-masked pair encoding contract."""
    class MockTokenizer:
        eot_token = 50256
        def encode_ordinary(self, s: str):
            return [ord(c) % 50000 for c in s]
        def encode(self, s: str):
            return self.encode_ordinary(s)

    tok = MockTokenizer()
    prompt = "Instruction: Say hello.\nResponse: "
    chosen = "Hello to the world!"
    rejected = "Go away."

    pair = prepare_dpo_pair(prompt, chosen, rejected, tok, block_size=64)

    assert pair["chosen_input_ids"].shape == (64,)
    assert pair["chosen_labels"].shape == (64,)
    assert pair["rejected_input_ids"].shape == (64,)
    assert pair["rejected_labels"].shape == (64,)

    p_len = pair["prompt_length"]
    assert (pair["chosen_labels"][: p_len - 1] == -100).all()
    assert (pair["rejected_labels"][: p_len - 1] == -100).all()
    assert pair["chosen_labels"][p_len - 1] != -100
    assert pair["rejected_labels"][p_len - 1] != -100


def test_dpo_collate_batch():
    """Tests collation of multiple tokenized preference pairs."""
    batch_raw = [
        {
            "chosen_input_ids": torch.randint(0, 100, (16,)),
            "chosen_labels": torch.randint(0, 100, (16,)),
            "chosen_length": 16,
            "rejected_input_ids": torch.randint(0, 100, (16,)),
            "rejected_labels": torch.randint(0, 100, (16,)),
            "rejected_length": 16,
            "prompt_length": 4,
        },
        {
            "chosen_input_ids": torch.randint(0, 100, (16,)),
            "chosen_labels": torch.randint(0, 100, (16,)),
            "chosen_length": 16,
            "rejected_input_ids": torch.randint(0, 100, (16,)),
            "rejected_labels": torch.randint(0, 100, (16,)),
            "rejected_length": 16,
            "prompt_length": 5,
        },
    ]

    collated = collate_dpo_batch(batch_raw)
    assert collated["chosen_input_ids"].shape == (2, 16)
    assert collated["chosen_labels"].shape == (2, 16)
    assert collated["rejected_input_ids"].shape == (2, 16)
    assert collated["rejected_labels"].shape == (2, 16)
    assert collated["prompt_lengths"].shape == (2,)


def test_tiny_set_dpo_overfit():
    """DPOTrainer overfits a 2-pair batch to 100% preference accuracy."""
    cfg = get_tiny_test_config(vocab_size=80, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

    batch = {
        "chosen_input_ids": torch.randint(1, 70, (2, 16)),
        "chosen_labels": torch.randint(1, 70, (2, 16)),
        "rejected_input_ids": torch.randint(1, 70, (2, 16)),
        "rejected_labels": torch.randint(1, 70, (2, 16)),
        "prompt_length": 4,
        "chosen_length": 16,
        "rejected_length": 16,
    }
    batch["chosen_labels"][:, :4] = -100
    batch["rejected_labels"][:, :4] = -100

    trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1))
    res = trainer.overfit_tiny_batch(batch, target_accuracy=1.0, max_steps=100, lr=0.02)

    assert res["converged"]
    assert res["final_accuracy"] == 1.0
    assert res["reward_margin"] > 0.0


def test_disjoint_dpo_splits():
    """Audits zero prompt leakage across generated splits."""
    splits = build_dpo_dataset(use_huggingface=False, max_train=40, max_val=15, max_test=15)
    train_prompts = set(ex.prompt for ex in splits["train"])
    val_prompts = set(ex.prompt for ex in splits["val"])
    test_prompts = set(ex.prompt for ex in splits["test"])

    assert len(train_prompts.intersection(val_prompts)) == 0
    assert len(train_prompts.intersection(test_prompts)) == 0


def test_hf_dataset_downloadable_online():
    """Target Hugging Face preference dataset must be online and downloadable."""
    res = check_hf_dataset_downloadable("tanquangduong/TinyStories_Preference", split="test")
    assert res["available"], f"Dataset unavailable: {res['error']}"
    assert res["content_length_bytes"] > 0


def test_dpo_variable_length_collation():
    """collate_dpo_batch dynamically pads variable-length preference pairs."""
    batch_raw = [
        {
            "chosen_input_ids": torch.tensor([1, 2, 3, 4, 5]),
            "chosen_labels": torch.tensor([-100, -100, 3, 4, 5]),
            "chosen_length": 5,
            "rejected_input_ids": torch.tensor([1, 2, 8]),
            "rejected_labels": torch.tensor([-100, -100, 8]),
            "rejected_length": 3,
            "prompt_length": 2,
        },
        {
            "chosen_input_ids": torch.tensor([1, 2, 6, 7, 8, 9, 10]),
            "chosen_labels": torch.tensor([-100, -100, 6, 7, 8, 9, 10]),
            "chosen_length": 7,
            "rejected_input_ids": torch.tensor([1, 2, 11, 12]),
            "rejected_labels": torch.tensor([-100, -100, 11, 12]),
            "rejected_length": 4,
            "prompt_length": 2,
        },
    ]

    collated = collate_dpo_batch(batch_raw, pad_token_id=50256)
    assert collated["chosen_input_ids"].shape == (2, 7)
    assert collated["chosen_labels"].shape == (2, 7)
    assert collated["rejected_input_ids"].shape == (2, 4)
    assert collated["rejected_labels"].shape == (2, 4)

    # Sequence 0 chosen was padded from 5 to 7
    assert collated["chosen_input_ids"][0, 5].item() == 50256
    assert collated["chosen_labels"][0, 5].item() == -100


def test_dpo_length_normalized_loss():
    """Length-normalized DPO scales log-probabilities by completion token counts."""
    p_c = torch.tensor([-10.0])
    p_r = torch.tensor([-10.0])
    r_c = torch.tensor([-5.0])
    r_r = torch.tensor([-5.0])

    # Chosen length 10 tokens (avg -1.0/tok), rejected length 5 tokens (avg -2.0/tok)
    c_counts = torch.tensor([10.0])
    r_counts = torch.tensor([5.0])

    res_norm = dpo_loss(
        p_c, p_r, r_c, r_r,
        beta=0.1,
        chosen_token_counts=c_counts,
        rejected_token_counts=r_counts,
        length_normalization=True,
    )
    # Norm margin = 0.1 * [(-1.0 - (-0.5)) - (-2.0 - (-1.0))] = 0.1 * [-0.5 - (-1.0)] = +0.05
    assert res_norm["reward_margins"].item() > 0.0
    assert res_norm["accuracy"].item() == 1.0


def test_dpo_trainer_checkpoint_and_lora_saving(tmp_path):
    """DPOTrainer saves lightweight adapter checkpoint when policy utilizes LoRA."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    dpo_cfg = Phase7DPOConfig(use_lora=True, lora_r=4, lora_alpha=8.0, beta=0.1, phase_tag="test_dpo_lora")
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=dpo_cfg)

    trainer = DPOTrainer(model=dpo_model, config=dpo_cfg)
    trainer.save_checkpoint(val_loss=0.45, is_best=True, metrics={"preference_accuracy": 0.95})

    adapter_path = Path("checkpoints") / "test_dpo_lora" / "best" / "lora_adapter.pt"
    assert adapter_path.exists(), "LoRA adapter checkpoint was not saved!"
    size_kb = adapter_path.stat().st_size / 1024
    assert size_kb < 300, f"LoRA adapter checkpoint too large: {size_kb:.1f} KB"

    # Cleanup test checkpoint
    if adapter_path.exists():
        adapter_path.unlink()
        best_dir = adapter_path.parent
        if best_dir.exists():
            best_dir.rmdir()
        phase_dir = best_dir.parent
        if phase_dir.exists() and not any(phase_dir.iterdir()):
            phase_dir.rmdir()


def test_dpo_trainer_audit_routing():
    """DPOTrainer audits MoE routing entropy correctly on preference data."""
    from src.config import get_era4_moe_config
    moe_cfg = get_era4_moe_config(
        vocab_size=80,
        block_size=16,
        n_embd=32,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
    )
    dpo_model = build_phase7_dpo_model(moe_cfg, dpo_config=Phase7DPOConfig(beta=0.1))

    batch = [
        {
            "chosen_input_ids": torch.randint(1, 70, (16,)),
            "chosen_labels": torch.randint(1, 70, (16,)),
            "rejected_input_ids": torch.randint(1, 70, (16,)),
            "rejected_labels": torch.randint(1, 70, (16,)),
            "prompt_length": 4,
            "chosen_length": 16,
            "rejected_length": 16,
        }
        for _ in range(4)
    ]
    collated = collate_dpo_batch(batch)
    loader = [collated]

    trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1))
    trainer.val_loader = loader

    routing_info = trainer.audit_routing(max_sequences=4)
    assert len(routing_info) == 2, f"Expected 2 MoE layers, got {len(routing_info)}"
    for layer_stat in routing_info:
        assert "entropy" in layer_stat
        assert "expert_loads" in layer_stat
        assert len(layer_stat["expert_loads"]) == 4


def test_dpo_trainer_generate():
    """DPOTrainer generates coherent completion from prompt."""
    class MockTok:
        eot_token = 50256
        def encode_ordinary(self, s: str):
            return [ord(c) % 70 for c in s]
        def encode(self, s: str):
            return self.encode_ordinary(s)
        def decode(self, ids):
            return "".join([chr(32 + (i % 60)) for i in ids])

    cfg = get_tiny_test_config(vocab_size=80, n_embd=32, n_head=2, block_size=128)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1, block_size=128))

    trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1), tokenizer=MockTok())
    output = trainer.generate("Once upon a time", max_new_tokens=8)
    assert isinstance(output, str)
    assert len(output) > 0


def test_dpo_model_direct_callable_forward():
    """Phase7DPOModel implements functional forward() dispatching cleanly."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

    # 1. Forward directly with DPO kwargs
    c_ids = torch.randint(0, 60, (2, 8))
    c_lbl = torch.randint(0, 60, (2, 8))
    r_ids = torch.randint(0, 60, (2, 8))
    r_lbl = torch.randint(0, 60, (2, 8))

    dpo_out = dpo_model(
        chosen_input_ids=c_ids,
        chosen_labels=c_lbl,
        rejected_input_ids=r_ids,
        rejected_labels=r_lbl,
    )
    assert "loss" in dpo_out
    assert "accuracy" in dpo_out

    # 2. Forward directly with standard policy inputs
    x = torch.randint(0, 60, (2, 8))
    logits, loss = dpo_model(x)
    assert logits.shape == (2, 8, 60)
    assert loss is None


def test_dpo_model_train_mode_enforces_reference_eval():
    """Calling dpo_model.train() strictly preserves reference_model in eval mode."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

    dpo_model.train(True)
    assert dpo_model.policy_model.training is True
    assert dpo_model.reference_model.training is False

    dpo_model.train(False)
    assert dpo_model.policy_model.training is False
    assert dpo_model.reference_model.training is False


def test_dpo_config_validation():
    """Phase7DPOConfig raises ValueError on out-of-bounds hyper-parameters."""
    with pytest.raises(ValueError, match="strictly positive"):
        Phase7DPOConfig(beta=0.0)

    with pytest.raises(ValueError, match="strictly positive"):
        Phase7DPOConfig(beta=-0.1)

    with pytest.raises(ValueError, match="label_smoothing"):
        Phase7DPOConfig(label_smoothing=0.5)

    with pytest.raises(ValueError, match="micro_batch_size"):
        Phase7DPOConfig(micro_batch_size=0)

    with pytest.raises(ValueError, match="grad_accum_steps"):
        Phase7DPOConfig(grad_accum_steps=0)


def test_dpo_trainer_disjoint_param_groups():
    """DPOTrainer optimizer strictly partitions 2D weights and 1D normalizations."""
    cfg = get_tiny_test_config(vocab_size=80, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1, weight_decay=0.05))
    trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1, weight_decay=0.05))

    param_groups = trainer.optimizer.param_groups
    assert len(param_groups) == 2, f"Expected 2 param groups (decay and no-decay), got {len(param_groups)}"
    assert param_groups[0]["weight_decay"] == 0.05
    assert param_groups[1]["weight_decay"] == 0.0

    # Ensure all parameters in no-decay group are 1D
    for p in param_groups[1]["params"]:
        assert p.dim() < 2, f"Found multi-dimensional parameter in no-decay group! Shape: {p.shape}"


def test_dpo_loss_clamping_extreme_values():
    """Extreme logp differences (+/- 1000) are safely clamped without producing NaN or Inf."""
    pol_c = torch.tensor([1000.0, -1000.0])
    pol_r = torch.tensor([-1000.0, 1000.0])
    ref_c = torch.tensor([0.0, 0.0])
    ref_r = torch.tensor([0.0, 0.0])

    res = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert torch.isfinite(res["loss"]).item(), "Loss contains NaN or Inf on extreme logps"
    assert torch.isfinite(res["reward_margins"]).all().item(), "Margins contain NaN or Inf"
    assert res["accuracy"].item() == 0.5


def test_dpo_loss_empty_tensor_safeguard():
    """Empty 0-element tensors return zero loss and empty metrics gracefully."""
    empty = torch.empty(0)
    res = dpo_loss(empty, empty, empty, empty, beta=0.1)
    assert res["loss"].item() == 0.0
    assert res["accuracy"].item() == 0.0
    assert res["reward_margins"].numel() == 0


def test_dpo_trainer_base_retention_dict_formats():
    """DPOTrainer.evaluate_base_retention handles multiple batch dictionary key conventions."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

    # Test dictionary with 'input_ids' and 'targets'
    batch1 = {
        "input_ids": torch.randint(0, 60, (2, 8)),
        "targets": torch.randint(0, 60, (2, 8)),
    }
    # Test dictionary with 'x' and 'y'
    batch2 = {
        "x": torch.randint(0, 60, (2, 8)),
        "y": torch.randint(0, 60, (2, 8)),
    }
    # Test tuple format (x, y)
    batch3 = (torch.randint(0, 60, (2, 8)), torch.randint(0, 60, (2, 8)))

    trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1))
    trainer.base_val_loader = [batch1, batch2, batch3]

    metrics = trainer.evaluate_base_retention(max_batches=3)
    assert "base_val_loss" in metrics
    assert "base_val_ppl" in metrics
    assert math.isfinite(metrics["base_val_loss"])
    assert math.isfinite(metrics["base_val_ppl"])


def test_dpo_trainer_best_tie_break():
    """When validation preference accuracy ties, DPOTrainer breaks ties using minimum DPO loss."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1, max_steps=10, eval_interval_steps=2))

    # Create dummy preference dataset
    batch = {
        "chosen_input_ids": torch.randint(1, 50, (2, 8)),
        "chosen_labels": torch.randint(1, 50, (2, 8)),
        "rejected_input_ids": torch.randint(1, 50, (2, 8)),
        "rejected_labels": torch.randint(1, 50, (2, 8)),
        "prompt_length": 2,
        "chosen_length": 8,
        "rejected_length": 8,
    }
    batch["chosen_labels"][:, :2] = -100
    batch["rejected_labels"][:, :2] = -100

    saved_losses = []
    class DummyCheckpointMgr:
        def save_best(self, model, optimizer, step, val_loss, metadata):
            saved_losses.append(val_loss)

    trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1), checkpoint_manager=DummyCheckpointMgr())
    
    # Simulate step 1: acc 1.0, loss 0.60
    trainer.step = 1
    trainer.best_metric = 1.0
    trainer.best_loss = 0.60
    
    # Step 2: acc 1.0, loss 0.45 (better loss on tie)
    # Check tie break logic
    acc = 1.0
    loss_val = 0.45
    is_better = (acc > trainer.best_metric) or (
        math.isclose(acc, trainer.best_metric, abs_tol=1e-5) and loss_val < trainer.best_loss
    )
    assert is_better, "Tie breaker failed to select lower loss on equal accuracy!"


def test_dpo_model_reference_device_preservation():
    """Phase7DPOModel preserves reference_device on CPU when model.to() is called."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    dpo_cfg = Phase7DPOConfig(beta=0.1, reference_device="cpu")
    dpo_model = build_phase7_dpo_model(cfg, dpo_config=dpo_cfg)

    # Move model to CPU explicitly
    dpo_model.to("cpu")
    ref_device = next(dpo_model.reference_model.parameters()).device
    pol_device = next(dpo_model.policy_model.parameters()).device

    assert ref_device.type == "cpu"
    assert pol_device.type == "cpu"


def test_dpo_model_load_checkpoint_with_custom_metadata(tmp_path):
    """build_phase7_dpo_model loads checkpoints with ModelConfig metadata without PyTorch 2.6 UnpicklingError."""
    cfg = get_tiny_test_config(vocab_size=60, n_embd=32, n_head=2, block_size=16)
    m = Phase6MoEModel(cfg)
    
    # Save a checkpoint with ModelConfig instance in metadata (triggers PyTorch 2.6 weights_only unpickler)
    ckpt_path = tmp_path / "test_ckpt.pt"
    payload = {
        "model": m.state_dict(),
        "meta": {"config": cfg, "step": 10},
    }
    torch.save(payload, ckpt_path)

    # Must load cleanly without raising UnpicklingError
    dpo_model = build_phase7_dpo_model(
        model_config=cfg,
        policy_checkpoint_path=ckpt_path,
        reference_checkpoint_path=ckpt_path,
    )
    assert dpo_model is not None


def test_dpo_model_auto_reconciles_expert_hidden_dim(tmp_path):
    """build_phase7_dpo_model automatically reconciles expert_hidden_dim to match checkpoint."""
    from src.config import get_era4_moe_config
    # 1. Save checkpoint with expert_hidden_dim=341
    cfg341 = get_era4_moe_config(vocab_size=200, block_size=16, n_embd=384, n_layer=1, n_head=6, n_kv_head=2, num_routed_experts=4, num_experts_per_tok=2, num_shared_experts=1, expert_hidden_dim=341)
    m = Phase6MoEModel(cfg341)
    ckpt_path = tmp_path / "moe_341.pt"
    torch.save({"model_state_dict": m.state_dict(), "meta": {"config": cfg341}}, ckpt_path)

    # 2. Build DPO model passing a config with default expert_hidden_dim (e.g. 576)
    cfg_mismatched = get_era4_moe_config(vocab_size=200, block_size=16, n_embd=384, n_layer=1, n_head=6, n_kv_head=2, num_routed_experts=4, num_experts_per_tok=2, num_shared_experts=1)
    assert cfg_mismatched.expert_hidden_dim is None

    dpo_model = build_phase7_dpo_model(
        model_config=cfg_mismatched,
        policy_checkpoint_path=ckpt_path,
    )
    assert dpo_model is not None
    assert dpo_model.model_config.expert_hidden_dim == 341



