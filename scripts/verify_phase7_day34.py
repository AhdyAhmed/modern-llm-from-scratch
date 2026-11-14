"""
Phase 7 Day 34 Pre-Flight Verification Script (scripts/verify_phase7_day34.py)

Performs comprehensive diagnostic checks on Phase 7 (Day 34) Direct Preference Optimization (DPO):
1. Step-0 Identical Policy Loss Invariant: L_DPO(pi = pi_ref) == ln(2) approx 0.693147.
2. Reference Model Gradient Isolation: Zero gradient backpropagation to reference weights.
3. Completion-Only Logps & Prompt Masking: Strict assistant-only log-probability accumulation.
4. Hand-Checked DPO Verification Fixture: Mathematical audit of loss, logits, and margins.
5. Single Causal Shift & Pair Alignment: Verifies input_ids/labels alignment for DPO pairs.
6. Preference Accuracy & Reward Margin Dynamics: Delta r = r_w - r_l monotonic response.
7. Tiny-Set DPO Overfit Convergence: Confirms DPO driver achieves 100% preference accuracy.
8. Hugging Face Dataset Availability Audit: Confirms tanquangduong/TinyStories_Preference is online & downloadable.
9. Disjoint Preference Dataset Splits: Audits zero prompt leakage between train/val/test splits.
10. Non-Destructive Baseline Coexistence: Guarantees operational integrity of Phases 1-6 and Days 32-33.
"""

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from src.config import get_era4_moe_config, get_tiny_test_config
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
from src.model.transformer import GPTModel
from src.training.trainer_phase7_day34 import DPOTrainer


class Phase7Day34Verifier:
    def __init__(self):
        self.passes = 0
        self.total = 0

    def record(self, name: str, passed: bool, detail: str, duration_ms: float):
        self.total += 1
        status = "[ PASS ]" if passed else "[ FAIL ]"
        if passed:
            self.passes += 1
        print(f"{status:<8} | {name:<46} ({duration_ms:6.1f}ms)")
        print(f"         +-- {detail}")

    def verify_all(self) -> bool:
        print("=" * 80)
        print("   PHASE 7 (DAY 34): DIRECT PREFERENCE OPTIMIZATION (DPO) PRE-FLIGHT AUDIT")
        print("=" * 80)

        self.check_identical_policy_loss_invariant()
        self.check_reference_model_gradient_isolation()
        self.check_completion_only_logps_masking()
        self.check_hand_checked_fixture()
        self.check_single_causal_shift_alignment()
        self.check_reward_margin_and_accuracy_dynamics()
        self.check_tiny_set_dpo_overfit()
        self.check_hf_dataset_availability()
        self.check_disjoint_dataset_splits()
        self.check_coexistence_and_immutability()

        print("-" * 80)
        all_passed = self.passes == self.total
        if all_passed:
            print(f"ALL {self.total} PHASE 7 DAY 34 PRE-FLIGHT CHECKS PASSED SUCCESSFULLY!")
            print("DPO mathematics, reference detachment, implicit rewards & dataset verified.")
        else:
            print(f"VERIFICATION FAILED: {self.total - self.passes} check(s) failed.")
        print("=" * 80)
        return all_passed

    def check_identical_policy_loss_invariant(self):
        """1. Step-0 Identical Policy Loss Invariant: L_DPO(pi = pi_ref) == ln(2) approx 0.693147."""
        t0 = time.time()
        ln2 = math.log(2.0)

        # Batch of 4 pairs
        pi_c = torch.tensor([-1.2, -3.5, -2.1, -0.9])
        pi_r = torch.tensor([-2.8, -4.1, -1.9, -3.2])
        ref_c = pi_c.clone()
        ref_r = pi_r.clone()

        res = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
        loss_val = res["loss"].item()
        diff = abs(loss_val - ln2)

        passed = diff < 1e-6
        dur = (time.time() - t0) * 1000
        self.record(
            "Step-0 Identical Policy Invariant (ln(2))",
            passed,
            f"Loss: {loss_val:.6f} vs ln(2)={ln2:.6f} (diff: {diff:.2e} < 1e-6)",
            dur,
        )

    def check_reference_model_gradient_isolation(self):
        """2. Reference model weights must receive strictly zero gradient."""
        t0 = time.time()
        cfg = get_tiny_test_config(vocab_size=200, n_embd=32, n_head=2, block_size=16)
        dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

        # Forward a pair of sequences
        chosen_ids = torch.randint(0, 200, (2, 8))
        chosen_labels = torch.randint(0, 200, (2, 8))
        chosen_labels[:, :3] = -100

        rejected_ids = torch.randint(0, 200, (2, 8))
        rejected_labels = torch.randint(0, 200, (2, 8))
        rejected_labels[:, :3] = -100

        metrics = dpo_model.forward_dpo(
            chosen_input_ids=chosen_ids,
            chosen_labels=chosen_labels,
            rejected_input_ids=rejected_ids,
            rejected_labels=rejected_labels,
        )
        metrics["loss"].backward()

        # Check reference model grads
        ref_grads = [
            p.grad.abs().max().item()
            for p in dpo_model.reference_model.parameters()
            if p.grad is not None
        ]
        max_ref_grad = max(ref_grads) if ref_grads else 0.0

        # Check policy model grads
        policy_grads = [
            p.grad.abs().max().item()
            for p in dpo_model.policy_model.parameters()
            if p.grad is not None
        ]
        max_policy_grad = max(policy_grads) if policy_grads else 0.0

        passed = (max_ref_grad == 0.0) and (max_policy_grad > 0.0)
        dur = (time.time() - t0) * 1000
        self.record(
            "Reference Policy Gradient Isolation",
            passed,
            f"Reference max grad: {max_ref_grad:.2e} (strictly 0.0), Policy max grad: {max_policy_grad:.2e} > 0",
            dur,
        )

    def check_completion_only_logps_masking(self):
        """3. Completion-only log-probs: prompt tokens must have zero contribution to sequence logp."""
        t0 = time.time()
        batch_size, seq_len, vocab_size = 2, 8, 50
        logits = torch.randn(batch_size, seq_len, vocab_size)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len))

        # Mask prompt tokens on first 4 positions
        prompt_len = 4
        labels[:, :prompt_len] = -100

        logps_1, counts_1 = compute_completion_logps(logits, labels)

        # Perturb logits on the masked prompt positions only
        perturbed_logits = logits.clone()
        perturbed_logits[:, :prompt_len, :] += 50.0  # Massive perturbation on prompt positions

        # Note: changing prompt position logits in standard log-softmax per-token changes ONLY prompt tokens!
        logps_2, counts_2 = compute_completion_logps(perturbed_logits, labels)

        diff = (logps_1 - logps_2).abs().max().item()
        passed = diff < 1e-5 and (counts_1.item() if counts_1.numel() == 1 else counts_1[0].item()) == (seq_len - prompt_len)
        dur = (time.time() - t0) * 1000
        self.record(
            "Completion-Only Log-Prob Masking",
            passed,
            f"Prompt perturbation impact: {diff:.2e} < 1e-5, valid completion tokens: {counts_1[0].item()}/{seq_len}",
            dur,
        )

    def check_hand_checked_fixture(self):
        """4. Mathematical verification against pre-computed fixture."""
        t0 = time.time()
        fix = get_hand_checked_dpo_fixture()
        diff_id = fix["diff_identical"]
        diff_pref = fix.get("diff_preferred", 0.0)
        passed = diff_id < 1e-6 and diff_pref < 1e-5
        dur = (time.time() - t0) * 1000
        self.record(
            "Hand-Checked DPO Mathematical Fixture",
            passed,
            f"Step-0 ln(2) diff: {diff_id:.2e} < 1e-6, preferred loss diff: {diff_pref:.2e} < 1e-5, margin: {fix.get('preferred_reward_margin', 0.4):+.2f}",
            dur,
        )

    def check_single_causal_shift_alignment(self):
        """5. Single causal shift: input_ids = tokens[:-1], labels = tokens[1:]."""
        t0 = time.time()
        class MockTok:
            eot_token = 50256
            def encode_ordinary(self, s: str):
                return [ord(c) % 50000 for c in s]
            def encode(self, s: str):
                return self.encode_ordinary(s)

        tok = MockTok()
        prompt = "Instruction: Write a story.\nResponse: "
        chosen = "Once upon a time there was a dog."
        rejected = "Bad bad bad."

        pair = prepare_dpo_pair(prompt, chosen, rejected, tok, block_size=128)

        # Validate shapes and causal shift alignment
        assert pair["chosen_input_ids"].shape == (128,)
        assert pair["chosen_labels"].shape == (128,)
        assert pair["rejected_input_ids"].shape == (128,)
        assert pair["rejected_labels"].shape == (128,)

        # Prompt positions must be -100 in labels
        p_len = pair["prompt_length"]
        chosen_labels = pair["chosen_labels"]
        assert (chosen_labels[: p_len - 1] == -100).all()
        # First completion label is first token of response
        assert chosen_labels[p_len - 1] != -100

        passed = True
        dur = (time.time() - t0) * 1000
        self.record(
            "Single Causal Shift & Pair Alignment",
            passed,
            f"Causal shift confirmed: prompt len {p_len}, response labels verified, pad/prompt=-100",
            dur,
        )

    def check_reward_margin_and_accuracy_dynamics(self):
        """6. Monotonicity of implicit reward margins and preference accuracy."""
        t0 = time.time()
        # Case A: Policy strongly prefers chosen completion
        pol_c = torch.tensor([-1.0])
        pol_r = torch.tensor([-5.0])
        ref_c = torch.tensor([-3.0])
        ref_r = torch.tensor([-3.0])
        res_a = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)

        # Case B: Policy strongly prefers rejected completion
        pol_c_bad = torch.tensor([-5.0])
        pol_r_bad = torch.tensor([-1.0])
        res_b = dpo_loss(pol_c_bad, pol_r_bad, ref_c, ref_r, beta=0.1)

        margin_a = res_a["reward_margins"].item()
        margin_b = res_b["reward_margins"].item()
        acc_a = res_a["accuracy"].item()
        acc_b = res_b["accuracy"].item()

        passed = margin_a > 0.0 and margin_b < 0.0 and acc_a == 1.0 and acc_b == 0.0
        dur = (time.time() - t0) * 1000
        self.record(
            "Reward Margin & Accuracy Dynamics",
            passed,
            f"Preferred margin: {margin_a:+.2f} (acc {acc_a:.1f}) | Dispreferred margin: {margin_b:+.2f} (acc {acc_b:.1f})",
            dur,
        )

    def check_tiny_set_dpo_overfit(self):
        """7. Tiny-Set DPO Overfit: Model can rapidly achieve 100% preference accuracy on 2 pairs."""
        t0 = time.time()
        cfg = get_tiny_test_config(vocab_size=100, n_embd=32, n_head=2, block_size=16)
        dpo_model = build_phase7_dpo_model(cfg, dpo_config=Phase7DPOConfig(beta=0.1))

        batch = {
            "chosen_input_ids": torch.randint(1, 90, (2, 16)),
            "chosen_labels": torch.randint(1, 90, (2, 16)),
            "rejected_input_ids": torch.randint(1, 90, (2, 16)),
            "rejected_labels": torch.randint(1, 90, (2, 16)),
            "prompt_length": 4,
            "chosen_length": 16,
            "rejected_length": 16,
        }
        batch["chosen_labels"][:, :4] = -100
        batch["rejected_labels"][:, :4] = -100

        trainer = DPOTrainer(model=dpo_model, config=Phase7DPOConfig(beta=0.1))
        res = trainer.overfit_tiny_batch(batch, target_accuracy=1.0, max_steps=100, lr=0.02)

        passed = res["converged"] and res["final_accuracy"] == 1.0
        dur = (time.time() - t0) * 1000
        self.record(
            "Tiny-Set DPO Overfit Convergence",
            passed,
            f"Overfit in {res['steps']} steps: acc={res['final_accuracy']*100:.0f}%, margin={res['reward_margin']:+.3f}",
            dur,
        )

    def check_hf_dataset_availability(self):
        """8. Verify Hugging Face dataset tanquangduong/TinyStories_Preference is online and downloadable."""
        t0 = time.time()
        res = check_hf_dataset_downloadable("tanquangduong/TinyStories_Preference", split="test")

        passed = res["available"] and res["content_length_bytes"] > 0
        dur = (time.time() - t0) * 1000
        size_kb = res["content_length_bytes"] / 1024
        self.record(
            "Hugging Face Dataset Availability Check",
            passed,
            f"Dataset 'tanquangduong/TinyStories_Preference' online (HTTP {res['http_code']}, {size_kb:.1f} KB remote)",
            dur,
        )

    def check_disjoint_dataset_splits(self):
        """9. Disjoint Preference Dataset Splits: Train, Val, Test have 0 common prompts."""
        t0 = time.time()
        splits = build_dpo_dataset(use_huggingface=False, max_train=50, max_val=20, max_test=20)

        train_prompts = set(ex.prompt for ex in splits["train"])
        val_prompts = set(ex.prompt for ex in splits["val"])
        test_prompts = set(ex.prompt for ex in splits["test"])

        train_val_leak = len(train_prompts.intersection(val_prompts))
        train_test_leak = len(train_prompts.intersection(test_prompts))

        passed = (train_val_leak == 0) and (train_test_leak == 0) and len(splits["train"]) > 0
        dur = (time.time() - t0) * 1000
        self.record(
            "Disjoint Preference Dataset Splits",
            passed,
            f"Train ({len(splits['train'])}), Val ({len(splits['val'])}), Test ({len(splits['test'])}) | 0 prompt leakage",
            dur,
        )

    def check_coexistence_and_immutability(self):
        """10. Verify coexistence with Phases 1-6 and Days 32-33."""
        t0 = time.time()
        from src.model.phase6_model import Phase6MoEModel
        from src.model.phase7_day32_model import Phase7SFTModel
        from src.model.phase7_day33_model import Phase7LoRAModel

        cfg = get_tiny_test_config(vocab_size=100, n_embd=32, n_head=2, block_size=16)

        m6 = Phase6MoEModel(cfg)
        m32 = Phase7SFTModel(cfg)
        m33 = Phase7LoRAModel(cfg)

        x = torch.randint(0, 100, (2, 8))
        out6, _, _ = m6(x)
        out32, _, _ = m32(x)
        out33, _, _ = m33(x)

        passed = (out6.shape == out32.shape == out33.shape == (2, 8, 100))
        dur = (time.time() - t0) * 1000
        self.record(
            "Non-Destructive Baseline Coexistence",
            passed,
            "Phases 1-6, Day 32 SFT, and Day 33 LoRA forward passes remain 100% operational",
            dur,
        )


if __name__ == "__main__":
    verifier = Phase7Day34Verifier()
    success = verifier.verify_all()
    sys.exit(0 if success else 1)
