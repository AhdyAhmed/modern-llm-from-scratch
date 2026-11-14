"""
Direct Preference Optimization (DPO) Engine (src/alignment/dpo.py)

Implements Phase 7 / Day 34 DPO contracts:
1. Implicit Reward Formulation: r_theta(x, y) = beta * log(pi_theta(y|x) / pi_ref(y|x)).
2. DPO Loss Objective: -E_{(x, y_w, y_l)} [ log sigma( beta * ( log(pi_w/ref_w) - log(pi_l/ref_l) ) ) ].
3. Single Causal Shift: input_ids = tokens[:-1], labels = masked_tokens[1:].
4. Completion-Only Log-Probabilities: Prompt and padding tokens are masked with -100 so
   log pi(y|x) sums strictly over assistant response tokens.
5. Mathematical Step-0 Invariant: When pi_theta == pi_ref, L_DPO = ln(2) approx 0.693147.
6. Gradient Isolation: Reference policy is strictly detached (eval mode, requires_grad=False).
7. Hand-checked preference verification fixture.
"""

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DPOExample:
    """Structured DPO preference data record."""
    example_id: str
    prompt: str
    chosen: str
    rejected: str
    task: str = "preference_story"
    split: str = "train"  # "train", "val", "test"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DPOExample":
        return cls(
            example_id=data["example_id"],
            prompt=data["prompt"],
            chosen=data["chosen"],
            rejected=data["rejected"],
            task=data.get("task", "preference_story"),
            split=data.get("split", "train"),
            metadata=data.get("metadata", {}),
        )


def compute_completion_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_pad_token_id: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes sequence log-probabilities strictly over completion tokens.

    Args:
        logits: Tensor of shape (batch_size, seq_len, vocab_size).
        labels: Tensor of shape (batch_size, seq_len) with label_pad_token_id at prompt & pad positions.
        label_pad_token_id: Value indicating masked positions (default: -100).

    Returns:
        sequence_logps: Sum of log probabilities over valid completion tokens, shape (batch_size,).
        token_counts: Number of valid completion tokens per sequence, shape (batch_size,).
    """
    if logits.shape[:-1] != labels.shape:
        raise ValueError(
            f"Shape mismatch: logits shape {logits.shape[:-1]} does not match labels shape {labels.shape}"
        )

    # Compute log-softmax over vocabulary dimension in float32 for numerical stability
    log_probs = F.log_softmax(logits.float(), dim=-1)

    # Mask out prompt and padding tokens
    mask = (labels != label_pad_token_id)
    token_counts = mask.sum(dim=-1)

    # Replace masked label values with 0 for gather indexing safety and clamp within vocab bounds
    safe_labels = labels.masked_fill(~mask, 0).clamp(0, logits.shape[-1] - 1)

    # Gather log-probabilities corresponding to actual targets
    per_token_logps = torch.gather(
        log_probs,
        dim=-1,
        index=safe_labels.unsqueeze(-1),
    ).squeeze(-1)

    # Zero out non-completion positions
    masked_logps = per_token_logps * mask.float()
    sequence_logps = masked_logps.sum(dim=-1)

    return sequence_logps, token_counts


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    reference_free: bool = False,
    chosen_token_counts: Optional[torch.Tensor] = None,
    rejected_token_counts: Optional[torch.Tensor] = None,
    length_normalization: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Computes the Direct Preference Optimization (DPO) loss and implicit reward metrics.

    Args:
        policy_chosen_logps: log pi_theta(y_w | x), shape (B,)
        policy_rejected_logps: log pi_theta(y_l | x), shape (B,)
        reference_chosen_logps: log pi_ref(y_w | x), shape (B,)
        reference_rejected_logps: log pi_ref(y_l | x), shape (B,)
        beta: Temperature scaling parameter controlling deviation from reference policy.
        label_smoothing: Conservative DPO label smoothing parameter in [0.0, 0.5).
        reference_free: If True, evaluates implicit rewards assuming uniform reference policy.
        chosen_token_counts: Optional token counts for chosen completions, shape (B,).
        rejected_token_counts: Optional token counts for rejected completions, shape (B,).
        length_normalization: If True, normalizes sequence logps by completion length to mitigate length bias.

    Returns:
        Dict containing:
            - 'loss': Scalar DPO loss tensor.
            - 'chosen_rewards': Implicit rewards for chosen completions, shape (B,).
            - 'rejected_rewards': Implicit rewards for rejected completions, shape (B,).
            - 'reward_margins': Implicit reward differences r_w - r_l, shape (B,).
            - 'accuracy': Scalar preference accuracy in [0.0, 1.0].
    """
    # Defensive device and dtype alignment
    reference_chosen_logps = reference_chosen_logps.to(device=policy_chosen_logps.device, dtype=policy_chosen_logps.dtype)
    reference_rejected_logps = reference_rejected_logps.to(device=policy_rejected_logps.device, dtype=policy_rejected_logps.dtype)

    if length_normalization and chosen_token_counts is not None and rejected_token_counts is not None:
        c_scale = chosen_token_counts.to(policy_chosen_logps.device).clamp(min=1).float()
        r_scale = rejected_token_counts.to(policy_rejected_logps.device).clamp(min=1).float()
        pi_chosen = policy_chosen_logps / c_scale
        pi_rejected = policy_rejected_logps / r_scale
        ref_chosen = reference_chosen_logps / c_scale
        ref_rejected = reference_rejected_logps / r_scale
    else:
        pi_chosen = policy_chosen_logps
        pi_rejected = policy_rejected_logps
        ref_chosen = reference_chosen_logps
        ref_rejected = reference_rejected_logps

    pi_logratios = pi_chosen - pi_rejected

    if reference_free:
        ref_logratios = torch.zeros_like(pi_logratios)
        chosen_rewards = (beta * pi_chosen).detach()
        rejected_rewards = (beta * pi_rejected).detach()
    else:
        ref_logratios = ref_chosen - ref_rejected
        chosen_rewards = (beta * (pi_chosen - ref_chosen)).detach()
        rejected_rewards = (beta * (pi_rejected - ref_rejected)).detach()

    if policy_chosen_logps.numel() == 0:
        device = policy_chosen_logps.device
        return {
            "loss": torch.tensor(0.0, device=device),
            "chosen_rewards": torch.empty(0, device=device),
            "rejected_rewards": torch.empty(0, device=device),
            "reward_margins": torch.empty(0, device=device),
            "accuracy": torch.tensor(0.0, device=device),
        }

    # Logit margin: log(pi_w / ref_w) - log(pi_l / ref_l)
    logits = pi_logratios - ref_logratios

    # Implicit reward margin
    reward_margins = chosen_rewards - rejected_rewards

    # Numerical protection against extreme logit margin overflow in mixed precision
    scaled_logits = torch.clamp(beta * logits, min=-50.0, max=50.0)

    # DPO Cross-Entropy Loss with optional label smoothing
    if label_smoothing > 0.0:
        losses = (
            -F.logsigmoid(scaled_logits) * (1.0 - label_smoothing)
            - F.logsigmoid(-scaled_logits) * label_smoothing
        )
    else:
        losses = -F.logsigmoid(scaled_logits)

    loss = losses.mean()
    accuracies = (chosen_rewards > rejected_rewards).float().mean()

    return {
        "loss": loss,
        "chosen_rewards": chosen_rewards,
        "rejected_rewards": rejected_rewards,
        "reward_margins": reward_margins,
        "accuracy": accuracies,
    }


def get_hand_checked_dpo_fixture() -> Dict[str, Any]:
    """
    Deterministic hand-checked fixture verifying DPO loss, masking, and log-probability calculation.

    Fixture Contract:
    - beta = 0.1
    - Step 0 Identical Policy Invariant:
      When policy logps == reference logps:
        logits = 0.0
        loss = -log(sigmoid(0.0)) = -log(0.5) = ln(2) = 0.69314718...
    - When policy strongly prefers chosen:
      policy_chosen_logp = -1.0, policy_rejected_logp = -5.0
      ref_chosen_logp = -3.0, ref_rejected_logp = -3.0
      margin = 0.1 * [(-1.0 - (-3.0)) - (-5.0 - (-3.0))] = 0.1 * [2.0 - (-2.0)] = 0.4
      loss = -log(sigmoid(0.4)) approx 0.513015
    """
    ln2 = math.log(2.0)

    # Identical policy test case
    pol_c = torch.tensor([-2.5, -4.0])
    pol_r = torch.tensor([-3.2, -5.1])
    ref_c = pol_c.clone()
    ref_r = pol_r.clone()

    res_identical = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)

    # Preferred policy test case
    pol_c_pref = torch.tensor([-1.0])
    pol_r_pref = torch.tensor([-5.0])
    ref_c_pref = torch.tensor([-3.0])
    ref_r_pref = torch.tensor([-3.0])
    res_preferred = dpo_loss(pol_c_pref, pol_r_pref, ref_c_pref, ref_r_pref, beta=0.1)
    # loss = -log(sigmoid(0.4))
    expected_pref_loss = -math.log(1.0 / (1.0 + math.exp(-0.4)))

    return {
        "expected_identical_loss": ln2,
        "actual_identical_loss": res_identical["loss"].item(),
        "diff_identical": abs(res_identical["loss"].item() - ln2),
        "expected_preferred_loss": expected_pref_loss,
        "actual_preferred_loss": res_preferred["loss"].item(),
        "diff_preferred": abs(res_preferred["loss"].item() - expected_pref_loss),
        "preferred_reward_margin": res_preferred["reward_margins"].item(),
        "pol_c": pol_c,
        "pol_r": pol_r,
        "ref_c": ref_c,
        "ref_r": ref_r,
    }
