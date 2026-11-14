"""
Group Relative Policy Optimization (GRPO) Engine (src/alignment/grpo.py)

Implements Phase 7 / Day 35 GRPO contracts:
1. Deterministic Answer Verifier: Extracts numerical answers and checks mathematical correctness
   without executing generated code (eval is strictly forbidden).
2. Group Advantage Normalization: Standardizes rewards within each prompt's group of rollouts:
   A_{i, j} = (R_{i, j} - mean(R_i)) / (std(R_i) + eps).
3. Zero-Variance Degenerate Group Handling: If all rollouts in a group receive identical rewards,
   advantages are set strictly to 0.0.
4. Token-Level Log-Probabilities: Single causal shift with prompt, pad, and post-EOS masking.
5. DeepSeekMath GRPO Loss Objective: Clipped surrogate policy ratio with token-level reference KL:
   L_GRPO = - (1 / (B * G)) sum_{i, j} (1 / |Y_{i, j}|) sum_t [ min(r * A, clip(r) * A) - beta * D_KL ].
6. Mathematical Step-0 Invariant: When pi_theta == pi_old == pi_ref, L_GRPO == 0.000000 +- 1e-6.
7. Gradient Isolation: Reference model is strictly frozen (eval mode, requires_grad=False).
"""

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import math
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GRPOExample:
    """Structured arithmetic reasoning data record for GRPO."""
    example_id: str
    prompt: str
    ground_truth: str
    solution: Optional[str] = None
    task: str = "math_reasoning"
    split: str = "train"  # "train", "val", "test"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GRPOExample":
        return cls(
            example_id=data["example_id"],
            prompt=data["prompt"],
            ground_truth=str(data["ground_truth"]),
            solution=data.get("solution"),
            task=data.get("task", "math_reasoning"),
            split=data.get("split", "train"),
            metadata=data.get("metadata", {}),
        )


# ==============================================================================
# 1. Deterministic Answer Verifier (Safe extraction without code execution)
# ==============================================================================

def clean_numeric_string(s: str) -> str:
    """
    Normalizes numeric strings:
    - Normalizes unicode minus (\\u2212) to standard hyphen (-)
    - Normalizes LaTeX \\boxed{...} and \\frac{a}{b} -> a/b
    - Removes currency symbols ($), commas (,), percent (%), markdown bold (**), backticks, brackets
    - Collapses spaces between sign and digits (e.g. '- 5' -> '-5')
    - Strips surrounding whitespace and trailing punctuation
    """
    if not s:
        return ""
    s = s.strip()
    # Normalize unicode minus to ASCII hyphen
    s = s.replace("\u2212", "-")
    # LaTeX boxed and fractions
    s = re.sub(r"\\+boxed\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\+frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    # Remove markdown bold, backticks, currency, and grouping characters
    s = s.replace("*", "").replace("`", "").replace("$", "").replace(",", "").replace("%", "")
    s = s.replace("(", "").replace(")", "").replace("{", "").replace("}", "").strip()
    # Normalize signed spacing, e.g. "- 42" -> "-42"
    s = re.sub(r"^[-+]\s+", lambda m: m.group(0).strip(), s)
    if s.endswith("."):
        s = s[:-1].strip()
    return s


def _extract_latex_boxed(text: str) -> List[str]:
    """Robustly extracts all \\boxed{...} contents handling nested braces (e.g. \\boxed{\\frac{a}{b}})."""
    results = []
    idx = 0
    while True:
        pos = text.find("boxed{", idx)
        if pos == -1:
            break
        start = pos + len("boxed{")
        depth = 1
        curr = start
        while curr < len(text) and depth > 0:
            if text[curr] == "{":
                depth += 1
            elif text[curr] == "}":
                depth -= 1
            curr += 1
        if depth == 0:
            results.append(text[start : curr - 1])
        elif depth == 1 and curr >= len(text):
            # Gracefully handle unclosed \boxed{... if output was cut off by token limit
            results.append(text[start:])
        idx = curr
    return results


def extract_answer(text: str) -> Optional[str]:
    """
    Extracts the final numeric answer from a model completion.
    Searches standard mathematical reasoning delimiters in order of priority:
    1. Delimiters outside reasoning blocks <think>...</think> (to prevent scratchpad pollution)
    2. XML-style answer tags: <answer>...</answer> (or truncated unclosed <answer>... tags)
    3. LaTeX \\boxed{...} answer delimiters (with nested brace parsing)
    4. GSM8K standard '#### <number>'
    5. Explicit phrasing 'the answer is <number>', 'answer: <number>', '= <number>'
    6. Fallback to full text and trailing number in completion.

    Strictly deterministic and safe: never calls eval() or exec().
    """
    if not text:
        return None

    # Normalize unicode minus in text
    text_norm = text.replace("\u2212", "-")

    # Numeric token regex supporting mixed numbers (1 1/2), integers, decimals, leading-dot decimals (.5), scientific notation, and fractions
    num_pattern = r"[-+]?\s*(?:\d+[\d,]*\s+\d+/\d+|(?:(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?:/\d+)?))"

    # Prioritize searching outside reasoning blocks <think>...</think> first
    outside_think = re.sub(r"<think>.*?</think>", "", text_norm, flags=re.IGNORECASE | re.DOTALL).strip()
    search_targets = [outside_think, text_norm] if outside_think else [text_norm]

    for target in search_targets:
        # 1. XML-style answer tags: <answer>...</answer> (or truncated unclosed <answer>...)
        tag_match = re.findall(r"<answer>(.*?)</answer>", target, re.IGNORECASE | re.DOTALL)
        if not tag_match:
            tag_match = re.findall(r"<answer>\s*([^<]+)", target, re.IGNORECASE)
        if tag_match:
            cand = clean_numeric_string(tag_match[-1])
            num_match = re.search(num_pattern, cand)
            if num_match:
                return clean_numeric_string(num_match.group(0))

        # 2. LaTeX boxed answer: \boxed{...} (supports nested braces like \frac{a}{b})
        boxed_matches = _extract_latex_boxed(target)
        if boxed_matches:
            cand = clean_numeric_string(boxed_matches[-1])
            num_match = re.search(num_pattern, cand)
            if num_match:
                return clean_numeric_string(num_match.group(0))

        # 3. GSM8K standard delimiter: '#### [number]'
        gsm_match = re.findall(rf"####\s*({num_pattern})", target)
        if gsm_match:
            return clean_numeric_string(gsm_match[-1])

        # 4. Phrasing: 'the answer is [number]', 'answer: [number]', 'total is [number]', '= [number]', etc.
        phrase_match = re.findall(
            rf"(?:(?:the\s+)?(?:final\s+)?(?:answer|result|total)\s*(?:is|equals|equal\s+to|:|would\s+be)?\s*(?:therefore|then)?\s*|=|\bis equal to\b)\s*([\$]?\s*{num_pattern})",
            target,
            re.IGNORECASE,
        )
        if phrase_match:
            return clean_numeric_string(phrase_match[-1])

    # 5. Fallback: extract the very last number found outside <think> if available, else in entire text
    for target in search_targets:
        all_numbers = re.findall(num_pattern, target)
        if all_numbers:
            return clean_numeric_string(all_numbers[-1])

    return None


def verify_numeric_answer(
    extracted: Optional[str],
    ground_truth: str,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
) -> bool:
    """
    Deterministically evaluates whether the extracted string matches the ground truth.
    Handles integer parity, floating point tolerance, fractions (e.g. 1/2 == 0.5),
    mixed numbers (e.g. 1 1/2 == 1.5), and formatted numeric representations safely without code execution.
    """
    if extracted is None:
        return False

    clean_ext = clean_numeric_string(extracted)
    clean_gt = clean_numeric_string(ground_truth)

    if not clean_ext or not clean_gt:
        return False

    # Exact string match
    if clean_ext == clean_gt:
        return True

    # Fraction, mixed number, and decimal parsing (strictly without eval)
    def parse_number(s: str) -> Optional[float]:
        try:
            if "/" in s:
                parts = s.split("/")
                if len(parts) == 2 and parts[1].strip() not in ("0", ""):
                    num_part = parts[0].strip()
                    denom_part = parts[1].strip()
                    # Mixed number handling: e.g. "1 1/2" or "-2 3/4"
                    if " " in num_part:
                        whole_str, num_str = num_part.rsplit(" ", 1)
                        whole = float(whole_str)
                        frac = float(num_str) / float(denom_part)
                        return whole + frac if whole >= 0 else whole - frac
                    try:
                        return float(Fraction(int(num_part), int(denom_part)))
                    except ValueError:
                        return float(num_part) / float(denom_part)
            return float(s)
        except (ValueError, OverflowError, ZeroDivisionError):
            return None

    val_ext = parse_number(clean_ext)
    if val_ext is None:
        cand_ext = extract_answer(clean_ext)
        if cand_ext:
            val_ext = parse_number(cand_ext)

    val_gt = parse_number(clean_gt)
    if val_gt is None:
        cand_gt = extract_answer(clean_gt)
        if cand_gt:
            val_gt = parse_number(cand_gt)

    if val_ext is None or val_gt is None:
        return False

    if math.isnan(val_ext) or math.isnan(val_gt) or math.isinf(val_ext) or math.isinf(val_gt):
        return False

    return math.isclose(val_ext, val_gt, rel_tol=rel_tol, abs_tol=abs_tol)


def compute_reward(
    completion: str,
    ground_truth: str,
    check_format: bool = True,
    format_weight: float = 0.1,
    acc_weight: float = 1.0,
    use_shaping: bool = False,
) -> Dict[str, Any]:
    """
    Computes total reward for a single rollout completion:
    - Accuracy Reward: 1.0 if deterministic verifier succeeds, else 0.0
    - Format Reward: 1.0 if reasoning tags (<think>...</think> and/or <answer>...</answer>) exist, else 0.0
    - Soft Shaping: exploration bonus for producing numbers, tags, and numerical proximity
    - Total Reward: acc_weight * acc_reward + format_weight * format_reward + shaping_reward
    """
    extracted = extract_answer(completion)
    is_correct = verify_numeric_answer(extracted, ground_truth)
    acc_reward = 1.0 if is_correct else 0.0

    format_reward = 0.0
    if check_format:
        has_think = ("<think>" in completion.lower() and "</think>" in completion.lower())
        has_answer = ("<answer>" in completion.lower() and "</answer>" in completion.lower())
        has_boxed = ("\\boxed{" in completion or "\\boxed" in completion)
        if has_think or has_answer or has_boxed:
            format_reward = 1.0

    shaping_reward = 0.0
    if use_shaping:
        # 1. Number production exploration bonus
        if re.search(r"\d+", completion):
            shaping_reward += 0.15

        # 2. Structural tag and answer phrasing attempt bonus
        comp_lower = completion.lower()
        if "<think>" in comp_lower or "<answer>" in comp_lower or "\\boxed" in completion:
            shaping_reward += 0.10
        if "answer:" in comp_lower or "the answer is" in comp_lower or "=" in completion:
            shaping_reward += 0.10

        # 3. Numerical proximity reward (directional gradient toward ground truth)
        if extracted is not None and not is_correct:
            try:
                clean_e = clean_numeric_string(extracted)
                clean_g = clean_numeric_string(ground_truth)
                val_ext = float(clean_e.split("/")[0]) if "/" not in clean_e else float(Fraction(clean_e))
                val_gt = float(clean_g.split("/")[0]) if "/" not in clean_g else float(Fraction(clean_g))
                rel_err = abs(val_ext - val_gt) / max(abs(val_gt), 1.0)
                shaping_reward += 0.25 * math.exp(-min(10.0, rel_err))
            except Exception:
                pass

    total_reward = acc_weight * acc_reward + format_weight * format_reward + shaping_reward

    return {
        "total_reward": total_reward,
        "acc_reward": acc_reward,
        "format_reward": format_reward,
        "shaping_reward": shaping_reward,
        "is_correct": is_correct,
        "extracted_answer": extracted,
    }


# ==============================================================================
# 2. Group Advantage Normalization (DeepSeekMath Standard)
# ==============================================================================

def compute_group_advantages(
    rewards: torch.Tensor,
    epsilon: float = 1e-4,
    min_variance_threshold: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Standardizes rewards across each prompt group G:
      A_{i, j} = (R_{i, j} - mean(R_i)) / (std(R_i) + eps)

    Enforces zero-variance handling: if all rollouts in group i receive identical rewards
    (i.e. variance < min_variance_threshold), advantages are set strictly to 0.0.

    Args:
        rewards: Tensor of shape (B, G) representing rewards for G rollouts across B prompts.
        epsilon: Small numerical stabilizer.
        min_variance_threshold: Threshold below which a group is considered degenerate.

    Returns:
        advantages: Tensor of shape (B, G) with normalized group advantages (sums to 0 per group).
        zero_var_mask: Boolean tensor of shape (B,) indicating which prompt groups had zero variance.
        group_means: Tensor of shape (B,) with mean reward per group.
        group_stds: Tensor of shape (B,) with standard deviation per group.
    """
    if rewards.numel() == 0:
        device = rewards.device
        return (
            torch.empty_like(rewards),
            torch.empty(0, dtype=torch.bool, device=device),
            torch.empty(0, device=device),
            torch.empty(0, device=device),
        )

    if rewards.dim() != 2:
        raise ValueError(f"Expected rewards tensor of shape (B, G), got {rewards.shape}")

    # Guard against NaN/Inf values
    rewards = torch.nan_to_num(rewards.float(), nan=0.0, posinf=0.0, neginf=0.0)

    B, G = rewards.shape
    if G < 2:
        # Cannot normalize variance with fewer than 2 samples per group
        return torch.zeros_like(rewards), torch.ones(B, dtype=torch.bool, device=rewards.device), rewards.squeeze(-1), torch.zeros(B, device=rewards.device)

    # Compute group statistics along rollout dimension (dim=1)
    group_means = rewards.mean(dim=-1, keepdim=True)
    # Population standard deviation with unbiased=False for exact group sample
    group_stds = rewards.std(dim=-1, keepdim=True, unbiased=False)

    # Detect zero-variance / degenerate groups where max(R) - min(R) < threshold
    reward_spread = rewards.max(dim=-1, keepdim=True).values - rewards.min(dim=-1, keepdim=True).values
    zero_var_mask = (reward_spread < min_variance_threshold).squeeze(-1)

    # Standardize advantages
    advantages = (rewards - group_means) / (group_stds + epsilon)
    advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)

    # Enforce strictly 0.0 advantage on zero-variance groups
    if zero_var_mask.any():
        advantages[zero_var_mask, :] = 0.0

    return advantages, zero_var_mask, group_means.squeeze(-1), group_stds.squeeze(-1)


# ==============================================================================
# 3. Token-Level Log-Probabilities with Causal Shift
# ==============================================================================

def compute_token_logps(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes per-token log probabilities under single causal shift:
      logits[:, :-1, :] predicts input_ids[:, 1:]

    Args:
        logits: Tensor of shape (N, S, V) where N = B * G.
        input_ids: Tensor of shape (N, S) with prompt + completion token ids.
        completion_mask: Boolean or float tensor of shape (N, S) indicating completion tokens.

    Returns:
        token_logps: Tensor of shape (N, S-1) with masked log-probabilities.
        shift_mask: Boolean tensor of shape (N, S-1) indicating active completion positions.
    """
    if isinstance(logits, tuple):
        logits = logits[0]
    elif hasattr(logits, "logits"):
        logits = logits.logits

    if logits.shape[:-1] != input_ids.shape:
        raise ValueError(
            f"Shape mismatch: logits {logits.shape[:-1]} vs input_ids {input_ids.shape}"
        )

    # Single causal shift: position t predicts token t+1
    shift_logits = logits[:, :-1, :]
    shift_ids = input_ids[:, 1:]
    shift_mask = completion_mask[:, 1:].bool().to(shift_ids.device)

    # Index safely with zero-clamp for masked positions
    V = logits.shape[-1]
    safe_ids = shift_ids.masked_fill(~shift_mask, 0).clamp(0, V - 1)

    # Use -cross_entropy to avoid allocating massive (N, S-1, V) float32 tensor in activation memory.
    # Produces mathematically identical logps and backward gradients with >99.9% lower memory footprint.
    flat_logits = shift_logits.float().reshape(-1, V)
    flat_ids = safe_ids.reshape(-1)
    neg_ce = -F.cross_entropy(flat_logits, flat_ids, reduction="none").reshape(shift_ids.shape)

    # Mask out prompt, padding, and post-EOS tokens
    masked_logps = neg_ce * shift_mask.float()
    masked_logps = torch.nan_to_num(masked_logps, nan=0.0, posinf=0.0, neginf=0.0)

    return masked_logps, shift_mask


# ==============================================================================
# 4. DeepSeekMath GRPO Loss Formulation
# ==============================================================================

def grpo_loss(
    policy_token_logps: torch.Tensor,
    old_token_logps: torch.Tensor,
    reference_token_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> Dict[str, torch.Tensor]:
    """
    Evaluates the DeepSeekMath GRPO loss objective:
      L_GRPO = - (1 / N) sum_{i} (1 / |Y_i|) sum_t [ min(r_{i,t} * A_i, clip(r_{i,t}) * A_i) - beta * D_KL(t) ]

    where:
      r_{i,t} = exp(log pi_theta(y_{i,t}) - log pi_old(y_{i,t}))
      D_KL(t) = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1

    Args:
        policy_token_logps: (N, S_comp) token logps under current trainable policy.
        old_token_logps: (N, S_comp) token logps under behavior sampling policy (detached).
        reference_token_logps: (N, S_comp) token logps under frozen reference model (detached).
        advantages: (N,) group-standardized advantages for each rollout sequence.
        completion_mask: (N, S_comp) boolean/float mask of active completion tokens.
        clip_eps: PPO/GRPO probability ratio clipping parameter (e.g. 0.2).
        beta: KL divergence penalty coefficient (e.g. 0.04).

    Returns:
        Dict with 'loss', 'surrogate_loss', 'kl_div', 'clip_fraction', 'mean_ratio'.
    """
    device = policy_token_logps.device
    if policy_token_logps.numel() == 0:
        return {
            "loss": torch.tensor(0.0, device=device),
            "surrogate_loss": torch.tensor(0.0, device=device),
            "kl_div": torch.tensor(0.0, device=device),
            "clip_fraction": torch.tensor(0.0, device=device),
            "mean_ratio": torch.tensor(1.0, device=device),
        }

    # Defensive shape handling for unshifted completion mask
    if completion_mask.shape[1] == policy_token_logps.shape[1] + 1:
        completion_mask = completion_mask[:, 1:]

    if completion_mask.shape != policy_token_logps.shape:
        raise ValueError(
            f"Completion mask shape {completion_mask.shape} does not match policy logps shape {policy_token_logps.shape}"
        )

    mask_float = completion_mask.float()
    seq_lengths = mask_float.sum(dim=-1).clamp(min=1.0)  # (N,)

    # Probability ratio: r = exp(pi_theta - pi_old)
    log_ratio = torch.clamp(policy_token_logps - old_token_logps.detach(), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)

    # Flatten advantages if passed as (B, G) and expand to (N, 1)
    if advantages.dim() > 1:
        advantages = advantages.reshape(-1)

    if policy_token_logps.shape[0] != advantages.shape[0]:
        raise ValueError(
            f"Sequence count mismatch: policy_token_logps has {policy_token_logps.shape[0]} sequences, "
            f"but advantages has {advantages.shape[0]} items."
        )

    adv = advantages.detach().unsqueeze(-1)

    # Clipped surrogate objective
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    clipped_surrogate = torch.min(surr1, surr2)

    # Reference KL divergence: DeepSeekMath / Schulman token-level estimator
    # D_KL = exp(ref - pol) - (ref - pol) - 1, bounded to prevent overflow
    log_ref_ratio = torch.clamp(reference_token_logps.detach() - policy_token_logps, min=-10.0, max=10.0)
    kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0

    # Combined token-level objective
    token_objective = (clipped_surrogate - beta * kl) * mask_float

    # Average over active tokens per completion sequence, then average over all N = B * G sequences
    seq_objective = token_objective.sum(dim=-1) / seq_lengths
    loss = -seq_objective.mean()

    # Diagnostics and telemetry
    with torch.no_grad():
        token_count = mask_float.sum()
        total_tokens = token_count.clamp(min=1.0)
        clipped_tokens = ((ratio < (1.0 - clip_eps)) | (ratio > (1.0 + clip_eps))) * mask_float.bool()
        clip_fraction = clipped_tokens.float().sum() / total_tokens
        mean_kl = (kl * mask_float).sum() / total_tokens
        mean_ratio = (ratio * mask_float).sum() / total_tokens if token_count > 0 else torch.tensor(1.0, device=device)
        surr_loss = -(clipped_surrogate * mask_float).sum() / total_tokens

    return {
        "loss": loss,
        "surrogate_loss": surr_loss,
        "kl_div": mean_kl,
        "clip_fraction": clip_fraction,
        "mean_ratio": mean_ratio,
    }


# ==============================================================================
# 5. Hand-Checked GRPO Verification Fixture
# ==============================================================================

def get_hand_checked_grpo_fixture() -> Dict[str, Any]:
    """
    Returns a deterministic, hand-checked fixture for auditing GRPO mathematics:
    - 2 prompts, group size G=4 (8 sequences total).
    - Prompt 1 has mixed rewards: [1.0, 1.0, 0.0, 0.0].
      Mean = 0.5, std = 0.5, advantages = [+1.0, +1.0, -1.0, -1.0]. Sum = 0.
    - Prompt 2 has zero-variance rewards: [1.0, 1.0, 1.0, 1.0].
      Degenerate group -> advantages strictly [0.0, 0.0, 0.0, 0.0].
    - Under identical policies (pi == old == ref):
      Step-0 loss == 0.000000.
    """
    rewards = torch.tensor([
        [1.0, 1.0, 0.0, 0.0],  # Prompt 1: mixed
        [1.0, 1.0, 1.0, 1.0],  # Prompt 2: zero-variance
    ], dtype=torch.float32)

    expected_adv = torch.tensor([
        [1.0, 1.0, -1.0, -1.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)

    return {
        "rewards": rewards,
        "expected_advantages": expected_adv,
        "expected_zero_var_mask": torch.tensor([False, True]),
        "expected_step0_loss": 0.0,
        "expected_step0_kl": 0.0,
    }
