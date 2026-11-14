"""
Phase 7 Day 35 Model: Group Relative Policy Optimization (GRPO) Model (src/model/phase7_day35_model.py)

Phase-specific extensions for Phase 7 Day 35 GRPO:
- Integrates trainable policy model with strictly frozen reference policy on top of Sparse DeepSeekMoE.
- Zero gradient backpropagation to reference weights: reference policy strictly remains in eval() mode.
- Autoregressive rollout sampling with temperature scaling, EOS early termination, and completion masking.
- Computes token log-probabilities under behavior policy (pi_old) and frozen reference policy (pi_ref).
- Supports both full fine-tuning policy and parameter-efficient LoRA policy adapters.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import ModelConfig
from configs.phase7_day35_grpo import Phase7GRPOConfig
from src.model.phase6_model import Phase6MoEModel


def _extract_logits(output: Any) -> torch.Tensor:
    """Robustly extracts logits tensor from tuples, dicts, CausalLMOutput, or raw tensors."""
    if isinstance(output, tuple):
        return output[0]
    elif hasattr(output, "logits"):
        return output.logits
    return output


def _safe_load_checkpoint(checkpoint_path: Union[str, Path], map_location: str = "cpu") -> Any:
    """Safely loads a checkpoint across PyTorch serialization formats."""
    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except Exception:
        return torch.load(checkpoint_path, map_location=map_location)


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    """Extracts parameter state dictionary from loaded checkpoint payload, stripping wrapper prefixes."""
    raw_sd = checkpoint
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            raw_sd = checkpoint["model"]
        elif "model_state_dict" in checkpoint:
            raw_sd = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            raw_sd = checkpoint["state_dict"]

    if not isinstance(raw_sd, dict):
        return raw_sd

    # Strip prefixes like 'policy_model.', 'model.', or 'module.'
    clean_sd = {}
    for k, v in raw_sd.items():
        clean_k = k
        for pfx in ("policy_model.", "model.", "module."):
            if clean_k.startswith(pfx):
                clean_k = clean_k[len(pfx):]
        clean_sd[clean_k] = v
    return clean_sd


class Phase7GRPOModel(nn.Module):
    """
    Group Relative Policy Optimization (GRPO) Model Wrapper.
    Orchestrates policy model updates relative to a strictly frozen reference model
    and provides rollout generation.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: Optional[nn.Module] = None,
        config: Optional[Phase7GRPOConfig] = None,
    ):
        super().__init__()
        self.policy_model = policy_model
        self.config = config or Phase7GRPOConfig()

        if reference_model is not None:
            self.reference_model = reference_model
        else:
            import copy
            self.reference_model = copy.deepcopy(policy_model)

        # Freeze reference model completely
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

    def to(self, *args, **kwargs):
        """Moves policy model to device while preserving reference_device if configured."""
        self.policy_model.to(*args, **kwargs)
        if getattr(self.config, "reference_device", None) is not None:
            self.reference_model.to(self.config.reference_device)
        else:
            self.reference_model.to(*args, **kwargs)
        return self

    def train(self, mode: bool = True):
        """Enforces that reference policy strictly remains in eval mode at all times."""
        super().train(mode)
        self.reference_model.eval()
        return self

    def forward(self, *args, **kwargs):
        """Forwards directly through the trainable policy model."""
        return self.policy_model(*args, **kwargs)

    @torch.no_grad()
    def forward_reference(self, *args, **kwargs):
        """Forwards through the frozen reference model under torch.no_grad(), aligning devices if offloaded."""
        ref_device = next(self.reference_model.parameters()).device
        target_device = next(self.policy_model.parameters()).device

        if ref_device != target_device:
            ref_args = [a.to(ref_device) if isinstance(a, torch.Tensor) else a for a in args]
            ref_kwargs = {k: (v.to(ref_device) if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
            out = self.reference_model(*ref_args, **ref_kwargs)
            if isinstance(out, tuple):
                return tuple(t.to(target_device) if isinstance(t, torch.Tensor) else t for t in out)
            elif isinstance(out, torch.Tensor):
                return out.to(target_device)
            return out
        return self.reference_model(*args, **kwargs)

    @torch.no_grad()
    def generate_rollouts(
        self,
        prompt_ids: Union[torch.Tensor, List[torch.Tensor]],
        num_samples_per_prompt: int = 4,
        max_new_tokens: int = 128,
        min_new_tokens: int = 0,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: int = 50256,
        pad_token_id: int = 50256,
    ) -> Dict[str, torch.Tensor]:
        """
        Samples G rollouts per prompt using the current behavior policy.
        Returns generated tokens, completion masks, and behavior token logps (all detached).

        Args:
            prompt_ids: Tensor of shape (B, P) or List of 1D tensors for unpadded prompt batches.
            num_samples_per_prompt: Number of rollouts G per prompt.
            max_new_tokens: Maximum tokens to generate per completion.
            temperature: Sampling temperature (1.0 default).
            top_k: Optional top-k filter for sampling.
            top_p: Optional top-p nucleus sampling threshold.
            eos_token_id: End of sequence token id.
            pad_token_id: Padding token id.

        Returns:
            Dict containing:
                - 'sequences': Tensor of shape (B * G, S) with prompt + completion tokens.
                - 'completion_mask': Tensor of shape (B * G, S) masking non-completion tokens.
                - 'shift_mask': Tensor of shape (B * G, S - 1) indicating active prediction tokens.
                - 'old_token_logps': Tensor of shape (B * G, S - 1) with behavior token logps.
        """
        prev_mode = self.policy_model.training
        self.policy_model.eval()

        # Guard pad and eos against tiny testing vocabulary sizes
        vocab_size = getattr(getattr(self.policy_model, "config", None), "vocab_size", None)
        if vocab_size is not None:
            if pad_token_id >= vocab_size:
                pad_token_id = 0
            if eos_token_id >= vocab_size:
                eos_token_id = 0

        # Handle list of unpadded prompts by recursive generation and right-padding
        if isinstance(prompt_ids, (list, tuple)):
            if len(prompt_ids) == 0:
                dev = next(self.policy_model.parameters()).device
                return {
                    "sequences": torch.empty((0, 0), dtype=torch.long, device=dev),
                    "completion_mask": torch.empty((0, 0), dtype=torch.bool, device=dev),
                    "shift_mask": torch.empty((0, 0), dtype=torch.bool, device=dev),
                    "old_token_logps": torch.empty((0, 0), dtype=torch.float32, device=dev),
                }

            model_device = next(self.policy_model.parameters()).device
            sub_results = []
            for p in prompt_ids:
                p_tensor = (p if isinstance(p, torch.Tensor) else torch.tensor(p, dtype=torch.long)).to(model_device)
                if p_tensor.dim() == 1:
                    p_tensor = p_tensor.unsqueeze(0)
                sub_res = self.generate_rollouts(
                    prompt_ids=p_tensor,
                    num_samples_per_prompt=num_samples_per_prompt,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                )
                sub_results.append(sub_res)

            # Recombine across prompts with right-padding
            max_s = max(r["sequences"].size(1) for r in sub_results)
            total_n = sum(r["sequences"].size(0) for r in sub_results)
            dev = sub_results[0]["sequences"].device

            padded_seqs = torch.full((total_n, max_s), pad_token_id, dtype=torch.long, device=dev)
            padded_comp_mask = torch.zeros((total_n, max_s), dtype=torch.bool, device=dev)
            padded_shift_mask = torch.zeros((total_n, max_s - 1), dtype=torch.bool, device=dev)
            padded_old_logps = torch.zeros((total_n, max_s - 1), dtype=torch.float32, device=dev)

            curr_row = 0
            for r in sub_results:
                r_n, r_s = r["sequences"].shape
                padded_seqs[curr_row : curr_row + r_n, :r_s] = r["sequences"]
                padded_comp_mask[curr_row : curr_row + r_n, :r_s] = r["completion_mask"]
                if r_s > 1:
                    padded_shift_mask[curr_row : curr_row + r_n, :r_s - 1] = r["shift_mask"]
                    padded_old_logps[curr_row : curr_row + r_n, :r_s - 1] = r["old_token_logps"]
                curr_row += r_n

            self.policy_model.train(prev_mode)
            return {
                "sequences": padded_seqs.detach(),
                "completion_mask": padded_comp_mask.detach(),
                "shift_mask": padded_shift_mask.detach(),
                "old_token_logps": padded_old_logps.detach(),
            }

        model_device = next(self.policy_model.parameters()).device
        if prompt_ids.device != model_device:
            prompt_ids = prompt_ids.to(model_device)
        device = model_device

        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        B, P = prompt_ids.shape
        G = num_samples_per_prompt
        N = B * G

        # Determine context length limit to prevent position overflow
        max_block_size = (
            getattr(getattr(self.policy_model, "config", None), "block_size", None)
            or getattr(getattr(self, "model_config", None), "block_size", None)
            or 512
        )

        # Repeat prompts G times: (B * G, P)
        curr_tokens = prompt_ids.repeat_interleave(G, dim=0).clone()
        active_mask = torch.ones(N, dtype=torch.bool, device=device)
        completion_mask = torch.zeros(N, P, dtype=torch.bool, device=device)

        # Autoregressive generation loop
        for step in range(max_new_tokens):
            if curr_tokens.size(1) >= max_block_size:
                break

            logits = _extract_logits(self.policy_model(curr_tokens))
            next_token_logits = logits[:, -1, :].clone()  # (N, V)

            # Suppress premature EOS termination during initial generation steps
            if step < min_new_tokens:
                next_token_logits[:, eos_token_id] = -float("inf")
                if pad_token_id != eos_token_id:
                    next_token_logits[:, pad_token_id] = -float("inf")

            if temperature <= 1e-4:
                next_tokens = next_token_logits.argmax(dim=-1, keepdim=True)
            else:
                scaled_logits = (next_token_logits / temperature).float()

                if top_k is not None and top_k > 0:
                    k_val = min(top_k, scaled_logits.size(-1))
                    topk_threshold = torch.topk(scaled_logits, k_val, dim=-1).values[:, [-1]]
                    scaled_logits = torch.where(scaled_logits < topk_threshold, -float("inf"), scaled_logits)

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits.float(), dim=-1), dim=-1)
                    sorted_mask = cum_probs > top_p
                    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                    sorted_mask[..., 0] = False
                    mask_indices = torch.zeros_like(scaled_logits, dtype=torch.bool).scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
                    scaled_logits = torch.where(mask_indices, -float("inf"), scaled_logits)

                probs = F.softmax(scaled_logits.float(), dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                prob_sums = probs.sum(dim=-1, keepdim=True)
                # Fallback to uniform if degenerate
                degenerate = prob_sums.squeeze(-1) <= 1e-8
                if degenerate.any():
                    probs[degenerate] = 1.0 / probs.size(-1)
                    prob_sums = probs.sum(dim=-1, keepdim=True)
                probs = probs / prob_sums
                next_tokens = torch.multinomial(probs, num_samples=1)

            # Inactive sequences emit pad_token_id
            next_tokens = torch.where(
                active_mask.unsqueeze(-1),
                next_tokens,
                torch.full_like(next_tokens, pad_token_id),
            )

            # Record mask: active tokens are part of the completion
            step_mask = active_mask.unsqueeze(-1)
            completion_mask = torch.cat([completion_mask, step_mask], dim=1)

            # Append generated token
            curr_tokens = torch.cat([curr_tokens, next_tokens], dim=1)

            # Sequences that produced eos_token_id become inactive for subsequent steps
            hit_eos = (next_tokens.squeeze(-1) == eos_token_id) if step >= min_new_tokens else torch.zeros_like(active_mask)
            active_mask = active_mask & (~hit_eos)

            if not active_mask.any():
                break

        # Compute behavior policy log-probabilities across full generated sequences
        from src.alignment.grpo import compute_token_logps
        full_logits = _extract_logits(self.policy_model(curr_tokens))
        old_token_logps, shift_mask = compute_token_logps(
            logits=full_logits,
            input_ids=curr_tokens,
            completion_mask=completion_mask,
        )

        # Restore previous training mode
        self.policy_model.train(prev_mode)

        return {
            "sequences": curr_tokens.detach(),
            "completion_mask": completion_mask.detach(),
            "shift_mask": shift_mask.detach(),
            "old_token_logps": old_token_logps.detach(),
        }


def build_phase7_grpo_model(
    model_config: ModelConfig,
    grpo_config: Optional[Phase7GRPOConfig] = None,
    policy_checkpoint_path: Optional[Union[str, Path]] = None,
    reference_checkpoint_path: Optional[Union[str, Path]] = None,
) -> Phase7GRPOModel:
    """
    Factory function instantiating a verified Phase 7 GRPO Model.
    Initializes policy and reference models on top of Phase 6 DeepSeekMoE architecture.
    """
    import copy

    cfg = grpo_config or Phase7GRPOConfig()

    policy_state = None
    policy_sd = None
    if policy_checkpoint_path and Path(policy_checkpoint_path).exists():
        policy_state = _safe_load_checkpoint(policy_checkpoint_path, map_location="cpu")
        policy_sd = _extract_state_dict(policy_state)

        saved_cfg = (
            policy_state.get("meta", {}).get("config", policy_state.get("config", None))
            if isinstance(policy_state, dict)
            else None
        )
        if isinstance(saved_cfg, ModelConfig):
            model_config = copy.deepcopy(saved_cfg)
        elif isinstance(saved_cfg, dict):
            import inspect
            valid_keys = {p for p in inspect.signature(ModelConfig).parameters.keys()}
            filtered = {k: v for k, v in saved_cfg.items() if k in valid_keys}
            model_config = ModelConfig(**filtered)

        # Unconditionally verify expert intermediate dimensions against actual checkpoint weights
        if policy_sd is not None:
            for k, v in policy_sd.items():
                if "shared_experts.0.w_gate.weight" in k or "routed_experts.0.w_gate.weight" in k:
                    ckpt_dim = v.shape[0]
                    if getattr(model_config, "expert_hidden_dim", None) != ckpt_dim:
                        model_config = copy.deepcopy(model_config)
                        model_config.expert_hidden_dim = ckpt_dim
                        model_config.moe_expert_dim = ckpt_dim
                    break

    policy = Phase6MoEModel(model_config)
    ref = Phase6MoEModel(model_config)

    # Load policy checkpoint if supplied
    if policy_sd is not None:
        policy.load_state_dict(policy_sd, strict=False)

    # Load reference checkpoint if supplied, else clone policy state
    if reference_checkpoint_path and Path(reference_checkpoint_path).exists():
        state_ref = _safe_load_checkpoint(reference_checkpoint_path, map_location="cpu")
        sd_ref = _extract_state_dict(state_ref)
        ref.load_state_dict(sd_ref, strict=False)
    else:
        ref.load_state_dict(policy.state_dict())

    # Reference offloading
    if cfg.reference_device:
        ref.to(cfg.reference_device)

    # LoRA adaptation if requested
    if cfg.use_lora:
        from configs.phase7_day33_lora import Phase7LoRAConfig
        from src.alignment.lora import apply_lora_to_model
        lora_cfg = Phase7LoRAConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
        )
        policy, _ = apply_lora_to_model(policy, lora_cfg)

    grpo_model = Phase7GRPOModel(policy_model=policy, reference_model=ref, config=cfg)
    grpo_model.model_config = model_config
    return grpo_model
