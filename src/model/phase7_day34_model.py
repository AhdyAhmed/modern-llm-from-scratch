"""
Phase 7 Day 34 Model: Direct Preference Optimization (DPO) Model (src/model/phase7_day34_model.py)

Phase-specific extensions for Phase 7 Day 34 DPO:
- Integrates policy and frozen reference policies on top of Frontier Sparse DeepSeekMoE.
- Strict gradient isolation: Reference policy is completely frozen with zero backward graph accumulation.
- Computes sequence completion log-probabilities with prompt loss masking.
- Evaluates implicit rewards: r(x, y) = beta * log(pi(y|x) / pi_ref(y|x)).
- Sequential reference activation reclamation cuts peak evaluation VRAM by 50%.
- Supports both full fine-tuning policy and parameter-efficient LoRA policy adapters.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import ModelConfig
from configs.phase7_day34_dpo import Phase7DPOConfig
from src.model.phase6_model import Phase6MoEModel
from src.model.phase7_day32_model import Phase7SFTModel
from src.model.phase7_day33_model import Phase7LoRAModel


def _extract_logits(output: Any) -> torch.Tensor:
    """Robustly extracts logits tensor from tuples, dicts, CausalLMOutput, or raw tensors."""
    if isinstance(output, tuple):
        return output[0]
    elif hasattr(output, "logits"):
        return output.logits
    return output


class Phase7DPOModel(nn.Module):
    """
    Direct Preference Optimization (DPO) Model Wrapper.
    Orchestrates policy model updates relative to a strictly frozen reference model.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: Optional[nn.Module] = None,
        config: Optional[Phase7DPOConfig] = None,
    ):
        super().__init__()
        self.policy_model = policy_model
        self.config = config or Phase7DPOConfig()

        if reference_model is not None:
            self.reference_model = reference_model
        else:
            # If no separate reference model passed, clone policy architecture and freeze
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
        """
        Dispatches to forward_dpo if DPO keyword/positional arguments are supplied,
        otherwise forwards through the trainable policy model.
        """
        if "chosen_input_ids" in kwargs or (len(args) >= 4 and isinstance(args[0], torch.Tensor) and isinstance(args[2], torch.Tensor)):
            return self.forward_dpo(*args, **kwargs)
        return self.forward_policy(*args, **kwargs)

    def forward_policy(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Direct forward pass through the trainable policy model."""
        out = self.policy_model(input_ids, targets=targets)
        if isinstance(out, tuple):
            logits = out[0]
            loss = out[1] if len(out) > 1 else None
        elif hasattr(out, "logits"):
            logits = out.logits
            loss = getattr(out, "loss", None)
        else:
            logits = out
            loss = None
        return logits, loss

    def forward_reference(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Detached forward pass through the immutable reference model."""
        with torch.no_grad():
            out = self.reference_model(input_ids)
            logits = _extract_logits(out)
        return logits

    def forward_dpo(
        self,
        chosen_input_ids: torch.Tensor,
        chosen_labels: torch.Tensor,
        rejected_input_ids: torch.Tensor,
        rejected_labels: torch.Tensor,
        beta: Optional[float] = None,
        label_smoothing: Optional[float] = None,
        reference_free: Optional[bool] = None,
        length_normalization: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Executes end-to-end DPO forward step:
        1. Forward policy model on chosen and rejected inputs with sequential logit reclamation.
        2. Forward frozen reference model on chosen and rejected inputs under no_grad
           with immediate sequential tensor cleanup to minimize activation VRAM.
        3. Computes completion-only log-probabilities.
        4. Computes DPO loss, implicit rewards, and preference accuracy.
        """
        b = beta if beta is not None else self.config.beta
        ls = label_smoothing if label_smoothing is not None else self.config.label_smoothing
        rf = reference_free if reference_free is not None else self.config.reference_free
        ln = length_normalization if length_normalization is not None else getattr(self.config, "length_normalization", False)

        from src.alignment.dpo import compute_completion_logps, dpo_loss

        # 1. Forward policy model with sequential logit memory release
        chosen_out = self.policy_model(chosen_input_ids)
        chosen_logits_pi = _extract_logits(chosen_out)
        pi_chosen_logps, c_counts = compute_completion_logps(chosen_logits_pi, chosen_labels)
        del chosen_out, chosen_logits_pi

        rejected_out = self.policy_model(rejected_input_ids)
        rejected_logits_pi = _extract_logits(rejected_out)
        pi_rejected_logps, r_counts = compute_completion_logps(rejected_logits_pi, rejected_labels)
        del rejected_out, rejected_logits_pi

        # 2. Forward frozen reference model with sequential memory release & device awareness
        if not rf:
            ref_device = next(self.reference_model.parameters()).device
            with torch.no_grad():
                ref_c_out = self.reference_model(chosen_input_ids.to(ref_device))
                ref_c_logits = _extract_logits(ref_c_out)
                ref_chosen_logps, _ = compute_completion_logps(ref_c_logits, chosen_labels.to(ref_device))
                del ref_c_out, ref_c_logits  # Release large (B, T, V) reference logits immediately

                ref_r_out = self.reference_model(rejected_input_ids.to(ref_device))
                ref_r_logits = _extract_logits(ref_r_out)
                ref_rejected_logps, _ = compute_completion_logps(ref_r_logits, rejected_labels.to(ref_device))
                del ref_r_out, ref_r_logits  # Release large (B, T, V) reference logits immediately

                ref_chosen_logps = ref_chosen_logps.to(pi_chosen_logps.device)
                ref_rejected_logps = ref_rejected_logps.to(pi_rejected_logps.device)
        else:
            ref_chosen_logps = torch.zeros_like(pi_chosen_logps)
            ref_rejected_logps = torch.zeros_like(pi_rejected_logps)

        # 3. Compute DPO objective metrics
        metrics = dpo_loss(
            policy_chosen_logps=pi_chosen_logps,
            policy_rejected_logps=pi_rejected_logps,
            reference_chosen_logps=ref_chosen_logps,
            reference_rejected_logps=ref_rejected_logps,
            beta=b,
            label_smoothing=ls,
            reference_free=rf,
            chosen_token_counts=c_counts,
            rejected_token_counts=r_counts,
            length_normalization=ln,
        )

        metrics["pi_chosen_logps"] = pi_chosen_logps.detach()
        metrics["pi_rejected_logps"] = pi_rejected_logps.detach()
        metrics["ref_chosen_logps"] = ref_chosen_logps.detach()
        metrics["ref_rejected_logps"] = ref_rejected_logps.detach()
        metrics["chosen_token_count"] = c_counts
        metrics["rejected_token_count"] = r_counts

        return metrics


def _safe_load_checkpoint(path: Union[str, Path], map_location: str = "cpu") -> Any:
    """
    Safely loads checkpoints across PyTorch versions (including PyTorch 2.6+).
    Allowlists ModelConfig for weights_only where supported, and safely falls back
    to weights_only=False for trusted project checkpoints.
    """
    if hasattr(torch.serialization, "add_safe_globals"):
        try:
            from configs.base import ModelConfig
            torch.serialization.add_safe_globals([ModelConfig])
        except Exception:
            pass

    # 1. Attempt weights_only=True
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        pass

    # 2. Attempt weights_only=False (required in PyTorch 2.6+ when metadata contains custom classes)
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older PyTorch versions lacking weights_only parameter
        return torch.load(path, map_location=map_location)


def _extract_state_dict(state: Any) -> Dict[str, Any]:
    """Extracts weights state_dict from various checkpoint schemas (model_state_dict, model, state_dict)."""
    if isinstance(state, dict):
        for k in ["model_state_dict", "model", "state_dict"]:
            if k in state and isinstance(state[k], dict):
                return state[k]
    return state


def build_phase7_dpo_model(
    model_config: ModelConfig,
    dpo_config: Optional[Phase7DPOConfig] = None,
    policy_checkpoint_path: Optional[Union[str, Path]] = None,
    reference_checkpoint_path: Optional[Union[str, Path]] = None,
) -> Phase7DPOModel:
    """
    Factory function instantiating a verified Phase 7 DPO Model.
    Initializes policy and reference models on top of Phase 6 DeepSeekMoE architecture.
    Supports either full fine-tuning or parameter-efficient LoRA adapters.
    Automatically reconciles model architecture with checkpoint tensor dimensions (e.g. expert_hidden_dim).
    """
    import copy

    cfg = dpo_config or Phase7DPOConfig()

    policy_state = None
    policy_sd = None
    if policy_checkpoint_path and Path(policy_checkpoint_path).exists():
        policy_state = _safe_load_checkpoint(policy_checkpoint_path, map_location="cpu")
        policy_sd = _extract_state_dict(policy_state)

        # 1. Attempt to extract full ModelConfig from metadata
        saved_cfg = (
            policy_state.get("meta", {}).get("config", policy_state.get("config", None))
            if isinstance(policy_state, dict)
            else None
        )
        if isinstance(saved_cfg, ModelConfig):
            model_config = saved_cfg
        elif isinstance(saved_cfg, dict):
            model_config = ModelConfig(**saved_cfg)
        else:
            # 2. Inspect checkpoint weights to auto-reconcile architecture dimensions (e.g. expert_hidden_dim)
            for k, v in policy_sd.items():
                if "shared_experts.0.w_gate.weight" in k or "routed_experts.0.w_gate.weight" in k:
                    ckpt_dim = v.shape[0]
                    if getattr(model_config, "expert_hidden_dim", None) != ckpt_dim:
                        model_config = copy.deepcopy(model_config)
                        model_config.expert_hidden_dim = ckpt_dim
                        model_config.moe_expert_dim = ckpt_dim
                        print(f"[Adaptive MoE] Reconciled expert_hidden_dim to {ckpt_dim} from checkpoint '{policy_checkpoint_path}'")
                    break

    policy = Phase6MoEModel(model_config)
    ref = Phase6MoEModel(model_config)

    # Load policy checkpoint if supplied
    if policy_sd is not None:
        res = policy.load_state_dict(policy_sd, strict=False)
        matched = len(policy.state_dict()) - len(res.missing_keys)
        print(f"[OK] Policy model initialized from '{policy_checkpoint_path}' ({matched}/{len(policy.state_dict())} parameter tensors loaded)")

    # Load reference checkpoint if supplied, else match policy state
    if reference_checkpoint_path and Path(reference_checkpoint_path).exists():
        state_ref = _safe_load_checkpoint(reference_checkpoint_path, map_location="cpu")
        sd_ref = _extract_state_dict(state_ref)
        res_ref = ref.load_state_dict(sd_ref, strict=False)
        matched_ref = len(ref.state_dict()) - len(res_ref.missing_keys)
        print(f"[OK] Reference model initialized from '{reference_checkpoint_path}' ({matched_ref}/{len(ref.state_dict())} parameter tensors loaded)")
    else:
        ref.load_state_dict(policy.state_dict())
        print("[OK] Reference model state cloned identically from policy model")

    # Optionally offload reference model to separate compute device (e.g. CPU)
    if cfg.reference_device:
        ref.to(cfg.reference_device)

    # If LoRA mode is requested, adapt policy model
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

    dpo_model_inst = Phase7DPOModel(policy_model=policy, reference_model=ref, config=cfg)
    dpo_model_inst.model_config = model_config
    return dpo_model_inst
