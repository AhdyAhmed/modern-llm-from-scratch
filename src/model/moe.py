"""
DeepSeekMoE Sparse Mixture-of-Experts & Controlled Routing Architecture (src/model/moe.py)

Implements Phase 6 (Days 27-31) MoE foundations:
1. `MoERoutingStats`: Dataclass capturing detached routing telemetry (load distribution, entropy, empty experts).
2. `MoERouter`: Gating projection supporting softmax and sigmoid scoring, selection-bias adjustment,
   unbiased convex-combination Top-K gating weights, and auxiliary load-balancing loss.
3. `dispatch_and_scatter`: Dropless reference expert dispatch, gather, execution, and scatter-add with empty-expert safety.
4. `DeepSeekMoE`: Modular sparse MoE layer with isolated shared experts, fine-grained routed experts,
   side-effect-free forward pass, and explicit expert hidden dimension parameterization.
5. Compute & Parameter Accounting:
   - `compute_moe_budget`: Precise accounting of active vs stored parameters, FLOPs, and optimizer footprint.
   - `compare_dense_vs_moe_budget`: Comprehensive comparative scorecard between dense SwiGLU and DeepSeekMoE.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.model.ffn import SwiGLUFFN


@dataclass
class MoERoutingStats:
    """Detached telemetry metrics captured during MoE routing for observability and diagnosis."""

    expert_counts: torch.Tensor          # [E] Tokens assigned to each routed expert
    expert_probs: torch.Tensor           # [E] Mean router probability per expert
    expert_load_fractions: torch.Tensor  # [E] Fraction of total assignments per expert (sum = 1.0)
    entropy: float                       # Shannon entropy of router probability distribution
    empty_expert_count: int              # Number of experts assigned 0 tokens in the batch
    max_load_fraction: float             # Maximum load fraction absorbed by a single expert
    cv_load: float                       # Coefficient of variation of expert loads (std / mean)
    aux_loss: float                      # Scalar auxiliary load-balancing loss value

    @property
    def routing_entropy(self) -> float:
        """Convenience alias for entropy representing routing distribution spread."""
        return self.entropy

    def to_dict(self) -> Dict[str, Any]:
        """Convert telemetry to a JSON-serializable dictionary."""
        return {
            "expert_counts": self.expert_counts.tolist(),
            "expert_probs": [round(float(p), 5) for p in self.expert_probs.tolist()],
            "expert_load_fractions": [round(float(f), 5) for f in self.expert_load_fractions.tolist()],
            "entropy": round(self.entropy, 4),
            "routing_entropy": round(self.entropy, 4),
            "empty_expert_count": self.empty_expert_count,
            "max_load_fraction": round(self.max_load_fraction, 4),
            "cv_load": round(self.cv_load, 4),
            "aux_loss": round(self.aux_loss, 6),
        }


class MoERouter(nn.Module):
    """
    Controlled Router for DeepSeekMoE Sparse Mixture-of-Experts.

    Contracts:
    - Side-Effect-Free: Forward pass does NOT mutate internal state or buffers.
    - Unbiased Gating Weights: Top-K selection may use biased scores, but gating weights
      are computed from raw unbiased affinities with convex normalization (sum = 1.0).
    - Dropless & Distinct: Every token is assigned exactly K distinct routed experts.
    - Differentiable Aux Loss: Auxiliary load-balancing loss combines detached token assignment
      frequencies with differentiable router probabilities.
    """

    def __init__(
        self,
        n_embd: int,
        num_routed_experts: int,
        top_k: int,
        scoring_func: str = "softmax",
        aux_loss_coeff: float = 0.01,
    ):
        super().__init__()
        self.n_embd = n_embd
        self.num_routed = num_routed_experts
        self.top_k = top_k
        self.scoring_func = scoring_func.lower()
        self.aux_loss_coeff = aux_loss_coeff

        assert self.num_routed >= self.top_k, (
            f"num_routed ({self.num_routed}) must be >= top_k ({self.top_k})"
        )
        assert self.scoring_func in ("softmax", "sigmoid"), (
            f"Unsupported router scoring_func: {self.scoring_func}. Must be 'softmax' or 'sigmoid'."
        )

        # Router projection matrix: maps token representation d -> E expert logits
        self.router = nn.Linear(n_embd, self.num_routed, bias=False)

        # Dynamic router bias buffer (maintained externally or updated at step boundaries)
        self.register_buffer("expert_bias", torch.zeros(self.num_routed))

        # Telemetry cache from latest forward pass
        self.last_routing_stats: Optional[MoERoutingStats] = None
        self.last_aux_loss: Optional[torch.Tensor] = None

    @property
    def num_routed_experts(self) -> int:
        """Total number of routed experts."""
        return self.num_routed

    @property
    def last_stats(self) -> Optional[MoERoutingStats]:
        """Convenience alias for last_routing_stats."""
        return self.last_routing_stats

    def forward(
        self,
        x_flat: torch.Tensor,
        use_bias: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, MoERoutingStats]:
        """
        Routes tokens to Top-K experts.

        Args:
            x_flat: Flattened token representations of shape [N, d].
            use_bias: Whether to add non-gradient expert_bias during Top-K selection.

        Returns:
            topk_idx: Expert indices of shape [N, K]. Each row has K strictly distinct indices.
            topk_weights: Normalized convex gating weights of shape [N, K] (sum = 1.0 per token).
            aux_loss: Differentiable auxiliary load-balancing loss scalar.
            stats: Detached MoERoutingStats capturing routing distribution and telemetry.
        """
        N, d = x_flat.shape
        logits = self.router(x_flat)  # [N, E]

        # 1. Compute raw affinity scores
        if self.scoring_func == "softmax":
            scores = F.softmax(logits, dim=-1)
        else:  # sigmoid
            scores = torch.sigmoid(logits)

        # 2. Top-K selection with optional non-gradient selection bias
        if use_bias and (self.expert_bias != 0).any():
            biased_scores = scores + self.expert_bias.unsqueeze(0)
        else:
            biased_scores = scores

        # Top-K indices: torch.topk guarantees strictly distinct indices per row
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # [N, K]

        # 3. Gating weights use UNBIASED affinities so router gradients remain undistorted
        unbiased_weights = torch.gather(scores, dim=-1, index=topk_idx)  # [N, K]
        # Convex normalization: sum over chosen K experts equals 1.0
        weight_sum = unbiased_weights.sum(dim=-1, keepdim=True) + 1e-9
        topk_weights = unbiased_weights / weight_sum

        # 4. Telemetry and Routing Statistics
        with torch.no_grad():
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_routed).float()  # [E]
            total_assignments = N * self.top_k
            load_fractions = counts / max(total_assignments, 1)  # [E], sum = 1.0
            mean_probs = scores.mean(dim=0)                      # [E]

            # Shannon entropy of average routing distribution
            probs_clipped = mean_probs.clamp(min=1e-9)
            entropy = -(probs_clipped * torch.log(probs_clipped)).sum().item()

            empty_count = int((counts == 0).sum().item())
            max_load = float(load_fractions.max().item())

            mean_load = load_fractions.mean().item()
            std_load = load_fractions.std().item() if self.num_routed > 1 else 0.0
            cv_load = float(std_load / (mean_load + 1e-9))

        # 5. Differentiable Auxiliary Load-Balancing Loss:
        # L_aux = alpha * E * sum(f_e * p_e)
        # f_e is detached empirical load fraction; p_e is differentiable mean probability.
        diff_mean_probs = scores.mean(dim=0)
        f_detached = load_fractions.detach()
        aux_loss = self.num_routed * torch.sum(f_detached * diff_mean_probs)

        stats = MoERoutingStats(
            expert_counts=counts.detach(),
            expert_probs=mean_probs.detach(),
            expert_load_fractions=load_fractions.detach(),
            entropy=entropy,
            empty_expert_count=empty_count,
            max_load_fraction=max_load,
            cv_load=cv_load,
            aux_loss=float(aux_loss.item()),
        )

        # Cache telemetry on router
        self.last_routing_stats = stats
        self.last_aux_loss = aux_loss

        return topk_idx, topk_weights, aux_loss, stats


def dispatch_and_scatter(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_experts: nn.ModuleList,
    shared_experts: Optional[nn.ModuleList] = None,
) -> torch.Tensor:
    """
    Pure numerical reference dropless expert dispatch and accumulation.

    Invariants:
    - Dropless: All tokens assigned to each expert are processed (zero dropped tokens).
    - Empty-Expert Safe: If an expert receives 0 tokens, it executes 0 FLOPs with no NaN/crash.
    - Permutation Equivariant: Token order along batch dimension has no effect on result.
    - Finite Gradients: Gradients flow cleanly to active experts; inactive experts get no gradient.

    Args:
        x_flat: Flattened token representations of shape [N, d].
        topk_idx: Expert indices [N, K].
        topk_weights: Normalized convex gating weights [N, K].
        routed_experts: nn.ModuleList of E routed expert networks.
        shared_experts: Optional nn.ModuleList of shared expert networks (always active).

    Returns:
        Combined output tensor of shape [N, d].
    """
    N, d = x_flat.shape
    device = x_flat.device
    dtype = x_flat.dtype

    # 1. Compute shared experts output (always active for common domain-invariant representations)
    if shared_experts is not None and len(shared_experts) > 0:
        shared_out = sum(expert(x_flat) for expert in shared_experts)
    else:
        shared_out = torch.zeros_like(x_flat)

    # 2. Dropless Dispatch to Routed Experts
    routed_out = torch.zeros(N, d, device=device, dtype=dtype)

    for e_idx, expert in enumerate(routed_experts):
        # Find token assignments where e_idx appears in any of the K slots
        mask = (topk_idx == e_idx)  # [N, K]
        if not mask.any():
            # Empty expert: handled cleanly with zero computation and zero gradient flow
            continue

        token_rows, k_slots = torch.where(mask)
        x_e = x_flat[token_rows]
        weights_e = topk_weights[token_rows, k_slots].unsqueeze(-1)  # [M, 1]

        # Execute expert on all assigned tokens in a single batch
        out_e = expert(x_e) * weights_e

        # Scatter-add into the accumulated routed output tensor
        routed_out.index_add_(0, token_rows, out_e)

    return shared_out + routed_out


def grouped_dispatch_and_scatter(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_experts: nn.ModuleList,
    shared_experts: Optional[nn.ModuleList] = None,
) -> torch.Tensor:
    """
    Grouped expert dispatch: sorts token assignments by expert index for batched contiguous
    expert forward passes, then scatters back to original token positions.

    Mathematically identical to reference `dispatch_and_scatter`.
    """
    N, d = x_flat.shape
    device = x_flat.device
    dtype = x_flat.dtype
    K = topk_idx.shape[1]
    num_routed = len(routed_experts)

    # 1. Compute shared experts
    if shared_experts is not None and len(shared_experts) > 0:
        shared_out = sum(expert(x_flat) for expert in shared_experts)
    else:
        shared_out = torch.zeros_like(x_flat)

    # 2. Flatten assignments and sort by expert index
    flat_expert_ids = topk_idx.reshape(-1)  # [N * K]
    flat_token_ids = torch.arange(N, device=device).unsqueeze(1).expand(-1, K).reshape(-1)
    flat_k_slots = torch.arange(K, device=device).unsqueeze(0).expand(N, -1).reshape(-1)

    sorted_order = torch.argsort(flat_expert_ids)
    sorted_expert_ids = flat_expert_ids[sorted_order]
    sorted_token_ids = flat_token_ids[sorted_order]
    sorted_k_slots = flat_k_slots[sorted_order]

    sorted_x = x_flat[sorted_token_ids]
    sorted_w = topk_weights[sorted_token_ids, sorted_k_slots].unsqueeze(-1)

    expert_counts = torch.bincount(sorted_expert_ids, minlength=num_routed)

    routed_out = torch.zeros(N, d, device=device, dtype=dtype)
    curr_offset = 0

    for e_idx, count in enumerate(expert_counts):
        cnt = int(count.item())
        if cnt == 0:
            continue
        exp_slice_x = sorted_x[curr_offset : curr_offset + cnt]
        exp_slice_w = sorted_w[curr_offset : curr_offset + cnt]
        exp_tokens = sorted_token_ids[curr_offset : curr_offset + cnt]

        out_e = routed_experts[e_idx](exp_slice_x) * exp_slice_w
        routed_out.index_add_(0, exp_tokens, out_e)

        curr_offset += cnt

    return shared_out + routed_out


class StepLevelBalancingController:
    """
    Step-Level MoE Load Balancing Controller (Day 28 Contract).

    Key architectural responsibilities:
    1. Separation of concerns: Pure decoupling from the forward pass. Zero state mutations
       during microbatch forward passes, activation recomputation, or validation.
    2. Microbatch count aggregation: Sums token-to-expert counts across gradient accumulation steps.
    3. Transactional step updates: Updates expert selection bias b_e once per successful optimizer step:
       b_e <- b_e + gamma * sign(mean_count - count_e)
    4. Hardware resilience: Rejects state mutations when the optimizer skips (e.g. AMP Inf/NaN overflow).
    5. Checkpoint lineage: Complete serialization and restoration of router bias vectors and step telemetry.
    """

    def __init__(
        self,
        mode: str = "none",
        bias_update_rate: float = 1e-3,
        aux_loss_coeff: float = 0.01,
    ):
        self.mode = mode.lower()
        self.bias_update_rate = bias_update_rate
        self.aux_loss_coeff = aux_loss_coeff
        self.accumulated_counts: Dict[int, torch.Tensor] = {}
        self.successful_steps: int = 0
        self.skipped_steps: int = 0

        assert self.mode in ("none", "aux_loss", "selection_bias"), (
            f"Unsupported balancing mode: {self.mode}. Must be 'none', 'aux_loss', or 'selection_bias'."
        )

    def accumulate_microbatch(self, moe_layers: List["DeepSeekMoE"]):
        """Accumulates token counts from latest microbatch forward pass."""
        if self.mode != "selection_bias":
            return

        with torch.no_grad():
            for i, layer in enumerate(moe_layers):
                if layer.last_routing_stats is not None:
                    counts = layer.last_routing_stats.expert_counts
                    if i not in self.accumulated_counts:
                        self.accumulated_counts[i] = counts.clone()
                    else:
                        self.accumulated_counts[i] += counts

    def step(
        self,
        moe_layers: List["DeepSeekMoE"],
        optimizer_stepped: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes step-level load-balancing adjustment once after accumulation completes.
        """
        if self.mode != "selection_bias":
            self.accumulated_counts.clear()
            return {"status": "inactive", "mode": self.mode}

        if not optimizer_stepped:
            self.skipped_steps += 1
            self.accumulated_counts.clear()
            return {
                "status": "skipped",
                "reason": "amp_overflow",
                "skipped_steps": self.skipped_steps,
            }

        self.successful_steps += 1
        telemetry = {}

        with torch.no_grad():
            for i, layer in enumerate(moe_layers):
                if i in self.accumulated_counts:
                    counts = self.accumulated_counts[i]
                    avg_count = counts.mean()
                    delta = self.bias_update_rate * torch.sign(avg_count - counts)
                    layer.expert_bias.add_(delta)

                    telemetry[f"layer_{i}"] = {
                        "bias_min": float(layer.expert_bias.min().item()),
                        "bias_max": float(layer.expert_bias.max().item()),
                        "bias_norm": float(layer.expert_bias.norm().item()),
                        "total_assigned_tokens": int(counts.sum().item()),
                    }

        self.accumulated_counts.clear()
        return {"status": "updated", "step": self.successful_steps, "layers": telemetry}

    def state_dict(self, moe_layers: Optional[List["DeepSeekMoE"]] = None) -> Dict[str, Any]:
        state = {
            "mode": self.mode,
            "bias_update_rate": self.bias_update_rate,
            "aux_loss_coeff": self.aux_loss_coeff,
            "successful_steps": self.successful_steps,
            "skipped_steps": self.skipped_steps,
        }
        if moe_layers is not None:
            state["layer_biases"] = [layer.expert_bias.cpu().clone() for layer in moe_layers]
        return state

    def load_state_dict(
        self, state: Dict[str, Any], moe_layers: Optional[List["DeepSeekMoE"]] = None
    ):
        self.mode = state.get("mode", self.mode)
        self.bias_update_rate = state.get("bias_update_rate", self.bias_update_rate)
        self.aux_loss_coeff = state.get("aux_loss_coeff", self.aux_loss_coeff)
        self.successful_steps = state.get("successful_steps", 0)
        self.skipped_steps = state.get("skipped_steps", 0)

        if moe_layers is not None and "layer_biases" in state:
            for layer, bias_tensor in zip(moe_layers, state["layer_biases"]):
                layer.expert_bias.copy_(bias_tensor.to(layer.expert_bias.device))


class DeepSeekMoE(nn.Module):
    """
    Era 4 DeepSeekMoE Sparse Mixture-of-Experts Layer.

    Combines:
    - 1 or more shared SwiGLU experts (always active)
    - N fine-grained routed SwiGLU experts (Top-K selection)
    - Side-effect-free forward pass with configurable router scoring
    - Exact parameter matching via explicit expert hidden dimension
    """

    def __init__(
        self,
        config: ModelConfig,
        expert_hidden_dim: Optional[int] = None,
        scoring_func: str = "softmax",
    ):
        super().__init__()
        self.config = config
        self.num_routed = config.num_routed_experts
        self.top_k = config.num_experts_per_tok
        self.num_shared = config.num_shared_experts
        self.bias_update_rate = config.router_bias_update_rate

        # Determine expert intermediate dimension
        if expert_hidden_dim is not None:
            self.expert_hidden_dim = expert_hidden_dim
        elif getattr(config, "expert_hidden_dim", None) is not None:
            self.expert_hidden_dim = config.expert_hidden_dim
        else:
            # Default to historical 1.5x config.n_embd (e.g. 576 at d=384)
            self.expert_hidden_dim = max(64, int(config.n_embd * 1.5))

        # 1. Always-active Shared Experts
        self.shared_experts = nn.ModuleList(
            [SwiGLUFFN(config, hidden_dim=self.expert_hidden_dim) for _ in range(self.num_shared)]
        )

        # 2. Fine-grained Routed Experts
        self.routed_experts = nn.ModuleList(
            [SwiGLUFFN(config, hidden_dim=self.expert_hidden_dim) for _ in range(self.num_routed)]
        )

        # 3. Router
        self.router = MoERouter(
            n_embd=config.n_embd,
            num_routed_experts=self.num_routed,
            top_k=self.top_k,
            scoring_func=scoring_func,
        )

        # Dispatch engine mode ("serial" or "grouped")
        self.dispatch_mode = "serial"

        # Telemetry cache from latest forward pass
        self.last_routing_stats: Optional[MoERoutingStats] = None
        self.last_aux_loss: Optional[torch.Tensor] = None

    @property
    def num_routed_experts(self) -> int:
        """Total number of routed experts."""
        return self.num_routed

    @property
    def last_stats(self) -> Optional[MoERoutingStats]:
        """Convenience alias for last_routing_stats."""
        return self.last_routing_stats

    @property
    def expert_bias(self) -> torch.Tensor:
        """Dynamic router bias tensor buffer owned by the router module."""
        return self.router.expert_bias

    @expert_bias.setter
    def expert_bias(self, value: torch.Tensor):
        self.router.expert_bias = value

    def forward(
        self,
        x: torch.Tensor,
        return_routing_info: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, MoERoutingStats]]:
        """
        Forward pass through DeepSeekMoE layer.

        Args:
            x: Input tensor of shape [B, T, C].
            return_routing_info: If True, returns (output, aux_loss, stats).
                                 If False, returns output (shape [B, T, C]) for backwards compatibility.
        """
        B, T, C = x.shape
        x_flat = x.view(-1, C)

        # Route tokens
        topk_idx, topk_weights, aux_loss, stats = self.router(x_flat, use_bias=True)

        # Dispatch and scatter
        if self.dispatch_mode == "grouped":
            out_flat = grouped_dispatch_and_scatter(
                x_flat=x_flat,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                routed_experts=self.routed_experts,
                shared_experts=self.shared_experts,
            )
        else:
            out_flat = dispatch_and_scatter(
                x_flat=x_flat,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                routed_experts=self.routed_experts,
                shared_experts=self.shared_experts,
            )

        out = out_flat.view(B, T, C)

        # Cache telemetry
        self.last_routing_stats = stats
        self.last_aux_loss = aux_loss

        if return_routing_info:
            return out, aux_loss, stats
        return out


# ---------------------------------------------------------------------------
# Compute & Parameter Accounting Tools (Day 27 Requirement)
# ---------------------------------------------------------------------------

class MoEBudgetResult(dict):
    """Dictionary subclass that also allows attribute-style access for budget metrics."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'MoEBudgetResult' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def compute_moe_budget(
    n_embd: Optional[int] = None,
    expert_hidden_dim: Optional[int] = None,
    num_shared: Optional[int] = None,
    num_routed: int = 8,
    top_k: Optional[int] = None,
    n_layer: int = 6,
    vocab_size: int = 50304,
    n_head: int = 6,
    n_kv_head: int = 2,
    tie_weights: bool = True,
    # Common keyword aliases & iso-compute arguments:
    d_model: Optional[int] = None,
    d_dense_ffn: int = 1024,
    N_shared: Optional[int] = None,
    K_routed: Optional[int] = None,
    **kwargs: Any,
) -> MoEBudgetResult:
    """
    Computes precise parameter counts, active compute, FLOPs, and memory accounting
    for a DeepSeekMoE architecture. Supports both explicit and iso-compute keyword arguments.
    """
    res_n_embd = n_embd if n_embd is not None else (d_model if d_model is not None else 384)
    res_shared = num_shared if num_shared is not None else (N_shared if N_shared is not None else 1)
    res_topk = top_k if top_k is not None else (K_routed if K_routed is not None else 2)

    # Theoretical iso-compute expert hidden dimension
    d_expert_iso = round(d_dense_ffn / max(1, res_shared + res_topk))
    res_exp_dim = expert_hidden_dim if expert_hidden_dim is not None else d_expert_iso

    dense_active = 3 * res_n_embd * d_dense_ffn
    moe_active = 3 * (res_shared + res_topk) * res_n_embd * res_exp_dim
    param_mismatch_pct = ((moe_active - dense_active) / max(1, dense_active)) * 100.0

    # Parameters per SwiGLU expert: 3 matrices (w_gate, w_up, w_down) without bias
    params_per_expert = 3 * res_n_embd * res_exp_dim

    # Router parameters per layer: d -> E linear projection
    router_params_per_layer = res_n_embd * num_routed

    # Total stored FFN parameters per layer
    total_experts = res_shared + num_routed
    ffn_stored_params_per_layer = (total_experts * params_per_expert) + router_params_per_layer

    # Active FFN parameters per token: (num_shared + top_k) experts + router
    active_experts = res_shared + res_topk
    ffn_active_params_per_layer = (active_experts * params_per_expert) + router_params_per_layer

    # Non-FFN parameters per layer (Attention + RMSNorms)
    head_dim = res_n_embd // n_head
    q_params = res_n_embd * (n_head * head_dim)
    k_params = res_n_embd * (n_kv_head * head_dim)
    v_params = res_n_embd * (n_kv_head * head_dim)
    o_params = (n_head * head_dim) * res_n_embd
    qk_norm_params = 2 * head_dim  # per-head RMSNorm scaling vectors
    attn_params_per_layer = q_params + k_params + v_params + o_params + qk_norm_params
    norm_params_per_layer = 2 * res_n_embd  # ln_1 and ln_2 RMSNorm

    non_ffn_per_layer = attn_params_per_layer + norm_params_per_layer

    # Model totals
    embedding_params = vocab_size * res_n_embd
    lm_head_params = 0 if tie_weights else (vocab_size * res_n_embd)
    final_norm_params = res_n_embd

    total_stored_model = (
        embedding_params
        + lm_head_params
        + final_norm_params
        + n_layer * (non_ffn_per_layer + ffn_stored_params_per_layer)
    )

    total_active_model = (
        embedding_params
        + lm_head_params
        + final_norm_params
        + n_layer * (non_ffn_per_layer + ffn_active_params_per_layer)
    )

    # Theoretical Forward FLOPs per token:
    # SwiGLU: 2 * (gate matmul) + 2 * (up matmul) + 2 * (down matmul) = 6 * d * d_exp
    ffn_flops_per_token = (active_experts * 6 * res_n_embd * res_exp_dim) + (2 * res_n_embd * num_routed)
    # Attention FLOPs per token: Q,K,V,O projections + attention matmuls (approx 4 * d * d)
    attn_flops_per_token = 2 * (q_params + k_params + v_params + o_params)

    total_layer_flops = ffn_flops_per_token + attn_flops_per_token
    total_model_forward_flops = n_layer * total_layer_flops + 2 * embedding_params

    return MoEBudgetResult({
        "n_embd": res_n_embd,
        "expert_hidden_dim": res_exp_dim,
        "d_expert_iso": d_expert_iso,
        "param_mismatch_pct": round(param_mismatch_pct, 2),
        "d_dense_ffn": d_dense_ffn,
        "num_shared": res_shared,
        "num_routed": num_routed,
        "top_k": res_topk,
        "active_experts_per_token": active_experts,
        "total_experts": total_experts,
        "params_per_expert": params_per_expert,
        "router_params_per_layer": router_params_per_layer,
        "ffn_stored_params_per_layer": ffn_stored_params_per_layer,
        "ffn_active_params_per_layer": ffn_active_params_per_layer,
        "total_stored_model_params": total_stored_model,
        "total_active_model_params": total_active_model,
        "ffn_forward_flops_per_token_per_layer": ffn_flops_per_token,
        "total_forward_flops_per_token": total_model_forward_flops,
        "stored_weights_fp32_mb": (total_stored_model * 4) / (1024**2),
        "stored_weights_bf16_mb": (total_stored_model * 2) / (1024**2),
        "optimizer_state_adamw_mb": (total_stored_model * 8) / (1024**2),
    })


def compare_dense_vs_moe_budget(
    n_embd: int = 384,
    dense_ffn_dim: int = 1024,
    moe_expert_dims: Tuple[int, ...] = (341, 576),
    num_shared: int = 1,
    num_routed: int = 8,
    top_k: int = 2,
    n_layer: int = 6,
    vocab_size: int = 50304,
) -> Dict[str, Any]:
    """
    Computes a comprehensive comparative scorecard contrasting Era 3 Modern Dense (SwiGLU)
    against DeepSeekMoE across both iso-compute (dim=341) and unconstrained (dim=576) configurations.
    """
    # 1. Dense SwiGLU budget
    dense_params_per_layer = 3 * n_embd * dense_ffn_dim
    dense_ffn_flops_per_tok = 6 * n_embd * dense_ffn_dim

    # Dense full model
    embedding_params = vocab_size * n_embd
    non_ffn_per_layer = 394112  # (6 heads, 2 kv heads, RMSNorms)
    dense_total_model = embedding_params + n_embd + n_layer * (non_ffn_per_layer + dense_params_per_layer)

    results = {
        "dense": {
            "name": "Era 3 Modern Dense (SwiGLU)",
            "hidden_dim": dense_ffn_dim,
            "ffn_params_per_layer": dense_params_per_layer,
            "ffn_active_params_per_layer": dense_params_per_layer,
            "total_model_params": dense_total_model,
            "active_model_params": dense_total_model,
            "ffn_flops_per_token_layer": dense_ffn_flops_per_tok,
            "stored_weights_bf16_mb": (dense_total_model * 2) / (1024**2),
            "optimizer_state_mb": (dense_total_model * 8) / (1024**2),
        },
        "moe_variants": {},
    }

    # Iso-compute calculation: (num_shared + top_k) * expert_dim == dense_ffn_dim
    iso_expert_dim = dense_ffn_dim / (num_shared + top_k)

    for exp_dim in moe_expert_dims:
        budget = compute_moe_budget(
            n_embd=n_embd,
            expert_hidden_dim=exp_dim,
            num_shared=num_shared,
            num_routed=num_routed,
            top_k=top_k,
            n_layer=n_layer,
            vocab_size=vocab_size,
        )

        active_diff_pct = (
            (budget["ffn_active_params_per_layer"] - dense_params_per_layer) / dense_params_per_layer
        ) * 100.0
        active_flops_diff_pct = (
            (budget["ffn_forward_flops_per_token_per_layer"] - dense_ffn_flops_per_tok)
            / dense_ffn_flops_per_tok
        ) * 100.0

        variant_key = f"moe_dim_{exp_dim}"
        results["moe_variants"][variant_key] = {
            "expert_hidden_dim": exp_dim,
            "is_iso_compute_target": abs(exp_dim - round(iso_expert_dim)) <= 1,
            "active_experts_per_tok": num_shared + top_k,
            "total_experts": num_shared + num_routed,
            "ffn_stored_params_per_layer": budget["ffn_stored_params_per_layer"],
            "ffn_active_params_per_layer": budget["ffn_active_params_per_layer"],
            "total_stored_model_params": budget["total_stored_model_params"],
            "total_active_model_params": budget["total_active_model_params"],
            "active_ffn_param_diff_pct": round(active_diff_pct, 2),
            "active_ffn_flops_diff_pct": round(active_flops_diff_pct, 2),
            "stored_weights_bf16_mb": round(budget["stored_weights_bf16_mb"], 2),
            "optimizer_state_mb": round(budget["optimizer_state_adamw_mb"], 2),
        }

    results["iso_expert_dim_theoretical"] = round(iso_expert_dim, 2)
    return results
