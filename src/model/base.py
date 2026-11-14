"""
Central Base Transformer Architecture (src/model/base.py)

Provides the shared foundation for Transformer decoder blocks and autoregressive models
across all project eras (GPT-1/2, Modern Dense, Sparse DeepSeekMoE):
- Shared embedding lookup, weight tying, and GPT-2 residual projection scaling
- Precomputed Rotary Position Embedding (RoPE) buffer management
- Universal autoregressive token generation loop (`generate`) with KV caching, Top-K, Top-P, and EOS stopping
- Static and dynamic KV-cache multi-step and chunked decode compatibility
- Modular Block interface supporting Pre-LN and Post-LN residual routing
- Parameter counting and MoE traversal helpers
"""

import math
from typing import Any, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.base import ModelConfig
from src.model.norms import build_norm
from src.model.positional import precompute_rope_cos_sin


class BaseTransformerBlock(nn.Module):
    """
    Central Transformer decoder block managing residual stream routing
    and normalization placement (Pre-LN for GPT-2+ vs Post-LN for GPT-1).
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.norm_pos = config.norm_pos

        self.ln_1 = build_norm(config)
        self.ln_2 = build_norm(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[Any] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        """
        Executes residual attention and feed-forward sublayers.
        Subclasses must define `self.attn` and `self.ffn`.
        """
        if self.norm_pos == "pre":
            attn_out, new_kv = self.attn(
                self.ln_1(x), rope_cos_sin, kv_cache, start_pos, layer_idx=self.layer_idx
            )
            x = x + attn_out
            x = x + self.ffn(self.ln_2(x))
        else:
            attn_out, new_kv = self.attn(
                x, rope_cos_sin, kv_cache, start_pos, layer_idx=self.layer_idx
            )
            x = self.ln_1(x + attn_out)
            x = self.ln_2(x + self.ffn(x))
        return x, new_kv


class BaseGPTModel(nn.Module):
    """
    Central progressive decoder-only language model foundation.
    Implements shared parameter initialization, weight tying, and inference generation.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = (
            nn.Embedding(config.block_size, config.n_embd)
            if config.pos_encoding == "learned"
            else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList()
        self.ln_f = build_norm(config) if config.norm_pos == "pre" else nn.Identity()
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Precompute RoPE tables if rotary position encoding is active
        if config.pos_encoding == "rope":
            cos, sin = precompute_rope_cos_sin(
                config.head_dim, config.block_size * 4, config.rope_theta
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        """Standard Gaussian initialization matching GPT-2 specification."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_scaled_init(self) -> None:
        """Scales residual projection weights by 1 / sqrt(2 * n_layer)."""
        scale = 0.02 / math.sqrt(2 * self.config.n_layer)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight") or pn.endswith("out_proj.weight") or pn.endswith("w_down.weight") or pn.endswith("w2.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=scale)

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Calculates total trainable model parameters."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and self.wpe is not None:
            n_params -= self.wpe.weight.numel()
        return n_params

    def get_moe_layers(self) -> List[Any]:
        """Collects all Sparse DeepSeekMoE submodules in the model."""
        from src.model.moe import DeepSeekMoE
        moe_layers = []
        for block in self.blocks:
            ffn = getattr(block, "ffn", None)
            if ffn is None:
                continue
            if isinstance(ffn, DeepSeekMoE):
                moe_layers.append(ffn)
            elif hasattr(ffn, "_impl") and isinstance(ffn._impl, DeepSeekMoE):
                moe_layers.append(ffn._impl)
            elif hasattr(ffn, "moe") and isinstance(ffn.moe, DeepSeekMoE):
                moe_layers.append(ffn.moe)
            elif hasattr(ffn, "experts"):
                moe_layers.append(ffn)
        return moe_layers

    def get_moe_aux_loss(self) -> torch.Tensor:
        """Computes aggregate auxiliary load balancing loss across all MoE blocks."""
        layers = self.get_moe_layers()
        if not layers:
            return torch.tensor(0.0, device=self.lm_head.weight.device)
        aux_losses = [l.last_aux_loss for l in layers if getattr(l, "last_aux_loss", None) is not None]
        if not aux_losses:
            return torch.tensor(0.0, device=self.lm_head.weight.device)
        return sum(aux_losses)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[Union[List[Tuple[torch.Tensor, torch.Tensor]], Any]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Any]:
        """
        Universal forward pass supporting standard training and autoregressive KV-cache inference.
        Returns: (logits, loss, new_kv_caches)
        """
        b, t = idx.size()

        # Token embeddings
        x = self.wte(idx)

        # Learned absolute position embeddings
        if self.wpe is not None:
            pos = torch.arange(start_pos, start_pos + t, dtype=torch.long, device=idx.device)
            x = x + self.wpe(pos)
        x = self.drop(x)

        # RoPE tables
        rope_cos_sin = (
            (self.rope_cos, self.rope_sin) if self.config.pos_encoding == "rope" else None
        )

        is_static_cache = hasattr(kv_caches, "update")
        new_kv_caches = kv_caches if is_static_cache else []
        for i, block in enumerate(self.blocks):
            if is_static_cache:
                layer_cache = kv_caches
            elif kv_caches is not None:
                layer_cache = kv_caches[i]
            else:
                layer_cache = None
            x, updated_cache = block(x, rope_cos_sin, layer_cache, start_pos=start_pos)
            if not is_static_cache:
                new_kv_caches.append(updated_cache)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )

        return logits, loss, new_kv_caches

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        use_kv_cache: bool = True,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation supporting optional KV-caching, Top-K, Top-P,
        and EOS token boundary termination.
        """
        kv_caches = None
        for _ in range(max_new_tokens):
            if use_kv_cache and kv_caches is not None:
                idx_cond = idx[:, -1:]
                start_pos = idx.size(1) - 1
            else:
                idx_cond = idx[:, -self.config.block_size :]
                start_pos = 0
                kv_caches = None

            logits, _, kv_caches = self(idx_cond, kv_caches=kv_caches, start_pos=start_pos)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            if eos_token_id is not None and (idx_next == eos_token_id).all():
                break

        return idx
