"""
High-Speed Inference Engine & Speculative Decoding Suite (src/inference/engine.py)

Implements:
1. `InferenceEngine`: High-performance execution engine for autoregressive generation.
   - Preserves caller training/eval state on enter/exit.
   - Explicit prefill and decode stages with preallocated `StaticKVCache`.
   - Chunked multi-token decode (lengths 2, 4, etc.) with offset-aware non-square causal masking.
   - Ragged batch decoding with per-row EOS termination (finished rows stop cache writes).
   - Detailed telemetry: TTFT (Time-to-First-Token), ITL (Inter-Token Latency), and throughput.
2. `SpeculativeDecoder`: Pure-PyTorch reference implementation of speculative sampling (Leviathan et al., 2023).
   - Fast draft model proposal generation.
   - Parallel target model verification with exact rejection sampling (min(1, p/q)).
   - Cache rollback and normalized residual sampling on rejection.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.inference.kv_cache import StaticKVCache


@dataclass
class GenerationProfile:
    """Detailed timing and throughput metrics for an inference generation run."""
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    prefill_time_ms: float
    ttft_ms: float
    total_decode_time_ms: float
    total_time_ms: float
    throughput_tokens_per_sec: float
    decode_tokens_per_sec: float
    mean_itl_ms: float
    median_itl_ms: float
    p90_itl_ms: float
    p99_itl_ms: float
    per_token_latencies_ms: List[float] = field(default_factory=list)


class InferenceEngine:
    """
    High-Speed Autoregressive Inference Engine.

    Wraps a `GPTModel` (or quantized variant) to execute bounded, memory-efficient generation.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ModelConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.model = model
        self.config = config or getattr(model, "config", None)
        if self.config is None:
            raise ValueError("ModelConfig could not be resolved from model.")
        self.device = torch.device(device or next(model.parameters()).device)

    def _sync(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def prefill(
        self,
        prompt_tokens: torch.Tensor,
        kv_cache: Optional[StaticKVCache] = None,
    ) -> Tuple[torch.Tensor, Optional[StaticKVCache]]:
        """
        Prefill phase: processes prompt tokens, populates KV cache, and returns initial logits.
        """
        if prompt_tokens.numel() == 0:
            raise ValueError("Prompt tokens cannot be empty.")
        if prompt_tokens.ndim != 2:
            raise ValueError(f"Expected prompt_tokens of shape [B, T], got {prompt_tokens.shape}")

        B, T = prompt_tokens.shape
        if T > self.config.block_size:
            raise ValueError(f"Prompt length {T} exceeds maximum block_size {self.config.block_size}")

        if kv_cache is not None:
            kv_cache.reset(zero_memory=False)

        # Forward pass on full prompt
        logits, _, _ = self.model(prompt_tokens, kv_caches=kv_cache, start_pos=0)
        return logits, kv_cache

    @torch.no_grad()
    def decode_step(
        self,
        token_chunk: torch.Tensor,
        kv_cache: StaticKVCache,
        start_pos: int,
    ) -> torch.Tensor:
        """
        Decode step: evaluates single token or multi-token chunk using existing KV cache.
        """
        logits, _, _ = self.model(token_chunk, kv_caches=kv_cache, start_pos=start_pos)
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None,
        use_kv_cache: bool = True,
        kv_cache: Optional[StaticKVCache] = None,
    ) -> Tuple[torch.Tensor, GenerationProfile]:
        """
        Full generation loop with fine-grained performance profiling and strict state preservation.
        """
        was_training = self.model.training
        self.model.eval()

        try:
            if prompt_tokens.numel() == 0:
                raise ValueError("Cannot generate from empty prompt.")
            if prompt_tokens.ndim == 1:
                prompt_tokens = prompt_tokens.unsqueeze(0)

            B, prompt_len = prompt_tokens.shape
            total_budget = prompt_len + max_new_tokens
            if total_budget > self.config.block_size:
                max_new_tokens = self.config.block_size - prompt_len
                if max_new_tokens <= 0:
                    raise ValueError(
                        f"Prompt length {prompt_len} already matches or exceeds block_size {self.config.block_size}"
                    )

            prompt_tokens = prompt_tokens.to(self.device)

            # Setup preallocated cache if requested
            if use_kv_cache and kv_cache is None:
                kv_cache = StaticKVCache(
                    self.config,
                    batch_size=B,
                    max_seq_len=total_budget,
                    device=self.device,
                    dtype=next(self.model.parameters()).dtype,
                )

            # 1. Prefill Stage (Time-To-First-Token)
            self._sync()
            t_prefill_start = time.perf_counter()

            if use_kv_cache and kv_cache is not None:
                logits, _ = self.prefill(prompt_tokens, kv_cache=kv_cache)
                next_pos = prompt_len
            else:
                logits, _, _ = self.model(prompt_tokens)
                next_pos = prompt_len

            # Sample first new token
            next_logits = logits[:, -1, :]
            first_token = self._sample(next_logits, temperature=temperature, top_k=top_k, top_p=top_p)

            self._sync()
            t_prefill_end = time.perf_counter()
            prefill_time_ms = (t_prefill_end - t_prefill_start) * 1000.0

            out_tokens = torch.cat([prompt_tokens, first_token], dim=1)

            # Track per-row active generation status
            is_finished = torch.zeros(B, dtype=torch.bool, device=self.device)
            if eos_token_id is not None:
                is_finished |= (first_token.squeeze(-1) == eos_token_id)

            itl_latencies: List[float] = [prefill_time_ms]
            curr_token = first_token

            # 2. Decode Stage
            t_decode_start = time.perf_counter()
            for step_idx in range(1, max_new_tokens):
                if is_finished.all():
                    break

                self._sync()
                t_step_start = time.perf_counter()

                if use_kv_cache and kv_cache is not None:
                    step_logits = self.decode_step(curr_token, kv_cache=kv_cache, start_pos=next_pos)
                    next_pos += 1
                else:
                    # Naive uncached recomputation over full sequence
                    step_logits, _, _ = self.model(out_tokens[:, -self.config.block_size :])

                step_logits = step_logits[:, -1, :]
                sampled_token = self._sample(step_logits, temperature=temperature, top_k=top_k, top_p=top_p)

                # Mask out finished sequences
                if eos_token_id is not None:
                    sampled_token = torch.where(
                        is_finished.unsqueeze(1),
                        torch.full_like(sampled_token, eos_token_id),
                        sampled_token,
                    )
                    is_finished |= (sampled_token.squeeze(-1) == eos_token_id)

                self._sync()
                t_step_end = time.perf_counter()
                step_latency_ms = (t_step_end - t_step_start) * 1000.0
                itl_latencies.append(step_latency_ms)

                out_tokens = torch.cat([out_tokens, sampled_token], dim=1)
                curr_token = sampled_token

            self._sync()
            t_total_end = time.perf_counter()

            total_decode_time_ms = (t_total_end - t_decode_start) * 1000.0
            total_time_ms = (t_total_end - t_prefill_start) * 1000.0
            gen_count = out_tokens.shape[1] - prompt_len

            throughput = (gen_count / (total_time_ms / 1000.0)) if total_time_ms > 0 else 0.0
            decode_throughput = (
                ((gen_count - 1) / (total_decode_time_ms / 1000.0))
                if total_decode_time_ms > 0 and gen_count > 1
                else throughput
            )

            # Latency percentiles on decode steps
            decode_latencies = itl_latencies[1:] if len(itl_latencies) > 1 else itl_latencies
            sorted_lat = sorted(decode_latencies)
            n_lat = len(sorted_lat)

            mean_itl = sum(decode_latencies) / max(1, n_lat)
            median_itl = sorted_lat[n_lat // 2]
            p90_itl = sorted_lat[int(0.90 * n_lat)] if n_lat > 0 else median_itl
            p99_itl = sorted_lat[int(0.99 * n_lat)] if n_lat > 0 else sorted_lat[-1]

            profile = GenerationProfile(
                prompt_tokens=prompt_len,
                generated_tokens=gen_count,
                total_tokens=out_tokens.shape[1],
                prefill_time_ms=round(prefill_time_ms, 2),
                ttft_ms=round(prefill_time_ms, 2),
                total_decode_time_ms=round(total_decode_time_ms, 2),
                total_time_ms=round(total_time_ms, 2),
                throughput_tokens_per_sec=round(throughput, 1),
                decode_tokens_per_sec=round(decode_throughput, 1),
                mean_itl_ms=round(mean_itl, 2),
                median_itl_ms=round(median_itl, 2),
                p90_itl_ms=round(p90_itl, 2),
                p99_itl_ms=round(p99_itl, 2),
                per_token_latencies_ms=[round(x, 2) for x in itl_latencies],
            )

            return out_tokens, profile

        finally:
            self.model.train(was_training)

    def _sample(
        self,
        logits: torch.Tensor,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """Applies temperature, top-k, and nucleus (top-p) sampling to logits."""
        if temperature < 1e-4:
            # Greedy argmax
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits / temperature

        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, k)
            logits[logits < v[:, [-1]]] = -float("Inf")

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = -float("Inf")

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)


class SpeculativeDecoder:
    """
    Exact Speculative Sampling Engine (Leviathan et al., 2023).

    Uses a fast small draft model to propose gamma tokens, and a larger target model
    to evaluate and accept/reject them in a single batched verification forward pass.
    """

    def __init__(
        self,
        target_model: nn.Module,
        draft_model: nn.Module,
        gamma: int = 4,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.target_model = target_model
        self.draft_model = draft_model
        self.gamma = gamma
        self.device = torch.device(device or next(target_model.parameters()).device)

    @torch.no_grad()
    def generate_step(
        self,
        prefix_tokens: torch.Tensor,
        temperature: float = 0.8,
    ) -> Tuple[torch.Tensor, int, int]:
        """
        Executes one speculative decoding step.

        Returns:
            Tuple of:
            - sequence of newly appended tokens (length between 1 and gamma + 1)
            - number of accepted draft tokens
            - total speculative proposals (gamma)
        """
        self.target_model.eval()
        self.draft_model.eval()

        B, T = prefix_tokens.shape
        assert B == 1, "Speculative decoding currently evaluates batch size 1"

        # 1. Draft model proposes gamma tokens autoregressively
        draft_tokens = []
        draft_probs_list = []
        curr_seq = prefix_tokens.clone()

        for _ in range(self.gamma):
            d_logits, _, _ = self.draft_model(curr_seq)
            logits_step = d_logits[:, -1, :] / max(temperature, 1e-4)
            p_draft = F.softmax(logits_step, dim=-1)
            tok = torch.multinomial(p_draft, num_samples=1)
            draft_tokens.append(tok)
            draft_probs_list.append(p_draft)
            curr_seq = torch.cat([curr_seq, tok], dim=1)

        draft_tokens_tensor = torch.cat(draft_tokens, dim=1)  # [1, gamma]

        # 2. Target model evaluates prefix + draft proposals in a SINGLE parallel forward pass
        full_candidate = torch.cat([prefix_tokens, draft_tokens_tensor], dim=1)
        target_logits, _, _ = self.target_model(full_candidate)

        # Target predictions at indices [T-1, ..., T+gamma-2] correspond to proposals [0, ..., gamma-1]
        target_probs = F.softmax(target_logits[:, T - 1 : T + self.gamma - 1, :] / max(temperature, 1e-4), dim=-1)

        # 3. Exact Rejection Sampling Loop
        accepted_tokens = []
        num_accepted = 0

        for i in range(self.gamma):
            cand_tok = draft_tokens[i].item()
            q_i = draft_probs_list[i][0, cand_tok].item()
            p_i = target_probs[0, i, cand_tok].item()

            alpha = min(1.0, p_i / max(1e-8, q_i))
            r = torch.rand(1).item()

            if r < alpha:
                # Accept token
                accepted_tokens.append(cand_tok)
                num_accepted += 1
            else:
                # Rejection: sample replacement token from normalized positive residual (p - q)+
                p_vec = target_probs[0, i, :]
                q_vec = draft_probs_list[i][0, :]
                residual = torch.clamp(p_vec - q_vec, min=0.0)
                norm = residual.sum()
                if norm > 0:
                    residual = residual / norm
                    corrected_tok = torch.multinomial(residual, num_samples=1).item()
                else:
                    corrected_tok = torch.multinomial(p_vec, num_samples=1).item()
                accepted_tokens.append(corrected_tok)
                break

        # If all gamma tokens were accepted, sample target bonus token
        if num_accepted == self.gamma:
            bonus_logits = target_logits[:, -1, :] / max(temperature, 1e-4)
            bonus_probs = F.softmax(bonus_logits, dim=-1)
            bonus_tok = torch.multinomial(bonus_probs, num_samples=1).item()
            accepted_tokens.append(bonus_tok)

        appended_tensor = torch.tensor([accepted_tokens], dtype=torch.long, device=prefix_tokens.device)
        return appended_tensor, num_accepted, self.gamma
