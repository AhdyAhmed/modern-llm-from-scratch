"""
Phase 7 Day 35 Trainer: Group Relative Policy Optimization (GRPO) (src/training/trainer_phase7_day35.py)

Dedicated trainer for Phase 7 Day 35 GRPO:
- Samples G rollouts per prompt with temperature T
- Deterministic answer verification without code execution (eval strictly forbidden)
- Group advantage standardization with zero-variance degenerate group handling
- Clipped surrogate policy ratio with token-level reference KL penalty (DeepSeekMath GRPO)
- Monitors base language retention perplexity to guard against alignment degradation
- Audits Sparse DeepSeekMoE routing entropy to prevent router collapse during RL reasoning
- Checkpoint persistence adheres strictly to project single-best schema with unrounded metrics
"""

import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs.base import ModelConfig
from configs.phase7_day35_grpo import Phase7GRPOConfig
from src.alignment.grpo import (
    compute_group_advantages,
    compute_reward,
    compute_token_logps,
    grpo_loss,
)
from src.alignment.trainer import audit_moe_routing
from src.data.phase7_day35_grpo_data import GRPODataset, collate_grpo_prompts
from src.model.phase7_day35_model import Phase7GRPOModel, _extract_logits
from src.training.checkpoint import CheckpointManager


# Backward-compatible alias
Phase7GRPOTrainingConfig = Phase7GRPOConfig


def _extract_clean_completion(
    seq_1d: torch.Tensor,
    start_pos: int,
    eos_token_id: int,
    pad_token_id: int,
    tokenizer: Optional[Any] = None,
) -> Tuple[List[int], str]:
    """Helper extracting clean completion token list and decoded text, stopping at EOS/pad."""
    comp_tokens = seq_1d[start_pos:].tolist()
    clean_tokens = []
    for t in comp_tokens:
        if t in (eos_token_id, pad_token_id):
            break
        clean_tokens.append(t)
    text = tokenizer.decode(clean_tokens) if (tokenizer is not None and clean_tokens) else ""
    return clean_tokens, text


class GRPOTrainer:
    """
    Group Relative Policy Optimization (GRPO) Trainer for Phase 7 Day 35.
    """

    def __init__(
        self,
        model: Phase7GRPOModel,
        config: Phase7GRPOConfig,
        train_dataset: Optional[GRPODataset] = None,
        val_dataset: Optional[GRPODataset] = None,
        base_val_loader: Optional[DataLoader] = None,
        tokenizer: Optional[Any] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        model_config: Optional[ModelConfig] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.base_val_loader = base_val_loader
        self.tokenizer = tokenizer
        self.checkpoint_manager = checkpoint_manager
        self.model_config = model_config

        # Device determination
        config_device = getattr(self.config, "device", None)
        if config_device is not None:
            self.device = torch.device(config_device)
        else:
            self.device = next(self.model.policy_model.parameters()).device

        self.model.to(self.device)

        # Mixed precision setup
        self.use_amp = getattr(self.config, "use_amp", True) and (self.device.type == "cuda")
        if self.use_amp:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))
            except Exception:
                self.scaler = torch.cuda.amp.GradScaler(enabled=(self.amp_dtype == torch.float16))
        else:
            self.amp_dtype = torch.float32
            self.scaler = None

        # Build optimizer strictly for trainable policy parameters
        from src.training.optimizer_base import build_adamw_optimizer
        self.optimizer, self.optim_metadata = build_adamw_optimizer(
            model=self.model.policy_model,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            device_type=self.device.type,
        )
        if self.optim_metadata["total_params"] == 0:
            raise ValueError("No trainable parameters found in policy model!")

        # Dataloaders
        pin_memory = (self.device.type == "cuda")
        if self.train_dataset is not None:
            drop_last = len(self.train_dataset) >= self.config.micro_batch_size
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=True,
                collate_fn=lambda b: collate_grpo_prompts(b, pad_token_id=self.config.pad_token_id),
                drop_last=drop_last,
                pin_memory=pin_memory,
            )
        else:
            self.train_loader = None

        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=False,
                collate_fn=lambda b: collate_grpo_prompts(b, pad_token_id=self.config.pad_token_id),
                drop_last=False,
                pin_memory=pin_memory,
            )
        else:
            self.val_loader = None

        self.best_metric = -float("inf")  # Maximize task accuracy (pass@1) or reward
        self.step = 0

    def get_lr(self, step: int) -> float:
        """Linear warmup followed by cosine annealing schedule."""
        warmup_steps = max(5, int(self.config.max_steps * 0.1))
        if step < warmup_steps:
            return self.config.learning_rate * (step + 1) / warmup_steps
        if step > self.config.max_steps:
            return self.config.min_lr
        decay_ratio = (step - warmup_steps) / max(1, (self.config.max_steps - warmup_steps))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.config.min_lr + coeff * (self.config.learning_rate - self.config.min_lr)

    def evaluate_grpo(self, max_batches: Optional[int] = None) -> Dict[str, float]:
        """
        Evaluates deterministic answer verification accuracy (pass@1), rewards,
        and format compliance on held-out validation prompts.
        """
        if self.val_loader is None or self.tokenizer is None:
            return {}

        prev_mode = self.model.policy_model.training
        self.model.policy_model.eval()
        batches = max_batches or self.config.eval_batches
        total_acc = 0.0
        total_format = 0.0
        total_reward = 0.0
        total_comp_len = 0
        total_eval_samples = 0

        try:
            with torch.no_grad():
                for i, batch in enumerate(self.val_loader):
                    if i >= batches:
                        break

                    ground_truths = batch["ground_truths"]
                    B = len(ground_truths)

                    unpadded = batch.get("unpadded_prompt_ids", None)
                    if unpadded is not None:
                        rollout_prompts = [p.to(self.device) if isinstance(p, torch.Tensor) else torch.tensor(p, dtype=torch.long, device=self.device) for p in unpadded]
                        comp_start_indices = [p.size(0) for p in rollout_prompts]
                        rollout_input = rollout_prompts
                    else:
                        prompt_ids = batch["prompt_ids"].to(self.device)
                        comp_start_indices = [prompt_ids.size(1)] * B
                        rollout_input = prompt_ids

                    # Greedy rollout (1 sample per prompt at temperature 0)
                    rollouts = self.model.generate_rollouts(
                        prompt_ids=rollout_input,
                        num_samples_per_prompt=1,
                        max_new_tokens=self.config.max_gen_tokens,
                        temperature=1e-5,
                        eos_token_id=self.config.eos_token_id,
                        pad_token_id=self.config.pad_token_id,
                    )

                    seqs = rollouts["sequences"]  # (B, S)

                    for b in range(B):
                        start_p = comp_start_indices[b]
                        clean_tokens, completion_text = _extract_clean_completion(
                            seq_1d=seqs[b],
                            start_pos=start_p,
                            eos_token_id=self.config.eos_token_id,
                            pad_token_id=self.config.pad_token_id,
                            tokenizer=self.tokenizer,
                        )
                        total_comp_len += len(clean_tokens)

                        rew_dict = compute_reward(
                            completion=completion_text,
                            ground_truth=ground_truths[b],
                            check_format=True,
                            format_weight=self.config.format_reward_weight,
                            acc_weight=self.config.acc_reward_weight,
                        )

                        total_acc += rew_dict["acc_reward"]
                        total_format += rew_dict["format_reward"]
                        total_reward += rew_dict["total_reward"]
                        total_eval_samples += 1
        finally:
            self.model.policy_model.train(prev_mode)

        if total_eval_samples == 0:
            return {}

        return {
            "val_pass@1": total_acc / total_eval_samples,
            "val_format_reward": total_format / total_eval_samples,
            "val_total_reward": total_reward / total_eval_samples,
            "val_mean_completion_len": total_comp_len / total_eval_samples,
            "val_samples_evaluated": total_eval_samples,
        }

    def evaluate_base_retention(self, max_batches: int = 5) -> Dict[str, float]:
        """Evaluates baseline language modeling loss to audit retention and guard against alignment tax."""
        if self.base_val_loader is None:
            return {}

        prev_mode = self.model.policy_model.training
        self.model.policy_model.eval()
        total_loss = 0.0
        count = 0

        try:
            with torch.no_grad():
                for i, batch in enumerate(self.base_val_loader):
                    if i >= max_batches:
                        break
                    if isinstance(batch, (tuple, list)):
                        x, y = batch[0].to(self.device), batch[1].to(self.device)
                    elif isinstance(batch, dict):
                        x, y = batch["input_ids"].to(self.device), batch["labels"].to(self.device)
                    else:
                        continue

                    out = self.model(x, targets=y)
                    loss = out[1] if isinstance(out, tuple) and len(out) > 1 else getattr(out, "loss", None)
                    if loss is None:
                        logits = out[0] if isinstance(out, (tuple, list)) else getattr(out, "logits", out)
                        if logits is not None and isinstance(logits, torch.Tensor) and logits.dim() == 3:
                            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                    if loss is not None:
                        total_loss += loss.item()
                        count += 1
        finally:
            self.model.policy_model.train(prev_mode)

        if count == 0:
            return {}

        mean_loss = total_loss / count
        return {
            "base_val_loss": mean_loss,
            "base_val_ppl": math.exp(min(20.0, mean_loss)),
        }

    def train_step(self, prompt_batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes one GRPO training micro-step:
        1. Sample G rollouts per prompt with behavior policy pi_old
        2. Decode completions and evaluate deterministic rewards
        3. Standardize group advantages with zero-variance protection
        4. Forward through policy model (with autograd) and reference model (frozen)
        5. Evaluate DeepSeekMath GRPO clipped loss and reference KL penalty
        """
        ground_truths = prompt_batch["ground_truths"]  # list of len B
        B = len(ground_truths)
        G = self.config.group_size
        N = B * G

        # Prefer unpadded prompt IDs for clean rollouts without left-pad pollution
        unpadded = prompt_batch.get("unpadded_prompt_ids", None)
        if unpadded is not None:
            rollout_prompts = [p.to(self.device) if isinstance(p, torch.Tensor) else torch.tensor(p, dtype=torch.long, device=self.device) for p in unpadded]
            comp_start_indices = [p.size(0) for p in rollout_prompts]
            rollout_input = rollout_prompts
        else:
            prompt_ids = prompt_batch["prompt_ids"].to(self.device)  # (B, P)
            P = prompt_ids.shape[1]
            comp_start_indices = [P] * B
            rollout_input = prompt_ids

        # 1. Autoregressive rollout generation under behavior policy pi_old
        rollout_dict = self.model.generate_rollouts(
            prompt_ids=rollout_input,
            num_samples_per_prompt=G,
            max_new_tokens=self.config.max_gen_tokens,
            temperature=self.config.temperature,
            top_k=getattr(self.config, "top_k", None),
            top_p=getattr(self.config, "top_p", None),
            eos_token_id=self.config.eos_token_id,
            pad_token_id=self.config.pad_token_id,
        )

        sequences = rollout_dict["sequences"]  # (N, S)
        completion_mask = rollout_dict["completion_mask"]  # (N, S)
        old_token_logps = rollout_dict["old_token_logps"]  # (N, S-1)
        shift_mask = rollout_dict["shift_mask"]  # (N, S-1)

        # 2. Decode text completions and compute deterministic rewards
        rewards_matrix = torch.zeros((B, G), dtype=torch.float32, device=self.device)
        acc_rewards_matrix = torch.zeros((B, G), dtype=torch.float32, device=self.device)
        format_rewards_matrix = torch.zeros((B, G), dtype=torch.float32, device=self.device)
        total_comp_tokens = 0

        for b in range(B):
            gt = ground_truths[b]
            start_p = comp_start_indices[b]
            for g in range(G):
                idx = b * G + g
                clean_tokens, text = _extract_clean_completion(
                    seq_1d=sequences[idx],
                    start_pos=start_p,
                    eos_token_id=self.config.eos_token_id,
                    pad_token_id=self.config.pad_token_id,
                    tokenizer=self.tokenizer,
                )
                total_comp_tokens += len(clean_tokens)
                rew = compute_reward(
                    completion=text,
                    ground_truth=gt,
                    check_format=True,
                    format_weight=self.config.format_reward_weight,
                    acc_weight=self.config.acc_reward_weight,
                    use_shaping=getattr(self.config, "use_reward_shaping", True),
                )
                rewards_matrix[b, g] = rew["total_reward"]
                acc_rewards_matrix[b, g] = rew["acc_reward"]
                format_rewards_matrix[b, g] = rew["format_reward"]

        # 3. Standardize group advantages
        advantages, zero_var_mask, group_means, group_stds = compute_group_advantages(
            rewards=rewards_matrix,
            epsilon=1e-4,
            min_variance_threshold=self.config.min_variance_threshold,
        )
        flat_advantages = advantages.view(-1)  # (N,)

        # 4. Forward through trainable policy model (with autograd graph)
        self.model.policy_model.train()
        policy_logits = _extract_logits(self.model(sequences))
        policy_token_logps, _ = compute_token_logps(
            logits=policy_logits,
            input_ids=sequences,
            completion_mask=completion_mask,
        )

        # 5. Forward through strictly frozen reference model
        with torch.no_grad():
            ref_logits = _extract_logits(self.model.forward_reference(sequences))
            ref_token_logps, _ = compute_token_logps(
                logits=ref_logits,
                input_ids=sequences,
                completion_mask=completion_mask,
            )

        # 6. Compute DeepSeekMath GRPO clipped loss and token KL penalty
        loss_dict = grpo_loss(
            policy_token_logps=policy_token_logps,
            old_token_logps=old_token_logps,
            reference_token_logps=ref_token_logps,
            advantages=flat_advantages,
            completion_mask=shift_mask,
            clip_eps=self.config.clip_eps,
            beta=self.config.beta,
        )

        return {
            "loss": loss_dict["loss"],
            "surrogate_loss": loss_dict["surrogate_loss"],
            "kl_div": loss_dict["kl_div"],
            "clip_fraction": loss_dict["clip_fraction"],
            "mean_ratio": loss_dict["mean_ratio"],
            "mean_reward": rewards_matrix.mean().item(),
            "mean_acc_reward": acc_rewards_matrix.mean().item(),
            "mean_format_reward": format_rewards_matrix.mean().item(),
            "mean_completion_len": total_comp_tokens / max(1, N),
            "zero_var_groups": zero_var_mask.sum().item(),
            "total_tokens": shift_mask.float().sum().item(),
        }

    def _evaluate_sft_loss(
        self,
        dataset: Any,
        max_examples: int = 20,
    ) -> float:
        """Evaluates cross-entropy loss on supervised reasoning completions."""
        from src.alignment.dataset import prepare_sft_pair

        if dataset is None or len(dataset) == 0:
            return 0.0

        prev_mode = self.model.policy_model.training
        self.model.policy_model.eval()

        class _MathPromptTemplate:
            def format_prompt(self, instruction: str) -> str:
                return instruction.strip()

        math_tmpl = _MathPromptTemplate()
        vocab_size = getattr(getattr(self.model.policy_model, "config", None), "vocab_size", None)
        pad_token_id = self.config.pad_token_id
        eos_token_id = self.config.eos_token_id
        if vocab_size is not None:
            if pad_token_id >= vocab_size:
                pad_token_id = 0
            if eos_token_id >= vocab_size:
                eos_token_id = 0

        total_loss = 0.0
        count = 0
        examples = dataset.examples if hasattr(dataset, "examples") else dataset
        n_eval = min(len(examples), max_examples)

        with torch.no_grad():
            for i in range(n_eval):
                ex = examples[i]
                sol = getattr(ex, "solution", None) or f"<think>\nLet's calculate: {getattr(ex, 'ground_truth', '')}\n</think>\n<answer>{getattr(ex, 'ground_truth', '')}</answer>"
                try:
                    pair = prepare_sft_pair(
                        prompt=getattr(ex, "prompt", ""),
                        response=sol,
                        tokenizer=self.tokenizer,
                        block_size=min(self.config.block_size, getattr(getattr(self.model.policy_model, "config", None), "block_size", 256)),
                        template=math_tmpl,
                        pad_token_id=pad_token_id,
                        eos_token_id=eos_token_id,
                    )
                except ValueError:
                    continue

                input_ids = pair["input_ids"].unsqueeze(0).to(self.device)
                labels = pair["labels"].unsqueeze(0).to(self.device)
                if vocab_size is not None:
                    input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
                    labels = torch.where((labels >= vocab_size) | (labels < -100), -100, labels)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    out = self.model.policy_model(input_ids)
                    logits = _extract_logits(out)
                    loss = torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                        ignore_index=-100,
                    )
                total_loss += loss.item()
                count += 1

        self.model.policy_model.train(prev_mode)
        return total_loss / max(1, count)

    def run_stage1_math_sft(
        self,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
        batch_size: Optional[int] = None,
        eval_interval: Optional[int] = None,
        save_checkpoint: Optional[bool] = None,
        force_retrain: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Stage 1: Pre-GRPO Math SFT Alignment on arithmetic reasoning dataset.
        Substantially transitions base policy from narrative/TinyStories distribution
        to arithmetic reasoning and structured XML tags (<think>...</think><answer>...</answer>).

        Key Behaviors:
        1. Checks for existing trained checkpoint in `checkpoints/{stage1_phase_tag}/best/`.
           If found and not force_retrain, reuses it immediately (skips redundant training).
        2. Trains with cosine decay, gradient clipping, and prompt loss masking.
        3. Saves best checkpoint strictly to `checkpoints/{stage1_phase_tag}/best/`
           (NEVER overwriting the base SFT model in `checkpoints/phase7_sft_moe`).
        4. Bitwise synchronizes and freezes the reference model upon completion.
        """
        from src.alignment.dataset import prepare_sft_pair

        stage1_tag = getattr(self.config, "stage1_phase_tag", "phase7_math_sft_moe")
        load_if_exists = getattr(self.config, "stage1_load_if_exists", True) and not force_retrain

        # 1. Fast-path: Check if Stage 1 checkpoint already exists in dedicated sync folder
        candidate_ckpt = None
        if self.checkpoint_manager is not None:
            dirs = self.checkpoint_manager._get_phase_dirs(stage1_tag)
            candidate = dirs["best"] / "best_model.pt"
            if candidate.exists():
                candidate_ckpt = candidate
        if candidate_ckpt is None:
            rel_candidate = Path("checkpoints") / stage1_tag / "best" / "best_model.pt"
            if rel_candidate.exists():
                candidate_ckpt = rel_candidate

        if candidate_ckpt is not None and load_if_exists:
            print("=" * 80)
            print(f"[STAGE 1 CHECKPOINT REUSED] Found trained Stage 1 Math SFT model at:\n  {candidate_ckpt}")
            print(f"                            Dedicated folder: checkpoints/{stage1_tag}/best/")
            print("=" * 80)
            payload = torch.load(candidate_ckpt, map_location=self.device)
            state = payload.get("model_state_dict", payload)
            self.model.policy_model.load_state_dict(state)
            self.model.reference_model.load_state_dict(state)
            self.model.reference_model.eval()
            for p in self.model.reference_model.parameters():
                p.requires_grad = False
            print("[OK] Stage 1 weights loaded into policy and bitwise cloned to reference model.")
            print("[OK] Base SFT model (phase7_sft_moe) is 100% untouched.")
            print("=" * 80)
            return [{"step": 0, "status": "loaded_from_checkpoint", "path": str(candidate_ckpt)}]

        # 2. Setup training parameters
        total_steps = steps or getattr(self.config, "stage1_sft_steps", getattr(self.config, "warmup_sft_steps", 300))
        sft_lr = lr or getattr(self.config, "stage1_sft_lr", getattr(self.config, "warmup_sft_lr", 2e-5))
        bsz = batch_size or getattr(self.config, "stage1_sft_batch_size", 4)
        eval_every = eval_interval or getattr(self.config, "stage1_eval_interval", 50)
        do_save = save_checkpoint if save_checkpoint is not None else getattr(self.config, "stage1_save_checkpoint", True)

        if total_steps <= 0 or self.train_dataset is None:
            return []

        print("=" * 80)
        print(f"Executing Stage 1: Math SFT Alignment ({total_steps} steps | LR: {sft_lr:.2e})")
        print(f"Dataset: {getattr(self.config, 'dataset_name', 'ChilleD/SVAMP')} | Batch: {bsz}")
        print(f"Dedicated Checkpoint Target: checkpoints/{stage1_tag}/best/")
        print("Adapting base policy from TinyStories narrative distribution to arithmetic reasoning...")
        print("=" * 80)

        trainable_params = [p for p in self.model.policy_model.parameters() if p.requires_grad]
        warmup_opt = torch.optim.AdamW(trainable_params, lr=sft_lr, weight_decay=0.01, betas=(0.9, 0.95))

        self.model.policy_model.train()
        self.model.reference_model.eval()

        vocab_size = getattr(getattr(self.model.policy_model, "config", None), "vocab_size", None)
        pad_token_id = self.config.pad_token_id
        eos_token_id = self.config.eos_token_id
        if vocab_size is not None:
            if pad_token_id >= vocab_size:
                pad_token_id = 0
            if eos_token_id >= vocab_size:
                eos_token_id = 0

        warmup_history = []
        n_examples = len(self.train_dataset)
        rng = random.Random(42)
        indices = list(range(n_examples))

        running_loss = 0.0
        running_count = 0
        best_val_loss = float("inf")
        t_start = time.time()
        warmup_steps = max(5, int(total_steps * 0.1))

        class _MathPromptTemplate:
            def format_prompt(self, instruction: str) -> str:
                return instruction.strip()

        math_tmpl = _MathPromptTemplate()

        for step in range(total_steps):
            # Dynamic learning rate: linear warmup + cosine decay
            if step < warmup_steps:
                curr_lr = sft_lr * (step + 1) / warmup_steps
            else:
                decay_ratio = (step - warmup_steps) / max(1, (total_steps - warmup_steps))
                coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
                min_sft_lr = sft_lr * 0.1
                curr_lr = min_sft_lr + coeff * (sft_lr - min_sft_lr)

            for g in warmup_opt.param_groups:
                g["lr"] = curr_lr

            batch_pairs = []
            attempts = 0
            while len(batch_pairs) < bsz and attempts < bsz * 5:
                attempts += 1
                idx = rng.choice(indices)
                ex = self.train_dataset.examples[idx]
                sol = getattr(ex, "solution", None) or f"<think>\nLet's calculate: {getattr(ex, 'ground_truth', '')}\n</think>\n<answer>{getattr(ex, 'ground_truth', '')}</answer>"
                try:
                    pair = prepare_sft_pair(
                        prompt=ex.prompt,
                        response=sol,
                        tokenizer=self.tokenizer,
                        block_size=min(self.config.block_size, getattr(getattr(self.model.policy_model, "config", None), "block_size", 256)),
                        template=math_tmpl,
                        pad_token_id=pad_token_id,
                        eos_token_id=eos_token_id,
                    )
                    batch_pairs.append(pair)
                except ValueError:
                    continue

            if not batch_pairs:
                continue

            input_ids = torch.stack([p["input_ids"] for p in batch_pairs]).to(self.device)
            labels = torch.stack([p["labels"] for p in batch_pairs]).to(self.device)
            if vocab_size is not None:
                input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
                labels = torch.where((labels >= vocab_size) | (labels < -100), -100, labels)

            warmup_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model.policy_model(input_ids)
                logits = _extract_logits(out)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                )

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(warmup_opt)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                self.scaler.step(warmup_opt)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                warmup_opt.step()

            loss_val = loss.item()
            running_loss += loss_val
            running_count += 1

            # Periodic logging
            log_interval = getattr(self.config, "log_interval_steps", 10)
            if (step + 1) % log_interval == 0 or step == total_steps - 1:
                avg_loss = running_loss / max(1, running_count)
                dur = time.time() - t_start
                print(
                    f"Stage 1 SFT Step {step + 1:3d}/{total_steps:3d} | "
                    f"Loss: {avg_loss:6.4f} | "
                    f"LR: {curr_lr:.2e} | "
                    f"Elapsed: {dur:.1f}s"
                )
                warmup_history.append({"step": step + 1, "sft_loss": avg_loss, "lr": curr_lr})
                running_loss = 0.0
                running_count = 0

            # Periodic validation evaluation & single-best checkpointing
            if ((step + 1) % eval_every == 0) or (step == total_steps - 1):
                val_eval_loss = self._evaluate_sft_loss(self.val_dataset, max_examples=20) if self.val_dataset else loss_val
                val_ppl = math.exp(min(20.0, val_eval_loss))
                print(
                    f"[Stage 1 Eval @ Step {step + 1:3d}] Val SFT Loss: {val_eval_loss:.4f} | "
                    f"Val PPL: {val_ppl:.2f}"
                )

                if val_eval_loss < best_val_loss:
                    best_val_loss = val_eval_loss
                    if self.checkpoint_manager is not None and do_save:
                        self.checkpoint_manager.save_best(
                            model=self.model.policy_model,
                            optimizer=warmup_opt,
                            step=step + 1,
                            val_loss=val_eval_loss,
                            phase_tag=stage1_tag,
                            config=self.model_config,
                            scaler=self.scaler,
                            metadata={
                                "phase_tag": stage1_tag,
                                "stage": "stage1_math_sft",
                                "step": step + 1,
                                "val_loss": round(val_eval_loss, 4),
                                "val_ppl": round(val_ppl, 2),
                                "dataset": getattr(self.config, "dataset_name", "ChilleD/SVAMP"),
                            },
                        )
                        print(f"         +-- [CHECKPOINT SAVED] Persisted best Stage 1 model to checkpoints/{stage1_tag}/best/")

        # Synchronize reference policy bitwise to the warmed model state
        self.model.reference_model.load_state_dict(self.model.policy_model.state_dict())
        self.model.reference_model.eval()
        for p in self.model.reference_model.parameters():
            p.requires_grad = False

        print("=" * 80)
        print(f"[OK] Stage 1 Math SFT Complete! Reference model bitwise synchronized.")
        print(f"     Best Val Loss: {best_val_loss:.4f} | Dedicated folder: checkpoints/{stage1_tag}/best/")
        print("=" * 80)
        return warmup_history

    # Symmetry alias for backward compatibility
    run_sft_warmup = run_stage1_math_sft

    def train(
        self,
        log_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Executes full GRPO training loop with gradient accumulation, evaluation, and telemetry."""
        if self.train_loader is None:
            raise ValueError("No train_dataset provided for training.")

        # Stage 1: Pre-GRPO SFT Alignment if configured
        stage1_steps = getattr(self.config, "stage1_sft_steps", getattr(self.config, "warmup_sft_steps", 0))
        if stage1_steps > 0:
            self.run_stage1_math_sft(steps=stage1_steps)

        print("=" * 80)
        print(f"Starting Phase 7 Day 35 Group Relative Policy Optimization ({self.config.phase_tag})")
        print(f"Group Size G: {self.config.group_size} | Beta: {self.config.beta} | Clip: {self.config.clip_eps}")
        print(f"Micro-Batch: {self.config.micro_batch_size} prompts | Accum: {self.config.grad_accum_steps}")
        print(f"Max Steps: {self.config.max_steps} | LR: {self.config.learning_rate:.2e} -> {self.config.min_lr:.2e}")
        print(f"Compute Device: {self.device}")
        print("=" * 80)

        train_iter = iter(self.train_loader)
        accum_steps = self.config.grad_accum_steps
        t0 = time.time()
        total_tokens_processed = 0

        for step in range(self.config.max_steps):
            self.step = step
            t_step_start = time.time()
            self.model.policy_model.train()
            self.model.reference_model.eval()

            lr = self.get_lr(step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)

            step_loss = 0.0
            step_reward = 0.0
            step_acc = 0.0
            step_comp_len = 0.0
            step_kl = 0.0
            step_clip = 0.0
            step_zero_var = 0
            step_tokens = 0

            for micro_step in range(accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.train_loader)
                    batch = next(train_iter)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    m = self.train_step(batch)
                    loss = m["loss"] / accum_steps

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                step_loss += m["loss"].item() / accum_steps
                step_reward += m["mean_reward"] / accum_steps
                step_acc += m["mean_acc_reward"] / accum_steps
                step_comp_len += m.get("mean_completion_len", 0.0) / accum_steps
                step_kl += m["kl_div"].item() / accum_steps
                step_clip += m["clip_fraction"].item() / accum_steps
                step_zero_var += m["zero_var_groups"]
                step_tokens += m["total_tokens"]

            total_tokens_processed += step_tokens
            step_elapsed = time.time() - t_step_start

            # Gradient clipping on trainable parameters
            trainable_params = [p for p in self.model.policy_model.parameters() if p.requires_grad]
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                norm = torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                norm = torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                self.optimizer.step()

            step_grad_norm = norm.item() if hasattr(norm, "item") else float(norm)

            # Periodic logging
            if step % self.config.log_interval_steps == 0 or step == self.config.max_steps - 1:
                tok_per_sec = step_tokens / max(1e-4, step_elapsed)
                print(
                    f"Step {step:4d}/{self.config.max_steps:4d} | "
                    f"Loss: {step_loss:7.4f} | "
                    f"Reward: {step_reward:6.3f} | "
                    f"Acc: {step_acc*100:5.1f}% | "
                    f"CompLen: {step_comp_len:4.1f} | "
                    f"KL: {step_kl:6.4f} | "
                    f"ZeroVar: {step_zero_var} | "
                    f"GradNorm: {step_grad_norm:6.3f} | "
                    f"LR: {lr:.2e}"
                )

                if log_callback is not None:
                    log_callback({
                        "step": step,
                        "loss": step_loss,
                        "reward": step_reward,
                        "acc": step_acc,
                        "comp_len": step_comp_len,
                        "kl": step_kl,
                        "clip_frac": step_clip,
                        "zero_var_groups": step_zero_var,
                        "grad_norm": step_grad_norm,
                        "tok_per_sec": tok_per_sec,
                        "lr": lr,
                    })

            # Evaluation and checkpoint saving
            if ((step + 1) % self.config.eval_interval_steps == 0) or ((step + 1) == self.config.max_steps):
                val_metrics = self.evaluate_grpo()
                base_metrics = self.evaluate_base_retention()

                val_acc = val_metrics.get("val_pass@1", 0.0)
                val_rew = val_metrics.get("val_total_reward", 0.0)

                print("-" * 80)
                print(f"[Evaluation @ Step {step + 1}] Val Pass@1: {val_acc*100:.2f}% | Val Reward: {val_rew:.4f}")
                if base_metrics:
                    print(f"                     Base Val Loss: {base_metrics.get('base_val_loss', 0.0):.4f} (PPL: {base_metrics.get('base_val_ppl', 0.0):.2f})")
                print("-" * 80)

                # Selection policy: maximize pass@1 accuracy, tie-break by total reward
                current_score = val_acc + 0.01 * val_rew
                if current_score > self.best_metric and self.checkpoint_manager is not None:
                    self.best_metric = current_score
                    meta = {
                        "phase_tag": self.config.phase_tag,
                        "step": step + 1,
                        "val_pass@1": val_acc,
                        "val_reward": val_rew,
                        "val_format_reward": val_metrics.get("val_format_reward", 0.0),
                        "selection_metric": "val_pass@1",
                        "unrounded_metric": float(val_acc),
                        "config": asdict(self.config),
                    }
                    if base_metrics:
                        meta.update(base_metrics)

                    # Save policy model checkpoint transactionally
                    save_model = self.model.policy_model
                    val_loss_base = base_metrics.get("base_val_loss", 0.0) if base_metrics else 0.0
                    self.checkpoint_manager.save_best(
                        model=save_model,
                        optimizer=self.optimizer,
                        step=step + 1,
                        val_loss=val_loss_base,
                        phase_tag=self.config.phase_tag,
                        config=self.model_config,
                        scaler=self.scaler,
                        metadata=meta,
                    )
                    print(f"[Checkpoint] New best model saved at step {step + 1} with Pass@1: {val_acc*100:.2f}%")

        print("=" * 80)
        print(f"GRPO Training Complete! Best Val Pass@1: {self.best_metric*100:.2f}%")
        print("=" * 80)

        return {
            "best_metric": self.best_metric,
            "final_step": self.config.max_steps,
        }

    def audit_routing(
        self,
        loader: Optional[DataLoader] = None,
        max_sequences: int = 100,
    ) -> List[Dict[str, Any]]:
        """Audits DeepSeekMoE routing distribution and entropy across all Transformer layers."""
        eval_loader = loader or self.val_loader
        if eval_loader is None:
            return []
        return audit_moe_routing(
            model=self.model.policy_model,
            data_loader=eval_loader,
            max_sequences=max_sequences,
            device=self.device,
        )


# Symmetry alias
TrainerPhase7Day35 = GRPOTrainer
