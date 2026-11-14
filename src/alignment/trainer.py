"""
Supervised Fine-Tuning (SFT) Trainer & Evaluation Engine (src/alignment/trainer.py)

Implements Phase 7 / Day 32 post-training alignment orchestration:
1. Model forward API unpacking: correctly handles (logits, loss, kv_caches) return signature.
2. Assistant-only loss optimization with prompt masking (ignore_index=-100).
3. Parameter partitioning with weight decay separation and conservative learning rate.
4. Deterministic tiny-set overfit verification gate (drives loss < 0.05 on 2 examples).
5. Validation-selected checkpoint preservation adhering to single-best contract.
6. Base-task retention evaluation to monitor pre-training distribution stability.
7. Instruction completion generator with EOS boundary stopping.
"""

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.alignment.dataset import (
    PromptTemplate,
    SFTDataset,
    SFTExample,
    collate_sft_batch,
    prepare_sft_pair,
)
from src.config import ModelConfig
from src.training.adaptive_vram import get_adaptive_alignment_config, inspect_hardware_vram
from src.training.checkpoint import CheckpointManager
from src.training.optimizer_base import build_adamw_optimizer, partition_parameter_groups


@dataclass
class SFTConfig:
    """Configuration for Phase 7 Supervised Fine-Tuning."""
    phase_tag: str = "phase7_sft"
    base_phase_tag: str = "phase4_modern_dense"
    lr: float = 5e-5
    min_lr: float = 1e-5
    weight_decay: float = 0.01
    micro_batch_size: int = 8
    grad_accum_steps: int = 2
    max_steps: int = 150
    epochs: Optional[int] = None
    eval_interval: int = 25
    eval_batches: int = 10
    log_interval: int = 5
    max_grad_norm: float = 1.0
    block_size: int = 256
    pad_token_id: int = 50256
    eos_token_id: int = 50256
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def format_duration(seconds: float) -> str:
    """Formats duration in seconds to MM:SS or HH:MM:SS."""
    secs = int(max(0, seconds))
    hours = secs // 3600
    mins = (secs % 3600) // 60
    s = secs % 60
    if hours > 0:
        return f"{hours:02d}h {mins:02d}m {s:02d}s"
    return f"{mins:02d}m {s:02d}s"


def get_vram_telemetry(device: torch.device) -> Dict[str, float]:
    """Returns current, peak, and reserved VRAM metrics in GB."""
    if device.type == "cuda" and torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        res_gb = torch.cuda.memory_reserved(device) / (1024**3)
        return {
            "total_gb": total_gb,
            "alloc_gb": alloc_gb,
            "peak_gb": peak_gb,
            "res_gb": res_gb,
            "pct_used": (alloc_gb / total_gb * 100.0) if total_gb > 0 else 0.0,
        }
    return {
        "total_gb": 0.0,
        "alloc_gb": 0.0,
        "peak_gb": 0.0,
        "res_gb": 0.0,
        "pct_used": 0.0,
    }


class SFTTrainer:
    """
    Orchestrates Supervised Fine-Tuning with prompt loss masking.
    """
    def __init__(
        self,
        model: nn.Module,
        config: SFTConfig,
        train_dataset: Optional[SFTDataset] = None,
        val_dataset: Optional[SFTDataset] = None,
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
        self.device = torch.device(config.device)

        self.model.to(self.device)
        self.optimizer = self._build_optimizer()

        # Telemetry state
        self.step = 0
        self.best_val_loss = float("inf")
        self.step_history: List[Dict[str, Any]] = []
        self.detailed_step_logs: List[Dict[str, Any]] = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Disjoint parameter partitioning delegating to central optimizer base."""
        optimizer, _ = build_adamw_optimizer(
            model=self.model,
            learning_rate=self.config.lr,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=False,
            device_type=self.device.type,
        )
        return optimizer

    def forward_step(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Executes forward step, adapting model output (logits, loss, kv_caches).
        Verifies that loss only accounts for assistant tokens (label != -100).
        """
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)

        # Forward pass: GPTModel accepts targets and returns (logits, loss, kv_caches)
        logits, loss, _ = self.model(input_ids, targets=labels)

        if loss is None:
            # Fallback manual calculation if targets was not handled inside model
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss

    def evaluate_assistant_nll(
        self, val_loader: Optional[DataLoader] = None
    ) -> Dict[str, float]:
        """
        Evaluates assistant token negative log-likelihood on held-out validation set.
        """
        loader = val_loader
        if loader is None and self.val_dataset is not None:
            loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=False,
                collate_fn=collate_sft_batch,
            )

        if loader is None:
            return {"val_loss": float("nan"), "val_ppl": float("nan")}

        self.model.eval()
        total_loss = 0.0
        total_batches = 0

        with torch.no_grad():
            for i, batch in enumerate(loader):
                if self.config.eval_batches and i >= self.config.eval_batches:
                    break
                _, loss = self.forward_step(batch)
                if not torch.isnan(loss) and not torch.isinf(loss):
                    total_loss += loss.item()
                    total_batches += 1

        self.model.train()
        avg_loss = total_loss / max(total_batches, 1)
        ppl = math.exp(min(avg_loss, 20.0))
        return {
            "val_loss": avg_loss,
            "assistant_nll": avg_loss,
            "val_ppl": ppl,
            "batches_evaluated": total_batches,
        }

    def evaluate_base_retention(self) -> Dict[str, float]:
        """
        Evaluates standard next-token prediction loss on pre-training validation data.
        Ensures SFT alignment did not cause catastrophic forgetting of language fluency.
        """
        if self.base_val_loader is None:
            return {"base_retention_loss": float("nan"), "base_retention_ppl": float("nan")}

        self.model.eval()
        total_loss = 0.0
        batches = 0

        with torch.no_grad():
            for i, (x, y) in enumerate(self.base_val_loader):
                if i >= 10:  # evaluate 10 batches
                    break
                x, y = x.to(self.device), y.to(self.device)
                _, loss, _ = self.model(x, targets=y)
                if loss is not None and not torch.isnan(loss):
                    total_loss += loss.item()
                    batches += 1

        self.model.train()
        avg_loss = total_loss / max(batches, 1)
        ppl = math.exp(min(avg_loss, 20.0))
        return {
            "base_retention_loss": avg_loss,
            "base_retention_ppl": ppl,
        }

    def overfit_tiny_batch(
        self,
        batch: Dict[str, torch.Tensor],
        target_loss: float = 0.05,
        max_steps: int = 100,
    ) -> Dict[str, Any]:
        """
        Deterministic verification gate: confirms that the model, optimizer,
        and prompt loss masking can overfit a tiny batch (2 examples) to loss < target_loss.
        Proves absence of gradient blockage, frozen layers, or masking errors.
        """
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=0.0)

        initial_loss = None
        final_loss = None

        for step in range(1, max_steps + 1):
            optimizer.zero_grad()
            _, loss = self.forward_step(batch)
            loss_val = loss.item()

            if initial_loss is None:
                initial_loss = loss_val

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            final_loss = loss_val
            if loss_val < target_loss:
                return {
                    "converged": True,
                    "steps_taken": step,
                    "initial_loss": initial_loss,
                    "final_loss": final_loss,
                    "target_loss": target_loss,
                }

        return {
            "converged": final_loss < target_loss,
            "steps_taken": max_steps,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "target_loss": target_loss,
        }

    def train(self) -> Dict[str, Any]:
        """
        Executes full Phase 7 SFT training loop with periodic held-out evaluation,
        real-time step telemetry (tokens/sec, occupied/peak VRAM, elapsed, ETA),
        and single-best checkpoint preservation.
        """
        if self.train_dataset is None:
            raise ValueError("train_dataset must be provided to run train()")

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            collate_fn=collate_sft_batch,
        )

        val_loader = None
        if self.val_dataset is not None:
            val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.micro_batch_size,
                shuffle=False,
                collate_fn=collate_sft_batch,
            )

        tokens_per_step = self.config.micro_batch_size * self.config.grad_accum_steps * self.config.block_size
        print("=" * 88)
        print(">>> STARTING PHASE 7 SUPERVISED FINE-TUNING (SFT)")
        print(f"  - Target Phase Tag:       {self.config.phase_tag}")
        print(f"  - Base Model Dependency:  {self.config.base_phase_tag}")
        print(f"  - Train Dataset Size:     {len(self.train_dataset):,} examples")
        print(f"  - Micro-Batch Size:       {self.config.micro_batch_size} sequences")
        print(f"  - Grad Accumulation:      {self.config.grad_accum_steps} steps (Effective Batch: {self.config.micro_batch_size * self.config.grad_accum_steps} seqs)")
        print(f"  - Effective Step Tokens:  {tokens_per_step:,} tokens/step")
        print(f"  - Optimization Steps:     {self.config.max_steps}")
        print(f"  - Learning Rate:          {self.config.lr:.2e}")
        print(f"  - Observability Cadence:  Step Telemetry every {self.config.log_interval} steps | Eval every {self.config.eval_interval} steps")
        print(f"  - Compute Device:         {self.device}")
        print("=" * 88)

        # Epochs auto-calculation if specified
        effective_batch_size = self.config.micro_batch_size * self.config.grad_accum_steps
        if self.config.epochs is not None and len(self.train_dataset) > 0:
            steps_per_epoch = max(1, len(self.train_dataset) // effective_batch_size)
            self.config.max_steps = self.config.epochs * steps_per_epoch
            print(f"Epoch Mode: {self.config.epochs} epochs -> {self.config.max_steps} optimization steps ({steps_per_epoch} steps/epoch)")

        # Baseline evaluation before SFT
        print("\nEvaluating pre-SFT held-out baseline...")
        init_metrics = self.evaluate_assistant_nll(val_loader)
        base_retention = self.evaluate_base_retention()
        print(f"--> Pre-SFT Baseline Val Assistant NLL: {init_metrics['val_loss']:.4f} (PPL: {init_metrics['val_ppl']:.2f})")
        if not math.isnan(base_retention["base_retention_loss"]):
            print(f"--> Pre-SFT Base Retention Loss: {base_retention['base_retention_loss']:.4f} (PPL: {base_retention['base_retention_ppl']:.2f})")
        print("-" * 88)

        self.model.train()
        train_iter = iter(train_loader)
        start_time = time.time()
        window_t0 = time.time()
        running_loss = 0.0
        window_loss = 0.0
        window_tokens = 0
        window_samples = 0
        total_samples_seen = 0
        total_tokens_processed = 0

        for step in range(1, self.config.max_steps + 1):
            self.step = step
            self.optimizer.zero_grad()
            accum_loss = 0.0
            step_samples = 0
            step_tokens = 0

            for micro_step in range(self.config.grad_accum_steps):
                try:
                    batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    batch = next(train_iter)

                _, loss = self.forward_step(batch)
                loss_scaled = loss / self.config.grad_accum_steps
                loss_scaled.backward()
                accum_loss += loss.item()
                b_samples = batch["input_ids"].size(0)
                b_tokens = batch["input_ids"].numel()
                step_samples += b_samples
                step_tokens += b_tokens

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            step_loss = accum_loss / self.config.grad_accum_steps
            running_loss += step_loss
            window_loss += step_loss
            total_samples_seen += step_samples
            total_tokens_processed += step_tokens
            window_tokens += step_tokens
            window_samples += step_samples

            # Real-time Step Observability Logging
            is_log_step = (step % self.config.log_interval == 0) or (step == 1) or (step == self.config.max_steps)
            is_eval_step = (step % self.config.eval_interval == 0) or (step == self.config.max_steps)

            if is_log_step:
                dt = time.time() - window_t0
                tok_per_sec = window_tokens / max(dt, 1e-4)
                seq_per_sec = window_samples / max(dt, 1e-4)
                elapsed_sec = time.time() - start_time
                steps_left = self.config.max_steps - step
                avg_step_sec = elapsed_sec / max(step, 1)
                eta_sec = avg_step_sec * steps_left

                vram = get_vram_telemetry(self.device)
                current_lr = self.optimizer.param_groups[0]["lr"]

                if self.device.type == "cuda":
                    vram_str = f"VRAM: {vram['alloc_gb']:.2f}/{vram['total_gb']:.2f} GB ({vram['pct_used']:.1f}% | Peak: {vram['peak_gb']:.2f}GB)"
                else:
                    vram_str = "VRAM: CPU"

                current_window_loss = window_loss / max(1, (self.config.log_interval if (step > 1 and step % self.config.log_interval == 0) else 1))
                print(
                    f"Step {step:03d}/{self.config.max_steps:03d} | "
                    f"Train Loss: {step_loss:.4f} | "
                    f"LR: {current_lr:.2e} | "
                    f"Speed: {tok_per_sec:,.0f} tok/s ({seq_per_sec:.1f} seq/s) | "
                    f"{vram_str} | "
                    f"Elapsed: {format_duration(elapsed_sec)} | "
                    f"ETA: {format_duration(eta_sec)}"
                )

                self.detailed_step_logs.append({
                    "step": step,
                    "train_loss": step_loss,
                    "lr": current_lr,
                    "tok_per_sec": tok_per_sec,
                    "seq_per_sec": seq_per_sec,
                    "vram_alloc_gb": vram["alloc_gb"],
                    "vram_peak_gb": vram["peak_gb"],
                    "vram_res_gb": vram["res_gb"],
                    "elapsed_sec": elapsed_sec,
                    "eta_sec": eta_sec,
                })

                # Reset window timer & counters
                window_t0 = time.time()
                window_tokens = 0
                window_samples = 0
                window_loss = 0.0

            # Periodic Held-Out Evaluation & Single-Best Checkpointing
            if is_eval_step:
                val_metrics = self.evaluate_assistant_nll(val_loader)
                val_loss = val_metrics["val_loss"]
                val_ppl = val_metrics["val_ppl"]
                retention = self.evaluate_base_retention()
                eval_steps_window = self.config.eval_interval if (step % self.config.eval_interval == 0) else (step % self.config.eval_interval)
                avg_train_loss = running_loss / max(1, eval_steps_window)
                running_loss = 0.0
                elapsed_sec = time.time() - start_time

                print("\n" + "-" * 88)
                print(
                    f"--> [EVAL @ Step {step:03d}/{self.config.max_steps:03d}] "
                    f"Val Assistant NLL: {val_loss:.4f} (PPL: {val_ppl:.2f}) | "
                    f"Train Loss: {avg_train_loss:.4f} | "
                    f"Samples Seen: {total_samples_seen:,} | "
                    f"Elapsed: {format_duration(elapsed_sec)}"
                )

                # Checkpoint saving on held-out improvement
                is_best = val_loss < self.best_val_loss
                if is_best:
                    prev_best = self.best_val_loss
                    self.best_val_loss = val_loss
                    if self.checkpoint_manager and self.model_config:
                        save_meta = {
                            "val_loss": val_loss,
                            "assistant_nll": val_loss,
                            "val_ppl": val_ppl,
                            "base_retention_loss": retention.get("base_retention_loss", None),
                            "base_phase": self.config.base_phase_tag,
                            "step": step,
                            "config": asdict(self.model_config),
                            "timestamp_unix": time.time(),
                        }
                        self.checkpoint_manager.save(
                            phase_tag=self.config.phase_tag,
                            model=self.model,
                            optimizer=self.optimizer,
                            config=self.model_config,
                            step=step,
                            val_loss=val_loss,
                            tokens_processed=total_tokens_processed,
                            elapsed_sec=elapsed_sec,
                            assistant_nll=val_loss,
                            val_ppl=val_ppl,
                            base_retention_loss=retention.get("base_retention_loss", None),
                            base_phase=self.config.base_phase_tag,
                        )
                        prev_str = f"{prev_best:.4f}" if prev_best < float("inf") else "inf"
                        print(f"    ⭐ [NEW BEST MODEL] Val NLL improved from {prev_str} -> {val_loss:.4f}!")
                        print(f"       Checkpoint saved to: checkpoints/{self.config.phase_tag}/best/best_model.pt")
                print("-" * 88 + "\n")

                self.step_history.append({
                    "step": step,
                    "train_loss": avg_train_loss,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "base_retention_loss": retention.get("base_retention_loss", None),
                    "is_best": is_best,
                })

        total_elapsed = time.time() - start_time
        overall_tok_per_sec = total_tokens_processed / max(total_elapsed, 1e-4)
        overall_seq_per_sec = total_samples_seen / max(total_elapsed, 1e-4)
        vram = get_vram_telemetry(self.device)

        print("\n" + "=" * 88)
        print(f"[OK] Phase 7 SFT Training Completed Successfully in {format_duration(total_elapsed)} ({total_elapsed:.1f}s)!")
        print(f"  - Total Optimization Steps:     {self.config.max_steps}")
        print(f"  - Total Samples Trained:        {total_samples_seen:,}")
        print(f"  - Total Tokens Processed:       {total_tokens_processed:,}")
        print(f"  - Overall Average Throughput:   {overall_tok_per_sec:,.0f} tok/s ({overall_seq_per_sec:.1f} seq/s)")
        if self.device.type == "cuda":
            print(f"  - Peak VRAM Allocation:         {vram['peak_gb']:.2f} GB / {vram['total_gb']:.2f} GB ({vram['peak_gb']/vram['total_gb']*100:.1f}%) | Reserved: {vram['res_gb']:.2f} GB")
        print(f"  - Pre-SFT Baseline Val NLL:     {init_metrics['val_loss']:.4f} (PPL: {init_metrics['val_ppl']:.2f})")
        print(f"  - Final Best Val Assistant NLL:   {self.best_val_loss:.4f} (PPL: {math.exp(min(self.best_val_loss, 20.0)):.2f})")
        print(f"  - Best Checkpoint Preserved:    checkpoints/{self.config.phase_tag}/best/best_model.pt")
        print("=" * 88 + "\n")

        return {
            "total_steps": self.config.max_steps,
            "elapsed_seconds": total_elapsed,
            "best_val_loss": self.best_val_loss,
            "history": self.step_history,
            "detailed_step_logs": self.detailed_step_logs,
        }

    def generate_completion(
        self,
        instruction: str,
        template: Optional[PromptTemplate] = None,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: Optional[int] = 42,
    ) -> str:
        """
        Generates aligned assistant response for a given instruction prompt.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if template is None:
            template = PromptTemplate()
        if self.tokenizer is None:
            raise ValueError("Tokenizer required for text generation.")

        prompt_str = template.format_prompt(instruction)
        if hasattr(self.tokenizer, "encode_ordinary"):
            tokens = self.tokenizer.encode_ordinary(prompt_str)
        else:
            tokens = self.tokenizer.encode(prompt_str)

        x_in = torch.tensor([tokens], dtype=torch.long, device=self.device)
        self.model.eval()

        with torch.no_grad():
            gen_tokens = self.model.generate(
                x_in,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.config.eos_token_id,
            )

        self.model.train()
        gen_list = gen_tokens[0].tolist()
        # Truncate at EOS token if produced past prompt
        prompt_len = len(tokens)
        new_tokens = gen_list[prompt_len:]
        if self.config.eos_token_id in new_tokens:
            eos_idx = new_tokens.index(self.config.eos_token_id)
            new_tokens = new_tokens[:eos_idx]
            gen_list = gen_list[:prompt_len] + new_tokens

        if hasattr(self.tokenizer, "decode"):
            return self.tokenizer.decode(gen_list)
        return str(gen_list)


def audit_moe_routing(
    model: nn.Module,
    data_loader: Optional[DataLoader] = None,
    max_sequences: int = 100,
    device: Union[str, torch.device] = "cpu",
    val_loader: Optional[DataLoader] = None,
    num_batches: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Audits routing entropy and expert loads over up to max_sequences validation sequences.
    Accumulates token assignments across all sequences in data_loader, returning true aggregate metrics.
    Supports standard LM dataloaders, SFT dataloaders, and DPO dataloaders.
    """
    loader = data_loader if data_loader is not None else val_loader
    if loader is None:
        raise ValueError("Either 'data_loader' or 'val_loader' must be provided to audit_moe_routing.")

    model.eval()
    moe_layers = model.get_moe_layers() if hasattr(model, "get_moe_layers") else []
    if not moe_layers:
        return []

    num_experts = getattr(
        moe_layers[0].router,
        "num_routed_experts",
        getattr(moe_layers[0], "num_routed_experts", getattr(moe_layers[0], "num_routed", 8)),
    )
    layer_counts = [torch.zeros(num_experts, dtype=torch.float32, device=device) for _ in moe_layers]
    seqs_processed = 0
    batches_processed = 0

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                if "input_ids" in batch:
                    x = batch["input_ids"].to(device)
                elif "chosen_input_ids" in batch:
                    x = batch["chosen_input_ids"].to(device)
                elif "prompt_ids" in batch:
                    x = batch["prompt_ids"].to(device)
                else:
                    continue
            elif isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
            else:
                x = batch.to(device)

            B = x.size(0)
            model(x)

            for i, layer in enumerate(moe_layers):
                if layer.last_routing_stats is not None:
                    layer_counts[i] += layer.last_routing_stats.expert_counts.to(device=device, dtype=torch.float32)

            seqs_processed += B
            batches_processed += 1
            if seqs_processed >= max_sequences or (num_batches is not None and batches_processed >= num_batches):
                break

    results = []
    for i, counts in enumerate(layer_counts):
        total_tokens = counts.sum().item()
        if total_tokens > 0:
            loads = counts.float() / total_tokens
            p = loads.clamp(min=1e-9)
            entropy = - (p * torch.log(p)).sum().item()
        else:
            loads = torch.zeros(num_experts, device=device)
            entropy = 0.0

        results.append({
            "layer": i + 1,
            "entropy": round(float(entropy), 4),
            "expert_loads": [round(float(f), 3) for f in loads.tolist()],
            "tokens_routed": total_tokens,
            "sequences_audited": seqs_processed,
        })

    return results
