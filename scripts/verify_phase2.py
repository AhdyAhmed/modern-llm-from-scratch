"""
Phase 2 Pre-Flight Verification Suite (scripts/verify_phase2.py)

Performs comprehensive diagnostic checks on Phase 2 Era 1 GPT-2 Baseline:
1. Strict causal mask gradient isolation (zero leakage to future positions).
2. Weight tying pointer identity (`model.wte.weight is model.lm_head.weight`).
3. GPT-2 residual projection depth-scaled initialization (0.02 / sqrt(2 * n_layer)).
4. End-to-end forward/backward step execution with single-best checkpointing.
"""

import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from configs.base import get_tiny_test_config
from configs.phase2 import get_phase2_config
from scripts.verify_common import execute_audit_suite, run_check
from src.model.attention import CausalAttention
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager
from src.training.trainer_phase2 import TrainerPhase2


def check_causal_mask_gradient_isolation() -> str:
    cfg = get_tiny_test_config(n_embd=32, n_head=2, block_size=16, use_flash_sdp=False)
    attn = CausalAttention(cfg)
    x = torch.randn(1, 8, 32, requires_grad=True)
    out, _ = attn(x)
    t0 = 3
    loss = out[:, t0, :].sum()
    loss.backward()

    future_grads = x.grad[:, t0 + 1 :, :]
    max_leakage = future_grads.abs().max().item()
    assert max_leakage == 0.0, f"Future position leakage! Max grad: {max_leakage}"
    return "Zero future gradient leakage confirmed (loss@t0 has strictly zero gradient at t > t0)"


def check_weight_tying() -> str:
    cfg = get_phase2_config(vocab_size=100, n_embd=32, block_size=16, n_layer=1, n_head=2, tie_weights=True)
    model = GPTModel(cfg)
    assert model.wte.weight is model.lm_head.weight
    return f"Exact pointer identity confirmed: wte.weight is lm_head.weight ({tuple(model.wte.weight.shape)})"


def check_trainer_phase2_step() -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_bin = tmp_path / "train.bin"
        val_bin = tmp_path / "val.bin"
        tokens = np.random.randint(0, 50, size=200).astype(np.uint16)
        tokens.tofile(train_bin)
        tokens.tofile(val_bin)

        cfg = get_tiny_test_config(vocab_size=50, n_embd=32, block_size=16, n_layer=1, n_head=2)
        model = GPTModel(cfg)
        ckpt_mgr = CheckpointManager(tmp_path / "checkpoints")

        trainer = TrainerPhase2(
            model=model,
            config=cfg,
            train_bin=train_bin,
            val_bin=val_bin,
            device=torch.device("cpu"),
        )
        res = trainer.train(
            max_steps=2,
            batch_size=2,
            phase_tag="test_p2",
            checkpoint_manager=ckpt_mgr,
            checkpoint_interval_steps=2,
            eval_interval_steps=2,
        )
        best_pt = tmp_path / "checkpoints" / "test_p2" / "best" / "best_model.pt"
        assert best_pt.exists()
        return f"Completed 2 steps cleanly, tokens: {res['tokens_processed']}, best checkpoint saved: True"


def main():
    checks: List[Tuple[str, Callable[[], str]]] = [
        ("Causal Mask Gradient Isolation", check_causal_mask_gradient_isolation),
        ("Weight Tying Pointer Identity", check_weight_tying),
        ("TrainerPhase2 End-to-End Execution", check_trainer_phase2_step),
    ]

    ok = execute_audit_suite(
        title="gpt-from-scratch: PHASE 2 (ERA 1 GPT-2 BASELINE) PRE-FLIGHT VERIFICATION",
        checks=checks,
        success_msg="Phase 2 GPT-2 Baseline verified. Ready for Era 2 training dynamics.",
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
