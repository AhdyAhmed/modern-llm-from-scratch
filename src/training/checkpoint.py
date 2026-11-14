"""
Structured Checkpoint Manager & Phase Dependency Resolver (src/training/checkpoint.py)

Maintains a clean, clutter-free single-best checkpoint architecture:
checkpoints/
└── <phase_tag>/
    └── best/
        ├── best_model.pt          # Saved/overwritten ONLY when validation loss improves
        └── best_meta.json         # Human-readable metrics metadata
"""

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.config import ModelConfig


class CheckpointManager:
    """
    Manages structured, reliable checkpoint saving and resuming across project phases.
    Strictly saves ONLY the best-performing model (best_model.pt).
    Never creates latest or history folders.
    """

    def __init__(self, checkpoints_root: Union[str, Path], max_to_keep: int = 1, **kwargs):
        self.root = Path(checkpoints_root)
        self.max_to_keep = max_to_keep
        self.root.mkdir(parents=True, exist_ok=True)

    def _get_phase_dirs(self, phase_tag: str) -> Dict[str, Path]:
        if self.root.name == phase_tag:
            phase_dir = self.root
        else:
            phase_dir = self.root / phase_tag
        best_dir = phase_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        return {
            "root": phase_dir,
            "best": best_dir,
        }

    def clean_legacy_checkpoints(self, phase_tag: Optional[str] = None):
        """Removes any legacy 'latest' or 'history' folders to guarantee zero clutter."""
        targets = [self.root / phase_tag] if phase_tag else [p for p in self.root.iterdir() if p.is_dir()]
        for p_dir in targets:
            for folder_name in ("latest", "history"):
                sub = p_dir / folder_name
                if sub.exists() and sub.is_dir():
                    shutil.rmtree(sub, ignore_errors=True)

    def save_best(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        step: int = 0,
        val_loss: float = 0.0,
        phase_tag: Optional[str] = None,
        config: Optional[Any] = None,
        scaler: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Direct convenience method to save best checkpoint matching trainer contracts.
        """
        tag = phase_tag or (metadata.get("phase") if metadata else None) or self.root.name
        dirs = self._get_phase_dirs(tag)
        val_ppl = float(torch.exp(torch.tensor(min(20.0, val_loss))).item()) if val_loss is not None else None

        meta = {
            "phase_tag": tag,
            "step": step,
            "val_loss": round(val_loss, 4) if val_loss is not None else None,
            "val_ppl": round(val_ppl, 2) if val_ppl is not None else None,
            "timestamp_unix": time.time(),
            **(metadata or {}),
        }
        if config is not None:
            meta["config"] = config.__dict__ if hasattr(config, "__dict__") else config

        best_json = dirs["best"] / "best_meta.json"
        best_pt = dirs["best"] / "best_model.pt"

        checkpoint_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "config": config,
            "meta": meta,
        }
        torch.save(checkpoint_payload, best_pt)
        best_json.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        self.clean_legacy_checkpoints(tag)

        return {
            "is_best": True,
            "step": step,
            "val_loss": val_loss,
            "best_checkpoint": str(best_pt),
        }

    def save(
        self,
        phase_tag: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: ModelConfig,
        step: int,
        val_loss: float,
        tokens_processed: int,
        elapsed_sec: float,
        scaler: Optional[torch.amp.GradScaler] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Saves best_model.pt and best_meta.json ONLY when validation loss beats the existing record.
        Never creates history or latest folders.
        """
        dirs = self._get_phase_dirs(phase_tag)
        val_ppl = float(torch.exp(torch.tensor(min(20.0, val_loss))).item())

        meta = {
            "phase_tag": phase_tag,
            "step": step,
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "tokens_processed": tokens_processed,
            "elapsed_seconds": round(elapsed_sec, 1),
            "timestamp_unix": time.time(),
            "config": config.__dict__,
        }

        best_json = dirs["best"] / "best_meta.json"
        best_pt = dirs["best"] / "best_model.pt"
        is_best = False
        prev_best_loss = float("inf")

        if best_json.exists():
            try:
                prev_meta = json.loads(best_json.read_text(encoding="utf-8"))
                prev_best_loss = prev_meta.get("val_loss", float("inf"))
            except Exception:
                prev_best_loss = float("inf")

        if val_loss < prev_best_loss:
            is_best = True
            checkpoint_payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler else None,
                "config": config,
                "meta": meta,
            }
            torch.save(checkpoint_payload, best_pt)
            best_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Guarantee legacy folders are removed
        self.clean_legacy_checkpoints(phase_tag)

        return {
            "is_best": is_best,
            "step": step,
            "val_loss": val_loss,
            "best_checkpoint": str(best_pt) if (is_best or best_pt.exists()) else None,
        }

    def load_checkpoint(
        self,
        checkpoint_path: Path,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Loads model, optimizer, scaler, and metadata from a specific checkpoint file."""
        checkpoint_path = Path(checkpoint_path)
        assert checkpoint_path.exists(), f"Checkpoint not found: {checkpoint_path}"

        map_location = device or torch.device("cpu")
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)

        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer and "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"]:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scaler and "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"]:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        return checkpoint.get("meta", {})

    def load_best(
        self,
        phase_tag: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Loads the best-performing model checkpoint for a given phase."""
        best_pt = self.root / phase_tag / "best" / "best_model.pt"
        assert best_pt.exists(), f"No best checkpoint found for phase '{phase_tag}' at {best_pt}"
        return self.load_checkpoint(best_pt, model, optimizer, scaler, device)

    def load_latest(
        self,
        phase_tag: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Loads the best checkpoint (latest is deprecated and mapped directly to best)."""
        return self.load_best(phase_tag, model, optimizer, scaler, device)

    def resolve_dependency(
        self,
        dependent_phase_tag: str,
        prefer_best: bool = True,
    ) -> Path:
        """
        Resolves the best model checkpoint path from a preceding phase.
        Always returns phase_dir / 'best' / 'best_model.pt'.
        """
        phase_dir = self.root / dependent_phase_tag
        assert phase_dir.exists(), f"Dependent phase directory '{dependent_phase_tag}' does not exist in {self.root}"

        best_pt = phase_dir / "best" / "best_model.pt"
        if best_pt.exists():
            return best_pt

        raise FileNotFoundError(f"No best_model.pt checkpoint found in dependent phase '{dependent_phase_tag}'")

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """Scans and lists all organized checkpoints across all phases with summary metrics."""
        summary = []
        for phase_dir in sorted(self.root.iterdir()):
            if not phase_dir.is_dir():
                continue
            phase_tag = phase_dir.name
            best_meta_file = phase_dir / "best" / "best_meta.json"

            phase_info: Dict[str, Any] = {"phase_tag": phase_tag}
            if best_meta_file.exists():
                try:
                    phase_info["best"] = json.loads(best_meta_file.read_text(encoding="utf-8"))
                except Exception:
                    phase_info["best"] = None

            summary.append(phase_info)

        return summary
