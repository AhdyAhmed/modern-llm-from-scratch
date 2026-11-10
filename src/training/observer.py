"""
Telemetry & Empirical Experiment Observer (src/training/observer.py)

Tracks GPU VRAM, compute throughput (tokens/sec), training dynamics (loss & perplexity),
and generates structured Markdown reports and CSV metrics history for every milestone.
"""

import csv
import math
import time
from pathlib import Path
from typing import Dict, Optional

import torch


class ExperimentObserver:
    """Records empirical benchmarks, memory statistics, and generates observation logs."""

    def __init__(self, output_dir: Path, phase_tag: str):
        self.output_dir = Path(output_dir)
        self.phase_tag = phase_tag
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.start_time: Optional[float] = None
        self.tokens_processed: int = 0
        self.device_type: str = "cpu"

    def start_run(self, device: torch.device):
        self.device_type = device.type
        if self.device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        self.start_time = time.time()
        self.tokens_processed = 0

    def step(self, num_tokens: int):
        self.tokens_processed += num_tokens

    def record_step(
        self,
        step: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        val_ppl: Optional[float] = None,
        lr: Optional[float] = None,
        tokens_processed: Optional[int] = None,
        grad_norm: Optional[float] = None,
        speed_tok_s: Optional[float] = None,
        vram_mb: Optional[float] = None,
        elapsed_min: Optional[float] = None,
    ):
        """Appends step-level training dynamics to logs/observations/{phase_tag}_steps.csv."""
        csv_file = self.output_dir / f"{self.phase_tag}_steps.csv"
        file_exists = csv_file.exists()
        fieldnames = [
            "step",
            "train_loss",
            "val_loss",
            "val_ppl",
            "lr",
            "speed_tok_s",
            "vram_mb",
            "elapsed_min",
        ]
        row = {
            "step": step,
            "train_loss": f"{train_loss:.4f}" if train_loss is not None else "",
            "val_loss": f"{val_loss:.4f}" if val_loss is not None else "",
            "val_ppl": f"{val_ppl:.2f}" if val_ppl is not None else "",
            "lr": f"{lr:.6e}" if lr is not None else "",
            "speed_tok_s": f"{speed_tok_s:.1f}" if speed_tok_s is not None else "",
            "vram_mb": f"{vram_mb:.1f}" if vram_mb is not None else "",
            "elapsed_min": f"{elapsed_min:.2f}" if elapsed_min is not None else "",
        }
        with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def finalize_run(
        self,
        model: torch.nn.Module,
        val_loss: float,
        extra_metrics: Optional[Dict] = None,
    ) -> Dict:
        elapsed = max(1e-6, time.time() - (self.start_time or time.time()))
        tokens_per_sec = self.tokens_processed / elapsed
        peak_vram_mb = 0.0

        if self.device_type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        total_params = sum(p.numel() for p in model.parameters())
        val_ppl = math.exp(min(20.0, val_loss))

        summary = {
            "phase_tag": self.phase_tag,
            "device": self.device_type,
            "total_params": total_params,
            "tokens_processed": self.tokens_processed,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
        }
        if extra_metrics:
            summary.update(extra_metrics)

        # Write Markdown Observation Report
        md_file = self.output_dir / f"{self.phase_tag}.md"
        report_lines = [
            f"# Observation Report: {self.phase_tag}\n",
            "| Metric | Observed Value |",
            "| :--- | :--- |",
            f"| Device | `{summary['device']}` |",
            f"| Total Parameters | `{summary['total_params']:,}` |",
            f"| Validation Loss / Perplexity | `{summary['val_loss']:.4f}` / `{summary['val_ppl']:.2f}` |",
            f"| Training Throughput | `{summary['tokens_per_sec']:,} tokens/sec` |",
            f"| Peak GPU VRAM | `{summary['peak_vram_mb']:.2f} MB` |",
            f"| Elapsed Wall-Clock | `{summary['elapsed_seconds']:.2f} s` |",
        ]
        if extra_metrics:
            for k, v in extra_metrics.items():
                report_lines.append(f"| {k} | `{v}` |")

        md_file.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        summary["observation_file"] = str(md_file)

        # Append to CSV history
        csv_file = self.output_dir / "metrics_history.csv"
        file_exists = csv_file.exists()
        with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(summary)

        return summary
