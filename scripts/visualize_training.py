"""
Universal Training Metrics Visualizer (scripts/visualize_training.py)

Generates publication-quality training curves and systems telemetry dashboards
for any GPT training phase (Phase 2 GPT-2 Baseline, Phase 3 Dynamics, Phase 4 Modern Dense, etc.).

Supports:
- Parsing execution logs directly from Jupyter notebooks (.ipynb)
- Ingesting structured step CSV files (step, train_loss, val_loss, lr, speed, vram)
- Plotting multi-phase comparative leaderboards from metrics_history.csv
- Saving high-res figures to docs/assets/ for embedding into Markdown documentation.

Usage:
    python scripts/visualize_training.py --phase phase2_gpt2_baseline
    python scripts/visualize_training.py --notebook path/to/notebook.ipynb --phase phase2_gpt2_baseline
    python scripts/visualize_training.py --all
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend for automation and CLI environments
import matplotlib.pyplot as plt
import numpy as np


class TrainingLogParser:
    """Extracts step metrics, evaluations, and telemetry from notebook outputs or log files."""

    STEP_REGEX = re.compile(
        r"Step\s+([\d,]+)\s+\|\s+Loss:\s+([\d\.]+)\s+\|\s+LR:\s+([\d\.e\+-]+)\s+\|\s+Speed:\s+([\d,]+)\s+tok/s\s+\|\s+VRAM(?:\s+Alloc)?:\s+([\d\.]+)\s*MB(?:\s*\(Res:\s*[\d\.]+MB\))?\s+\|\s+Elapsed:\s+([\d\.]+)m"
    )
    EVAL_REGEX = re.compile(
        r"-->\s+\[EVAL\s+@\s+step\s+([\d,]+)\]\s+Val\s+Loss:\s+([\d\.]+)\s+\|\s+Val\s+PPL:\s+([\d\.]+)"
    )

    @staticmethod
    def parse_text_lines(lines: List[str]) -> Tuple[List[Dict], List[Dict]]:
        train_steps = []
        eval_steps = []

        for line in lines:
            m_step = TrainingLogParser.STEP_REGEX.search(line)
            if m_step:
                train_steps.append({
                    "step": int(m_step.group(1).replace(",", "")),
                    "train_loss": float(m_step.group(2)),
                    "lr": float(m_step.group(3)),
                    "speed_tok_s": int(m_step.group(4).replace(",", "")),
                    "vram_mb": float(m_step.group(5)),
                    "elapsed_min": float(m_step.group(6)),
                })

            m_eval = TrainingLogParser.EVAL_REGEX.search(line)
            if m_eval:
                eval_steps.append({
                    "step": int(m_eval.group(1).replace(",", "")),
                    "val_loss": float(m_eval.group(2)),
                    "val_ppl": float(m_eval.group(3)),
                })

        return train_steps, eval_steps

    @classmethod
    def parse_notebook(cls, nb_path: Path) -> Tuple[List[Dict], List[Dict]]:
        if not nb_path.exists():
            raise FileNotFoundError(f"Notebook not found at: {nb_path}")

        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        all_lines = []

        for cell in nb_data.get("cells", []):
            if cell.get("cell_type") == "code":
                for output in cell.get("outputs", []):
                    lines = output.get("text", [])
                    if isinstance(lines, list):
                        all_lines.extend(lines)
                    elif isinstance(lines, str):
                        all_lines.extend(lines.splitlines(keepends=True))

        return cls.parse_text_lines(all_lines)


def export_steps_csv(train_steps: List[Dict], eval_steps: List[Dict], csv_path: Path):
    """Merges and exports step logs to a structured CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    eval_dict = {e["step"]: e for e in eval_steps}

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("step,train_loss,val_loss,val_ppl,lr,speed_tok_s,vram_mb,elapsed_min\n")
        for t in train_steps:
            s = t["step"]
            ev = eval_dict.get(s, {})
            vl = f"{ev['val_loss']:.4f}" if "val_loss" in ev else ""
            vp = f"{ev['val_ppl']:.2f}" if "val_ppl" in ev else ""
            f.write(
                f"{s},{t['train_loss']:.4f},{vl},{vp},{t['lr']:.6e},"
                f"{t['speed_tok_s']},{t['vram_mb']:.1f},{t['elapsed_min']:.2f}\n"
            )


def plot_training_dashboard(
    phase_tag: str,
    train_steps: List[Dict],
    eval_steps: List[Dict],
    output_png: Path,
    meta_info: Optional[Dict] = None,
):
    """
    Renders a unified 4-panel dashboard:
    1. Training & Validation Loss
    2. Validation Perplexity (PPL)
    3. Learning Rate Warmup & Cosine Decay
    4. Training Speed & Peak VRAM
    """
    output_png.parent.mkdir(parents=True, exist_ok=True)

    if not train_steps:
        print(f"[WARN] No training steps found to plot for {phase_tag}")
        return

    # Extract series
    steps = [t["step"] for t in train_steps]
    train_loss = [t["train_loss"] for t in train_steps]
    lrs = [t["lr"] for t in train_steps]
    speeds = [t["speed_tok_s"] for t in train_steps]
    vrams = [t["vram_mb"] for t in train_steps]

    eval_x = [e["step"] for e in eval_steps]
    eval_y = [e["val_loss"] for e in eval_steps]
    eval_ppl = [e["val_ppl"] for e in eval_steps]

    # Best evaluation model
    best_step, best_loss, best_ppl = None, None, None
    if eval_steps:
        best_eval = min(eval_steps, key=lambda x: x["val_loss"])
        best_step = best_eval["step"]
        best_loss = best_eval["val_loss"]
        best_ppl = best_eval["val_ppl"]

    # Rolling average of training loss for smoother visualization
    window = min(10, max(2, len(train_loss) // 20))
    train_smooth = np.convolve(train_loss, np.ones(window) / window, mode="valid")
    steps_smooth = steps[window - 1 :]

    # Set up matplotlib style
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axs = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.suptitle(
        f"Training & Validation Telemetry Dashboard: {phase_tag.upper()}\n"
        f"Best Val Loss: {best_loss:.4f} (PPL: {best_ppl:.2f}) @ Step {best_step:,} | Total Steps: {steps[-1]:,}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ----------------- PANEL 1: Loss Curves -----------------
    ax_loss = axs[0, 0]
    ax_loss.plot(steps, train_loss, color="#90CAF9", alpha=0.45, label="Train Loss (Raw)")
    ax_loss.plot(steps_smooth, train_smooth, color="#1E88E5", linewidth=2.0, label="Train Loss (Rolling Avg)")
    if eval_x:
        ax_loss.plot(eval_x, eval_y, color="#E53935", marker="o", markersize=6, linewidth=2.2, label="Val Loss (20 batches)")
    if best_step is not None:
        ax_loss.scatter(
            [best_step], [best_loss],
            color="#FFD700", s=220, zorder=6, edgecolors="#D32F2F", linewidths=1.8,
            marker="*", label=f"Best Model: {best_loss:.4f} (step {best_step:,})"
        )
        ax_loss.annotate(
            f"Best: {best_loss:.4f}",
            (best_step, best_loss),
            textcoords="offset points",
            xytext=(-20, 15),
            fontweight="bold",
            color="#C62828",
            arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.2),
        )

    ax_loss.set_title("Cross-Entropy Loss (Train vs. Validation)", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Steps", fontsize=10)
    ax_loss.set_ylabel("Loss", fontsize=10)
    ax_loss.set_ylim(bottom=max(0.5, min(train_loss) - 0.2))
    ax_loss.legend(loc="upper right", frameon=True)
    ax_loss.grid(True, linestyle="--", alpha=0.6)

    # ----------------- PANEL 2: Perplexity (PPL) -----------------
    ax_ppl = axs[0, 1]
    if eval_x:
        ax_ppl.plot(eval_x, eval_ppl, color="#8E24AA", marker="s", markersize=6, linewidth=2.0, label="Validation PPL")
        if best_step is not None:
            ax_ppl.scatter(
                [best_step], [best_ppl],
                color="#FFD700", s=200, zorder=6, edgecolors="#6A1B9A", linewidths=1.8,
                marker="*", label=f"Best PPL: {best_ppl:.2f}"
            )
            ax_ppl.annotate(
                f"PPL: {best_ppl:.2f}",
                (best_step, best_ppl),
                textcoords="offset points",
                xytext=(-15, 12),
                fontweight="bold",
                color="#6A1B9A",
                arrowprops=dict(arrowstyle="->", color="#6A1B9A", lw=1.2),
            )
        ax_ppl.set_title("Validation Perplexity: exp(Val Loss)", fontsize=12, fontweight="bold")
        ax_ppl.set_xlabel("Steps", fontsize=10)
        ax_ppl.set_ylabel("Perplexity", fontsize=10)
        ax_ppl.legend(loc="upper right", frameon=True)
        ax_ppl.grid(True, linestyle="--", alpha=0.6)

    # ----------------- PANEL 3: Learning Rate Schedule -----------------
    ax_lr = axs[1, 0]
    ax_lr.plot(steps, lrs, color="#43A047", linewidth=2.2, label="Cosine Annealing LR")
    ax_lr.set_title("Learning Rate Schedule (Warmup & Cosine Annealing)", fontsize=12, fontweight="bold")
    ax_lr.set_xlabel("Steps", fontsize=10)
    ax_lr.set_ylabel("Learning Rate", fontsize=10)
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_lr.legend(loc="upper right", frameon=True)
    ax_lr.grid(True, linestyle="--", alpha=0.6)

    # ----------------- PANEL 4: Training Speed & VRAM -----------------
    ax_speed = axs[1, 1]
    color_speed = "#FB8C00"
    ax_speed.plot(steps, speeds, color=color_speed, linewidth=1.8, label="Throughput (tokens/s)")
    ax_speed.set_title("Hardware Telemetry: Throughput & GPU Memory", fontsize=12, fontweight="bold")
    ax_speed.set_xlabel("Steps", fontsize=10)
    ax_speed.set_ylabel("Throughput (tokens/sec)", color=color_speed, fontsize=10)
    ax_speed.tick_params(axis="y", labelcolor=color_speed)
    ax_speed.grid(True, linestyle="--", alpha=0.6)

    ax_vram = ax_speed.twinx()
    color_vram = "#00ACC1"
    ax_vram.plot(steps, vrams, color=color_vram, linestyle="--", linewidth=1.8, label="Peak VRAM (MB)")
    ax_vram.set_ylabel("Peak VRAM (MB)", color=color_vram, fontsize=10)
    ax_vram.tick_params(axis="y", labelcolor=color_vram)

    # Combined legend for panel 4
    lines_1, labels_1 = ax_speed.get_legend_handles_labels()
    lines_2, labels_2 = ax_vram.get_legend_handles_labels()
    ax_speed.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right", frameon=True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_png, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved visualization dashboard to: {output_png}")


def auto_discover_and_visualize(phase_tag: str, output_dir: Path):
    """Auto-locates logs or notebooks for the given phase and generates visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check potential notebook locations
    candidates = [
        Path(f"notebooks/{phase_tag}/01_fresh_training.ipynb"),
        Path(f"../gpt-from-scratch-upload/notebooks/{phase_tag}/01_fresh_training.ipynb"),
        Path(f"notebooks/{phase_tag}/02_resume_training.ipynb"),
        Path(f"../gpt-from-scratch-upload/notebooks/{phase_tag}/02_resume_training.ipynb"),
    ]

    target_nb = None
    for cand in candidates:
        if cand.exists():
            # Check if this candidate actually has outputs
            try:
                d = json.loads(cand.read_text(encoding="utf-8"))
                has_outputs = any(len(c.get("outputs", [])) > 0 for c in d.get("cells", []))
                if has_outputs:
                    target_nb = cand
                    break
            except Exception:
                continue

    if target_nb is None:
        print(f"[ERROR] Could not find executed notebook with output logs for phase '{phase_tag}'")
        return False

    print(f"[DISCOVERED] Parsing training output from: {target_nb}")
    train_steps, eval_steps = TrainingLogParser.parse_notebook(target_nb)
    print(f"  • Extracted {len(train_steps)} step logs and {len(eval_steps)} evaluation checkpoints.")

    # 1. Export CSV
    csv_path = Path(f"logs/observations/{phase_tag}_steps.csv")
    export_steps_csv(train_steps, eval_steps, csv_path)
    print(f"[OK] Exported step metrics to: {csv_path}")

    # 2. Render and save PNG
    png_path = output_dir / f"{phase_tag}_curves.png"
    plot_training_dashboard(phase_tag, train_steps, eval_steps, png_path)
    return True


def plot_comparative_showdown(
    phase_a: str,
    phase_b: str,
    output_png: Path,
):
    """
    Renders a 4-panel cross-era comparative showdown between two completed phases.
    """
    csv_a = Path(f"logs/observations/{phase_a}_steps.csv")
    csv_b = Path(f"logs/observations/{phase_b}_steps.csv")

    if not csv_a.exists() or not csv_b.exists():
        print(f"[WARN] One or both step CSV files missing: {csv_a}, {csv_b}")
        return

    import csv
    def read_csv_data(path: Path):
        steps, train_loss, val_steps, val_loss, val_ppl, speed, vram = [], [], [], [], [], [], []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                s = int(r["step"])
                steps.append(s)
                train_loss.append(float(r["train_loss"]))
                if r.get("val_loss"):
                    val_steps.append(s)
                    val_loss.append(float(r["val_loss"]))
                    val_ppl.append(float(r["val_ppl"]))
                speed.append(float(r["speed_tok_s"]))
                vram.append(float(r["vram_mb"]))
        return {
            "steps": steps, "train_loss": train_loss,
            "val_steps": val_steps, "val_loss": val_loss, "val_ppl": val_ppl,
            "speed": speed, "vram": vram,
        }

    da = read_csv_data(csv_a)
    db = read_csv_data(csv_b)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axs = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.suptitle(
        f"Cross-Era Empirical Showdown: {phase_a.upper()} vs. {phase_b.upper()}\n"
        f"Comparing Convergence, Perplexity, and Systems Efficiency on TinyStories",
        fontsize=14, fontweight="bold", y=0.98
    )

    # Panel 1: Loss
    ax = axs[0, 0]
    ax.plot(da["steps"], da["train_loss"], color="#90CAF9", alpha=0.35, label=f"{phase_a} Train (raw)")
    ax.plot(db["steps"], db["train_loss"], color="#A5D6A7", alpha=0.35, label=f"{phase_b} Train (raw)")
    if da["val_steps"]:
        ax.plot(da["val_steps"], da["val_loss"], color="#1565C0", marker="o", linewidth=2.0, label=f"{phase_a} Val Loss")
    if db["val_steps"]:
        ax.plot(db["val_steps"], db["val_loss"], color="#2E7D32", marker="s", linewidth=2.0, label=f"{phase_b} Val Loss")
    ax.set_title("Cross-Entropy Loss Convergence", fontsize=12, fontweight="bold")
    ax.set_xlabel("Steps", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)

    # Panel 2: PPL
    ax = axs[0, 1]
    if da["val_steps"]:
        ax.plot(da["val_steps"], da["val_ppl"], color="#1565C0", marker="o", linewidth=2.0, label=f"{phase_a} PPL")
    if db["val_steps"]:
        ax.plot(db["val_steps"], db["val_ppl"], color="#2E7D32", marker="s", linewidth=2.0, label=f"{phase_b} PPL")
    ax.set_title("Validation Perplexity Decay: exp(Val Loss)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Steps", fontsize=10)
    ax.set_ylabel("Perplexity", fontsize=10)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)

    # Panel 3: Throughput
    ax = axs[1, 0]
    ax.plot(da["steps"], da["speed"], color="#1E88E5", linewidth=1.8, label=f"{phase_a} Throughput")
    ax.plot(db["steps"], db["speed"], color="#43A047", linewidth=1.8, label=f"{phase_b} Throughput")
    ax.set_title("Training Throughput (tokens/second)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Steps", fontsize=10)
    ax.set_ylabel("Throughput (tok/s)", fontsize=10)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)

    # Panel 4: Peak VRAM
    ax = axs[1, 1]
    ax.plot(da["steps"], da["vram"], color="#0288D1", linewidth=1.8, label=f"{phase_a} VRAM")
    ax.plot(db["steps"], db["vram"], color="#388E3C", linewidth=1.8, label=f"{phase_b} VRAM")
    ax.set_title("Peak VRAM Consumption (MB)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Steps", fontsize=10)
    ax.set_ylabel("VRAM (MB)", fontsize=10)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved comparative showdown plot to: {output_png}")


def main():
    parser = argparse.ArgumentParser(description="Universal GPT Training Visualizer")
    parser.add_argument("--phase", type=str, default="phase2_gpt2_baseline", help="Phase tag to visualize")
    parser.add_argument("--notebook", type=str, default=None, help="Explicit notebook path")
    parser.add_argument("--output-dir", type=str, default="docs/assets", help="Directory to save generated plots")
    parser.add_argument("--all", action="store_true", help="Visualize all available phases")
    parser.add_argument("--compare", nargs=2, default=None, help="Two phases to compare (e.g. --compare phase2_gpt2_baseline phase3_training_dynamics)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)

    if args.compare:
        plot_comparative_showdown(args.compare[0], args.compare[1], out_dir / f"{args.compare[0]}_vs_{args.compare[1]}.png")
    elif args.notebook:
        nb_path = Path(args.notebook)
        train_steps, eval_steps = TrainingLogParser.parse_notebook(nb_path)
        png_path = out_dir / f"{args.phase}_curves.png"
        csv_path = Path(f"logs/observations/{args.phase}_steps.csv")
        export_steps_csv(train_steps, eval_steps, csv_path)
        plot_training_dashboard(args.phase, train_steps, eval_steps, png_path)
    elif args.all:
        for phase in ["phase2_gpt2_baseline", "phase3_training_dynamics", "phase4_modern_dense", "phase6_deepseek_moe"]:
            try:
                auto_discover_and_visualize(phase, out_dir)
            except Exception as e:
                print(f"[SKIP] Phase {phase}: {e}")
        # Automatically generate comparative plot if Phase 2 and 3 exist
        p2_csv = Path("logs/observations/phase2_gpt2_baseline_steps.csv")
        p3_csv = Path("logs/observations/phase3_training_dynamics_steps.csv")
        if p2_csv.exists() and p3_csv.exists():
            plot_comparative_showdown("phase2_gpt2_baseline", "phase3_training_dynamics", out_dir / "phase2_vs_phase3_comparative.png")
    else:
        auto_discover_and_visualize(args.phase, out_dir)


if __name__ == "__main__":
    main()
