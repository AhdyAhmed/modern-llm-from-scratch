"""
Notebook Builder for Phase 7 Day 36: Capstone Showdown & Multi-Track Handoff
Generates `notebooks/phase7_alignment_and_reasoning/05_final_alignment_evaluation.ipynb`.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "phase7_alignment_and_reasoning" / "05_final_alignment_evaluation.ipynb"


def build_notebook():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 7: Post-Training Alignment — Day 36: Capstone Showdown & Reproducible Multi-Track Handoff\n",
                "\n",
                "### Architectural Milestone: Multi-Era Evolution & Multi-Track Alignment Capstone\n",
                "This notebook provides the consolidated Capstone Evaluation Suite for the `gpt-from-scratch` project.\n",
                "\n",
                "#### Core Evaluation Dimensions:\n",
                "1. **Track 1: Fluency & Base Language Modeling** (`roneneldan/TinyStories` test split) — Evaluates cross-entropy loss and validation perplexity (PPL), checking for alignment tax.\n",
                "2. **Track 2: Supervised Instruction Following** (`skeskinen/TinyStories-Instruct-hf` test split) — Evaluates prompt-masked assistant NLL and token accuracy.\n",
                "3. **Track 3: Direct Preference Optimization** (`tanquangduong/TinyStories_Preference` test split) — Evaluates pairwise preference accuracy and implicit reward margin separation.\n",
                "4. **Track 4: Verifiable Mathematical Reasoning** (`openai/gsm8k` & `ChilleD/SVAMP` test split) — Evaluates Pass@1 accuracy using deterministic regex verification and structured `<think>...</think><answer>...</answer>` format adherence.\n",
                "\n",
                "#### Architectural Lineage Compared:\n",
                "- **Era 1 (GPT-2 Baseline)**: 30.0M dense baseline (Pre-LN, learned pos, GELU MLP).\n",
                "- **Era 2 (Training Dynamics)**: 30.0M dense with Flash SDPA and AdamW parameter partitioning.\n",
                "- **Era 3 (Modern Frontier Dense)**: 28.7M dense with RMSNorm, RoPE, SwiGLU, GQA, and QK-Norm.\n",
                "- **Era 4 (Sparse DeepSeekMoE Base)**: 42.8M sparse MoE (1 shared + 8 routed experts, top-2 routing, dynamic selection bias).\n",
                "- **Era 4 Post-Train (SFT)**: 42.8M DeepSeekMoE with prompt-masked instruction fine-tuning.\n",
                "- **Era 4 Post-Train (LoRA)**: 42.8M DeepSeekMoE with 248.6 KB low-rank adapter (2,071x smaller).\n",
                "- **Era 4 Post-Train (DPO)**: 42.8M DeepSeekMoE with 100.0% pairwise preference accuracy and +17.84 margin.\n",
                "- **Era 4 Post-Train (GRPO)**: 42.8M DeepSeekMoE with 2.50% GSM8K Pass@1, 82.5% format adherence, and zero alignment tax.\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Environment & Workspace Discovery (Run This First!)\n",
                "import os, sys, time, json, math, subprocess, torch\n",
                "from pathlib import Path\n",
                "\n",
                "try:\n",
                "    import google.colab\n",
                "    from google.colab import drive\n",
                "    IN_COLAB = True\n",
                "except ImportError:\n",
                "    IN_COLAB = False\n",
                "\n",
                "if IN_COLAB:\n",
                "    print(\"Installing dependencies for Hugging Face datasets and tokens...\")\n",
                "    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"datasets\", \"tiktoken\", \"python-dotenv\", \"matplotlib\"], check=False)\n",
                "\n",
                "    if not Path(\"/content/drive/MyDrive\").exists():\n",
                "        drive.mount(\"/content/drive\")\n",
                "    search_roots = [\n",
                "        Path(\"/content/drive/MyDrive\"),\n",
                "        Path(\"/content/drive/Othercomputers\"),\n",
                "        Path(\"/content/drive/Computers\"),\n",
                "        Path(\"/content/drive\")\n",
                "    ]\n",
                "    DRIVE_PROJECT_ROOT = None\n",
                "    default_candidate = Path(\"/content/drive/MyDrive/gpt-from-scratch-upload\")\n",
                "    if (default_candidate / \"src\" / \"config.py\").exists():\n",
                "        DRIVE_PROJECT_ROOT = default_candidate\n",
                "    else:\n",
                "        for s_root in search_roots:\n",
                "            if not s_root.exists(): continue\n",
                "            for candidate in s_root.glob(\"*/src/config.py\"):\n",
                "                DRIVE_PROJECT_ROOT = candidate.parent.parent\n",
                "                break\n",
                "            if DRIVE_PROJECT_ROOT: break\n",
                "            for candidate in s_root.glob(\"*/*/src/config.py\"):\n",
                "                DRIVE_PROJECT_ROOT = candidate.parent.parent\n",
                "                break\n",
                "            if DRIVE_PROJECT_ROOT: break\n",
                "            for candidate in s_root.glob(\"*/*/*/src/config.py\"):\n",
                "                DRIVE_PROJECT_ROOT = candidate.parent.parent\n",
                "                break\n",
                "            if DRIVE_PROJECT_ROOT: break\n",
                "    if DRIVE_PROJECT_ROOT is None:\n",
                "        for candidate in Path(\"/content/drive\").glob(\"**/src/config.py\"):\n",
                "            DRIVE_PROJECT_ROOT = candidate.parent.parent\n",
                "            break\n",
                "else:\n",
                "    DRIVE_PROJECT_ROOT = Path(\".\").resolve()\n",
                "\n",
                "assert DRIVE_PROJECT_ROOT is not None, \"Error: Could not locate 'src/config.py'. Please mount Google Drive.\"\n",
                "if str(DRIVE_PROJECT_ROOT) not in sys.path:\n",
                "    sys.path.insert(0, str(DRIVE_PROJECT_ROOT))\n",
                "\n",
                "os.chdir(str(DRIVE_PROJECT_ROOT))\n",
                "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
                "print(\"[OK] Project Root:\", DRIVE_PROJECT_ROOT)\n",
                "print(\"[OK] Compute Device:\", device)\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Inspect Artifact Lineage & Canonical Model Records\n",
                "from src.alignment.capstone import ModelLineageRegistry, CapstoneScorecard\n",
                "\n",
                "registry = ModelLineageRegistry(repo_root=DRIVE_PROJECT_ROOT)\n",
                "scorecard = CapstoneScorecard(registry)\n",
                "\n",
                "print(\"=\" * 105)\n",
                "print(\"                   GPT-FROM-SCRATCH PROJECT MASTER LINEAGE & CHECKPOINT LEADERBOARD\")\n",
                "print(\"=\" * 105)\n",
                "header = f\"{'Phase / Tag':<28} | {'Era / Description':<32} | {'Params':<9} | {'Size':<10} | {'Primary Metric'}\"\n",
                "print(header)\n",
                "print(\"-\" * 105)\n",
                "for r in registry.list_all_records():\n",
                "    mb_str = f\"{r.checkpoint_bytes/(1024*1024):.1f} MB\" if r.checkpoint_bytes > 1024*1024 else f\"{r.checkpoint_bytes/1024:.1f} KB\"\n",
                "    val_str = f\"{r.primary_metric_value:.4f}\" if r.primary_metric_value < 1.0 else f\"{r.primary_metric_value:.2f}\"\n",
                "    metric_disp = f\"{r.primary_metric_name}: {val_str}\"\n",
                "    print(f\"{r.phase_tag:<28} | {r.era_name:<32} | {r.total_params/1e6:5.1f}M    | {mb_str:<10} | {metric_disp}\")\n",
                "print(\"=\" * 105)\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Run Consolidated Multi-Track Evaluation Across Loaded Models\n",
                "from configs.phase7_day36_capstone import Phase7CapstoneConfig\n",
                "from src.training.trainer_phase7_day36 import CapstoneBenchmarkRunner\n",
                "from src.data.phase7_day36_capstone_data import build_capstone_multitrack_datasets\n",
                "\n",
                "cap_cfg = Phase7CapstoneConfig(device=\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
                "runner = CapstoneBenchmarkRunner(config=cap_cfg, registry=registry, device=device)\n",
                "\n",
                "# Auto-discover local or Drive model checkpoints\n",
                "discovered = runner.auto_discover_checkpoints()\n",
                "print(f\"[OK] Discovered {len(discovered)} trained model checkpoints on disk:\")\n",
                "for tag, p in discovered.items():\n",
                "    print(f\"  +-- {tag:<30}: {p}\")\n",
                "\n",
                "print(\"\\n[OK] Initializing Multi-Track Held-Out Datasets (Fluency, SFT, DPO, Math)...\")\n",
                "datasets = build_capstone_multitrack_datasets(cap_cfg)\n",
                "for track, ds in datasets.items():\n",
                "    print(f\"  +-- Track: {track:<10} | Test Samples: {len(ds)}\")\n",
                "\n",
                "# Evaluate canonical qualification summary (reusing pre-built datasets)\n",
                "qual_res = runner.run_multi_track_qualification(datasets=datasets)\n",
                "print(\"\\n\" + \"=\" * 75)\n",
                "print(\"                  ALIGNMENT TAX AUDIT RELATIVE TO BASE MOE\")\n",
                "print(\"=\" * 75)\n",
                "for tag, tax in qual_res[\"alignment_taxes\"].items():\n",
                "    status = \"PASS (Zero Tax)\" if tax[\"tax_passed\"] else \"FAIL (Tax Exceeded)\"\n",
                "    print(f\"{tag:<30} | Base PPL: {tax['pre_align_ppl']:.2f} -> {tax['post_align_ppl']:.2f} (Delta: +{tax['delta_ppl']:.2f}) | {status}\")\n",
                "print(\"=\" * 75)\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Standardized Qualitative Prompt Showdown Across Methodologies\n",
                "from src.data.phase7_day36_capstone_data import get_standardized_qualitative_prompts, SimpleTokenizerFallback\n",
                "\n",
                "prompts = get_standardized_qualitative_prompts()\n",
                "print(f\"[OK] Loaded {len(prompts)} standardized benchmark prompts across all 4 tracks:\\n\")\n",
                "for p in prompts:\n",
                "    tgt = f\" [Target: {p.target_answer}]\" if p.target_answer else \"\"\n",
                "    print(f\"[{p.track.upper()}] ID: {p.prompt_id}{tgt}\")\n",
                "    print(f\"Prompt: {p.prompt_text}\")\n",
                "    print(\"-\" * 70)\n",
                "\n",
                "# Load available models from discovered checkpoints\n",
                "tokenizer = getattr(runner, \"tokenizer\", None) or SimpleTokenizerFallback()\n",
                "print(\"\\n[OK] Loading discovered models into Capstone evaluation wrappers...\")\n",
                "models_to_test = runner.load_available_models(discovered, device=device)\n",
                "print(f\"[OK] Loaded {len(models_to_test)} model(s) for live showdown: {list(models_to_test.keys())}\")\n",
                "\n",
                "showdown_results = None\n",
                "if len(models_to_test) > 0:\n",
                "    print(\"\\n[RUNNING] Generating side-by-side completions across models...\")\n",
                "    showdown_results = runner.generate_qualitative_showdown(\n",
                "        models=models_to_test,\n",
                "        tokenizer=tokenizer,\n",
                "        max_new_tokens=48,\n",
                "    )\n",
                "    print(f\"\\n[OK] Completed showdown generation for all {len(showdown_results)} benchmark prompts!\\n\")\n",
                "    for res in showdown_results:\n",
                "        tgt_str = f\" [Target: {res['target_answer']}]\" if res.get('target_answer') else \"\"\n",
                "        print(\"=\" * 75)\n",
                "        print(f\"[{res['track'].upper()}] Prompt {res['prompt_id']}{tgt_str}:\")\n",
                "        print(f\"> {res['prompt_text'].strip()}\")\n",
                "        print(\"-\" * 75)\n",
                "        for m_tag, comp in res['completions'].items():\n",
                "            print(f\"  +-- [{m_tag}]:\\n      {comp.strip()}\")\n",
                "        print()\n",
                "else:\n",
                "    print(\"[NOTE] No local checkpoints loaded for live generation.\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Display Publication-Quality Capstone Dashboards\n",
                "import matplotlib.pyplot as plt\n",
                "from PIL import Image\n",
                "\n",
                "dashboard_img_path = DRIVE_PROJECT_ROOT / \"docs\" / \"assets\" / \"phase7_day36_capstone_dashboard.png\"\n",
                "radar_img_path = DRIVE_PROJECT_ROOT / \"docs\" / \"assets\" / \"phase7_day36_radar_scorecard.png\"\n",
                "\n",
                "# Auto-generate visualizations on-the-fly if not already present on Google Drive\n",
                "if not dashboard_img_path.exists() or not radar_img_path.exists():\n",
                "    print(\"[INFO] Generating publication-quality capstone visualizations on-the-fly...\")\n",
                "    try:\n",
                "        from scripts.generate_phase7_day36_visualizations import generate_capstone_dashboard, generate_standalone_radar_chart\n",
                "        generate_capstone_dashboard(registry, output_dir=DRIVE_PROJECT_ROOT / \"docs\" / \"assets\")\n",
                "        generate_standalone_radar_chart(output_dir=DRIVE_PROJECT_ROOT / \"docs\" / \"assets\")\n",
                "    except Exception as e:\n",
                "        print(f\"[WARNING] Could not auto-generate images ({e}). Run scripts/generate_phase7_day36_visualizations.py manually.\")\n",
                "\n",
                "if dashboard_img_path.exists():\n",
                "    img = Image.open(dashboard_img_path)\n",
                "    plt.figure(figsize=(18, 14))\n",
                "    plt.imshow(img)\n",
                "    plt.axis(\"off\")\n",
                "    plt.title(\"Figure 1: Phase 7 Capstone Showdown Multi-Panel Dashboard\", fontsize=14, fontweight=\"bold\")\n",
                "    plt.show()\n",
                "else:\n",
                "    print(f\"[NOTE] Dashboard image not found at {dashboard_img_path}.\")\n",
                "\n",
                "if radar_img_path.exists():\n",
                "    img_radar = Image.open(radar_img_path)\n",
                "    plt.figure(figsize=(10, 10))\n",
                "    plt.imshow(img_radar)\n",
                "    plt.axis(\"off\")\n",
                "    plt.title(\"Figure 2: Multi-Dimensional Alignment Radar Scorecard\", fontsize=14, fontweight=\"bold\")\n",
                "    plt.show()\n",
                "else:\n",
                "    print(f\"[NOTE] Radar scorecard image not found at {radar_img_path}.\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Export Final Leaderboard CSV and Observation Markdown\n",
                "output_dir = DRIVE_PROJECT_ROOT / \"logs\" / \"observations\"\n",
                "runner.save_reports(output_dir, showdown_records=showdown_results)\n",
                "print(f\"[OK] Exported master leaderboard CSV to: {output_dir / 'capstone_leaderboard.csv'}\")\n",
                "print(f\"[OK] Exported capstone observation report to: {output_dir / 'phase7_day36_capstone.md'}\")\n",
                "if showdown_results:\n",
                "    print(f\"[OK] Exported qualitative showdown JSON to: {output_dir / 'capstone_showdown_completions.json'}\")\n",
                "    print(f\"[OK] Exported qualitative showdown Markdown to: {output_dir / 'phase7_day36_showdown_completions.md'}\")\n"
            ]
        }
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            },
            "accelerator": "GPU"
        },
        "cells": cells
    }

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"[OK] Generated Capstone Notebook at {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()
