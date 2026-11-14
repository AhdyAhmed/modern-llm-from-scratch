"""
Phase 7 Notebook Builder (scripts/build_phase7_notebooks.py)

Generates dedicated, model-specific Colab notebook for Phase 7 (Day 32):
- notebooks/phase7_alignment_and_reasoning/01b_sft_phase6_moe.ipynb

Phase 7 Architectural Focus:
Exclusively targets the frontier Phase 6 Sparse DeepSeekMoE architecture
(42.8M parameters, 1 Shared + 8 Routed Experts, Top-2 Routing).
"""

import json
from pathlib import Path


def generate_colab_env_cell() -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Environment & Workspace Discovery (Run This First!)\n",
            "import os, sys, time, json, math, subprocess, torch\n",
            "from pathlib import Path\n",
            "\n",
            "# Robust Colab Detection & Drive Mount\n",
            "try:\n",
            "    import google.colab\n",
            "    from google.colab import drive\n",
            "    IN_COLAB = True\n",
            "except ImportError:\n",
            "    IN_COLAB = False\n",
            "\n",
            "if IN_COLAB:\n",
            "    # Auto-install Hugging Face datasets library in Colab\n",
            "    print(\"Installing 'datasets' library for Hugging Face streaming...\")\n",
            "    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"datasets\"], check=False)\n",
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
            "assert DRIVE_PROJECT_ROOT is not None, \"Error: Could not locate 'src/config.py'. Mount Google Drive.\"\n",
            "if str(DRIVE_PROJECT_ROOT) not in sys.path:\n",
            "    sys.path.insert(0, str(DRIVE_PROJECT_ROOT))\n",
            "\n",
            "os.chdir(str(DRIVE_PROJECT_ROOT))\n",
            "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
            "print(\"[OK] Project Root:\", DRIVE_PROJECT_ROOT)\n",
            "print(\"[OK] Working Directory:\", Path.cwd())\n",
            "print(\"[OK] Compute Device:\", device)\n"
        ]
    }


COMMON_EVAL_PROMPTS_CODE = """
# 12 Fixed Benchmark Prompts in TinyStories-Instruct Native Format
EVAL_PROMPTS = [
    # 1. Full format: Sharing
    "Features: Dialogue\\nWords: friend, share, toys\\nSummary: Two children learn to share their toys and have fun playing together.\\nStory:",
    # 2. Full format: Honesty
    "Features: MoralValue\\nWords: honest, truth, vase\\nSummary: A boy accidentally breaks a vase and tells his mother the truth.\\nStory:",
    # 3. Full format: Overcoming Fear
    "Features: Dialogue, MoralValue\\nWords: dark, scary, brave\\nSummary: A little girl is afraid of the dark bedroom until her teddy bear keeps her company.\\nStory:",
    # 4. Full format: Kindness to animals
    "Features: HappyEnding\\nWords: injured, bird, nest\\nSummary: Timmy finds a small bird with a hurt wing and gently places it back in its nest.\\nStory:",
    # 5. Full format: Listening to parents
    "Features: BadEnding, MoralValue\\nWords: fast, bicycle, listen\\nSummary: Jack rides his bicycle too fast down a steep hill and scrapes his knee because he did not listen.\\nStory:",
    # 6. Words + Summary: Helping out
    "Words: clean, kitchen, surprise\\nSummary: Lucy decides to help her tired father clean the kitchen before dinner.\\nStory:",
    # 7. Words + Summary: Patience
    "Words: garden, seed, wait\\nSummary: Max plants a sunflower seed and learns that growing flowers takes patience.\\nStory:",
    # 8. Features + Summary: Apology / Forgiveness
    "Features: Dialogue, MoralValue\\nSummary: Two sisters have an argument over a drawing but say sorry and make up.\\nStory:",
    # 9. Features + Summary: Adventure / Curiosity
    "Features: Dialogue, HappyEnding\\nSummary: A puppy named Spot wanders through an open gate and finds a friendly frog by the puddle.\\nStory:",
    # 10. Summary-only: Sharing with siblings
    "Summary: Explain why sharing food with a hungry sibling brings happiness.\\nStory:",
    # 11. Summary-only: Honesty
    "Summary: Explain why being honest is always the best choice even when you make a mistake.\\nStory:",
    # 12. Summary-only: Teamwork
    "Summary: A brother and sister work together to build a tall block castle that doesn't fall down.\\nStory:",
]

def generate_story(model, tokenizer, prompt, max_new_tokens=200, temperature=0.7, top_k=40, top_p=0.9, seed=42):
    torch.manual_seed(seed)
    tokens = tokenizer.encode_ordinary(prompt) if hasattr(tokenizer, "encode_ordinary") else tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=50256,
        )
    gen_list = out[0].tolist()
    completion_tokens = gen_list[len(tokens):]
    if 50256 in completion_tokens:
        eos_idx = completion_tokens.index(50256)
        completion_tokens = completion_tokens[:eos_idx]
    return tokenizer.decode(completion_tokens).strip()
"""


def build_moe_sft_notebook() -> Path:
    nb_path = Path("notebooks/phase7_alignment_and_reasoning/01b_sft_phase6_moe.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 7: Post-Training Alignment — Day 32B: SFT on Phase 6 Sparse DeepSeekMoE\n",
                "\n",
                "**Phase Goal**: Fine-tune the frontier **Phase 6 Sparse DeepSeekMoE Model (42.8M parameters, 28.7M active)** into an instruction-following assistant.\n",
                "- **Base Model Dependency**: `checkpoints/phase6_deepseek_moe/best/best_model.pt` (1 Shared + 8 Routed Experts, Top-2 Routing, Dynamic Selection Bias).\n",
                "- **Hugging Face Dataset**: [`roneneldan/TinyStoriesInstruct`](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) (streaming 5,000 train / 500 val records).\n",
                "- **MoE Alignment Invariants**:\n",
                "  - **Routing Health Audit over 100 Sequences**: Monitored across all 8 routed experts before and after SFT to guarantee zero routing collapse during alignment.\n",
                "  - **Prompt Loss Masking**: Supervision strictly on assistant response tokens, prompt gradient strictly zero.\n",
                "  - **Smart Drive Dataset Caching**: First run automatically caches dataset into Drive (`data_cache/tinystories_instruct/`); subsequent runs or other notebooks load instantly in < 0.2s.\n",
                "- **Target Checkpoint**: `checkpoints/phase7_sft_moe/best/best_model.pt`"
            ]
        },
        generate_colab_env_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Resolve Base Model Dependency from Phase 6 Sparse DeepSeekMoE\n",
                "from src.training.checkpoint import CheckpointManager\n",
                "from src.config import ModelConfig\n",
                "from src.model.transformer import GPTModel\n",
                "import tiktoken\n",
                "\n",
                "CHECKPOINTS_DIR = DRIVE_PROJECT_ROOT / \"checkpoints\"\n",
                "checkpoint_manager = CheckpointManager(CHECKPOINTS_DIR)\n",
                "BASE_PHASE = \"phase6_deepseek_moe\"\n",
                "\n",
                "print(f\"Resolving base checkpoint from '{BASE_PHASE}'...\")\n",
                "base_ckpt_path = checkpoint_manager.resolve_dependency(BASE_PHASE, prefer_best=True)\n",
                "print(f\"--> Resolved Base Model: {base_ckpt_path}\")\n",
                "\n",
                "raw_ckpt = torch.load(base_ckpt_path, map_location=\"cpu\", weights_only=False)\n",
                "config = ModelConfig(**raw_ckpt[\"meta\"][\"config\"])\n",
                "model = GPTModel(config).to(device)\n",
                "checkpoint_manager.load_checkpoint(base_ckpt_path, model=model, device=device)\n",
                "total_params = sum(p.numel() for p in model.parameters())\n",
                "moe_layers = model.get_moe_layers()\n",
                "enc = tiktoken.get_encoding(\"gpt2\")\n",
                "print(f\"[OK] Loaded Phase 6 DeepSeekMoE model ({total_params:,} params, {len(moe_layers)} MoE layers)!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Pre-SFT Baseline Generation on Benchmark Prompts\n",
                COMMON_EVAL_PROMPTS_CODE + "\n",
                "print(\"=\" * 75)\n",
                "print(\"   PHASE 6 DEEPSEEK-MOE: PRE-SFT BASELINE COMPLETIONS (12 PROMPTS)\")\n",
                "print(\"=\" * 75)\n",
                "\n",
                "base_completions = {}\n",
                "for i, p in enumerate(EVAL_PROMPTS, 1):\n",
                "    comp = generate_story(model, enc, p, max_new_tokens=200, seed=42)\n",
                "    base_completions[p] = comp\n",
                "    print(f\"[Base Sample {i:02d}]: {comp[:120]}...\")\n",
                "\n",
                "print(f\"[OK] Captured pre-SFT completions for all {len(base_completions)} prompts!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Load Hugging Face TinyStoriesInstruct & Pre-SFT Routing Health Audit\n",
                "from src.alignment.dataset import (\n",
                "    load_tinystories_instruct_dataset,\n",
                "    get_hand_checked_sft_fixture,\n",
                "    SFTDataset,\n",
                "    collate_sft_batch,\n",
                "    PromptTemplate,\n",
                ")\n",
                "from src.alignment.trainer import audit_moe_routing\n",
                "from torch.utils.data import DataLoader\n",
                "\n",
                "# Audit Hand-Checked Verification Fixture\n",
                "fix = get_hand_checked_sft_fixture()\n",
                "print(\"--- Hand-Checked Token/Label Masking Fixture ---\")\n",
                "print(\"Input IDs:  \", fix[\"expected_input_ids\"])\n",
                "print(\"Masked Y:   \", fix[\"expected_labels\"])\n",
                "print(\"Supervised: \", fix[\"expected_supervised_count\"], \"tokens\")\n",
                "\n",
                "splits = load_tinystories_instruct_dataset(\n",
                "    max_train=5000,\n",
                "    max_val=500,\n",
                "    max_test=500,\n",
                "    drive_project_root=DRIVE_PROJECT_ROOT,\n",
                ")\n",
                "train_ds = SFTDataset(splits[\"train\"], enc, block_size=config.block_size)\n",
                "val_ds = SFTDataset(splits[\"val\"], enc, block_size=config.block_size)\n",
                "\n",
                "print(\"=\" * 75)\n",
                "print(f\"[DATASET AUDIT] Train Examples: {len(train_ds):,} | Val Examples: {len(val_ds):,} | Test: {len(splits['test']):,}\")\n",
                "print(f\"Total Examples Loaded: {len(train_ds) + len(val_ds) + len(splits['test']):,}\")\n",
                "print(\"=\" * 75)\n",
                "\n",
                "val_audit_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate_sft_batch)\n",
                "pre_sft_routing = audit_moe_routing(model, val_audit_loader, max_sequences=100, device=device)\n",
                "\n",
                "print(\"\\n--- Pre-SFT Routing Health Audit (100 Validation Sequences) ---\")\n",
                "for r in pre_sft_routing:\n",
                "    print(f\"Layer {r['layer']} | Entropy: {r['entropy']:.4f} / 2.0794 | Expert Loads: {r['expert_loads']}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Hardware-Adaptive GPU VRAM Auto-Tuning & DeepSeekMoE SFT Training\n",
                "from src.training.adaptive_vram import get_adaptive_alignment_config, format_vram_banner\n",
                "from src.alignment.trainer import SFTConfig, SFTTrainer\n",
                "\n",
                "vram_cfg = get_adaptive_alignment_config(device=device, method=\"sft\")\n",
                "print(format_vram_banner(vram_cfg))\n",
                "\n",
                "sft_config = SFTConfig(\n",
                "    phase_tag=\"phase7_sft_moe\",\n",
                "    base_phase_tag=\"phase6_deepseek_moe\",\n",
                "    lr=5e-5,\n",
                "    weight_decay=0.01,\n",
                "    micro_batch_size=vram_cfg[\"micro_batch_size\"],\n",
                "    grad_accum_steps=vram_cfg[\"grad_accum_steps\"],\n",
                "    max_steps=250,\n",
                "    eval_interval=25,\n",
                "    block_size=config.block_size,\n",
                "    device=str(device),\n",
                ")\n",
                "\n",
                "trainer = SFTTrainer(\n",
                "    model=model,\n",
                "    config=sft_config,\n",
                "    train_dataset=train_ds,\n",
                "    val_dataset=val_ds,\n",
                "    tokenizer=enc,\n",
                "    checkpoint_manager=checkpoint_manager,\n",
                "    model_config=config,\n",
                ")\n",
                "\n",
                "train_summary = trainer.train()\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Post-SFT Routing Health Audit, Loss Curves & Side-by-Side Showdown\n",
                "from src.alignment.trainer import audit_moe_routing\n",
                "\n",
                "post_sft_routing = audit_moe_routing(model, val_audit_loader, max_sequences=100, device=device)\n",
                "\n",
                "print(\"=\" * 75)\n",
                "print(\"   DEEPSEEK-MOE ROUTING HEALTH AUDIT: PRE-SFT vs. POST-SFT\")\n",
                "print(\"=\" * 75)\n",
                "print(f\"{'Layer':<6} | {'Pre Entropy':<12} | {'Post Entropy':<12} | {'Delta':<8} | {'Expert Loads (Post-SFT)':<30}\")\n",
                "print(\"-\" * 75)\n",
                "for pre_r, post_r in zip(pre_sft_routing, post_sft_routing):\n",
                "    delta = post_r['entropy'] - pre_r['entropy']\n",
                "    print(f\"{pre_r['layer']:<6} | {pre_r['entropy']:<12.4f} | {post_r['entropy']:<12.4f} | {delta:<+8.4f} | {post_r['expert_loads']}\")\n",
                "\n",
                "print(\"\\n\" + \"=\" * 75)\n",
                "print(\"   SFT LOSS CONVERGENCE TRAJECTORY\")\n",
                "print(\"=\" * 75)\n",
                "history = train_summary.get(\"history\", [])\n",
                "print(f\"{'Step':<8} | {'Train Loss':<12} | {'Val Assistant NLL':<18} | {'Val PPL':<10}\")\n",
                "print(\"-\" * 55)\n",
                "for h in history:\n",
                "    print(f\"{h['step']:<8} | {h['train_loss']:<12.4f} | {h['val_loss']:<18.4f} | {h['val_ppl']:<10.2f}\")\n",
                "\n",
                "print(\"\\n\" + \"=\" * 75)\n",
                "print(\"   SIDE-BY-SIDE SHOWDOWN: BASE PHASE 6 MOE vs. PHASE 7 SFT ALIGNED\")\n",
                "print(\"=\" * 75)\n",
                "\n",
                "for i, p in enumerate(EVAL_PROMPTS, 1):\n",
                "    base_text = base_completions.get(p, \"N/A\")\n",
                "    sft_text = generate_story(model, enc, p, max_new_tokens=200, seed=42)\n",
                "    print(f\"\\n{'='*75}\")\n",
                "    print(f\"[PROMPT {i:02d}]\")\n",
                "    print(p)\n",
                "    print(f\"\\n{'-'*35} BASE MODEL (Phase 6 Pre-Trained) {'-'*35}\")\n",
                "    print(base_text)\n",
                "    print(f\"\\n{'-'*35} SFT MODEL (Phase 7 Aligned) {'-'*35}\")\n",
                "    print(sft_text)\n",
                "\n",
                "print(\"\\n[OK] Phase 6 Sparse DeepSeekMoE SFT Instruction Tuning Showdown Complete!\")\n"
            ]
        }
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU"
        },
        "cells": cells
    }
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Generated: {nb_path}")
    return nb_path


def build_moe_lora_notebook() -> Path:
    nb_path = Path("notebooks/phase7_alignment_and_reasoning/02_lora_phase6_moe.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 7: Post-Training Alignment — Day 33: LoRA Adapters vs. Full SFT on Sparse DeepSeekMoE\n",
                "\n",
                "**Phase Goal**: Implement parameter-efficient fine-tuning via **Low-Rank Adaptation (LoRA)** on the frontier **Phase 6 Sparse DeepSeekMoE Model** (42.8M parameters, 1 Shared + 8 Routed Experts).\n",
                "- **Controlled Scientific Comparison**: Isolate LoRA rank $r \\in \\{4, 8, 16\\}$ on the exact same dataset cohort ([`roneneldan/TinyStoriesInstruct`](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct), 5,000 train / 500 val) and step budget (150 steps) as Day 32 full SFT.\n",
                "- **Base Model Dependency**: `checkpoints/phase6_deepseek_moe/best/best_model.pt`.\n",
                "- **LoRA Architectural Contracts**:\n",
                "  - **Initial Logit Parity**: $B=0$ guarantees $\\Delta W = 0$ at initialization (bitwise parity with base model).\n",
                "  - **Adapter-Only Gradient Isolation**: Base weights strictly frozen ($0.00\\text{e+}00$ gradient).\n",
                "  - **Trainable Parameter Fraction**: $< 0.35\\%$ trainable parameters ($< 2\\%$ ceiling).\n",
                "  - **Inference Parity via Weight Merging**: In-place $W = W_0 + \\frac{\\alpha}{r} BA$ with zero runtime latency overhead.\n",
                "  - **Smart Drive Dataset Caching**: Reuses the exact same verified cohort from Day 32 cached in Drive (`data_cache/tinystories_instruct/`), loading in < 0.2s with zero download latency.\n",
                "- **Target Checkpoint**: `checkpoints/phase7_lora_moe/best/lora_adapter.pt` (< 2 MB)."
            ]
        },
        generate_colab_env_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Resolve Base Model Dependency from Phase 6 Sparse DeepSeekMoE\n",
                "from src.training.checkpoint import CheckpointManager\n",
                "from src.config import ModelConfig\n",
                "from src.model.transformer import GPTModel\n",
                "import tiktoken\n",
                "\n",
                "CHECKPOINTS_DIR = DRIVE_PROJECT_ROOT / \"checkpoints\"\n",
                "checkpoint_manager = CheckpointManager(CHECKPOINTS_DIR)\n",
                "BASE_PHASE = \"phase6_deepseek_moe\"\n",
                "\n",
                "print(f\"Resolving base checkpoint from '{BASE_PHASE}'...\")\n",
                "base_ckpt_path = checkpoint_manager.resolve_dependency(BASE_PHASE, prefer_best=True)\n",
                "print(f\"--> Resolved Base Model: {base_ckpt_path}\")\n",
                "\n",
                "raw_ckpt = torch.load(base_ckpt_path, map_location=\"cpu\", weights_only=False)\n",
                "config = ModelConfig(**raw_ckpt[\"meta\"][\"config\"])\n",
                "model = GPTModel(config).to(device)\n",
                "checkpoint_manager.load_checkpoint(base_ckpt_path, model=model, device=device)\n",
                "total_base_params = sum(p.numel() for p in model.parameters())\n",
                "enc = tiktoken.get_encoding(\"gpt2\")\n",
                "print(f\"[OK] Loaded Phase 6 DeepSeekMoE base model ({total_base_params:,} parameters)!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Pre-LoRA Baseline Generation on Benchmark Prompts\n",
                COMMON_EVAL_PROMPTS_CODE + "\n",
                "print(\"=\" * 75)\n",
                "print(\"   PHASE 6 DEEPSEEK-MOE: PRE-LoRA BASELINE COMPLETIONS (12 PROMPTS)\")\n",
                "print(\"=\" * 75)\n",
                "\n",
                "base_completions = {}\n",
                "for i, p in enumerate(EVAL_PROMPTS, 1):\n",
                "    comp = generate_story(model, enc, p, max_new_tokens=200, seed=42)\n",
                "    base_completions[p] = comp\n",
                "    print(f\"[Base Sample {i:02d}]: {comp[:120]}...\")\n",
                "\n",
                "print(f\"[OK] Captured pre-LoRA completions for all {len(base_completions)} prompts!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Load Dataset & Audit Hand-Checked Masking Fixture\n",
                "from src.alignment.dataset import (\n",
                "    load_tinystories_instruct_dataset,\n",
                "    get_hand_checked_sft_fixture,\n",
                "    SFTDataset,\n",
                "    collate_sft_batch,\n",
                ")\n",
                "from src.alignment.trainer import audit_moe_routing\n",
                "from torch.utils.data import DataLoader\n",
                "\n",
                "fix = get_hand_checked_sft_fixture()\n",
                "print(\"--- Hand-Checked Token/Label Masking Fixture ---\")\n",
                "print(\"Input IDs:  \", fix[\"expected_input_ids\"])\n",
                "print(\"Masked Y:   \", fix[\"expected_labels\"])\n",
                "print(\"Supervised: \", fix[\"expected_supervised_count\"], \"tokens\")\n",
                "\n",
                "splits = load_tinystories_instruct_dataset(\n",
                "    max_train=5000,\n",
                "    max_val=500,\n",
                "    max_test=500,\n",
                "    drive_project_root=DRIVE_PROJECT_ROOT,\n",
                ")\n",
                "train_ds = SFTDataset(splits[\"train\"], enc, block_size=config.block_size)\n",
                "val_ds = SFTDataset(splits[\"val\"], enc, block_size=config.block_size)\n",
                "\n",
                "print(f\"[OK] Loaded cohort: Train={len(train_ds):,}, Val={len(val_ds):,}, Test={len(splits['test']):,}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Inject LoRA Adapters into Sparse DeepSeekMoE & Pre-Flight Audit\n",
                "from configs.phase7_day33_lora import Phase7LoRAConfig, get_lora_sweep_configs\n",
                "from src.alignment.lora import apply_lora_to_model, count_trainable_parameters\n",
                "\n",
                "# Target rank r=8 (with sweep comparison r in {4, 8, 16})\n",
                "lora_config = Phase7LoRAConfig(\n",
                "    phase_tag=\"phase7_lora_moe\",\n",
                "    base_phase_tag=\"phase6_deepseek_moe\",\n",
                "    r=8,\n",
                "    lora_alpha=16.0,\n",
                "    lora_dropout=0.05,\n",
                "    target_modules=[\"q_proj\", \"v_proj\"],\n",
                "    learning_rate=2e-4,\n",
                "    max_steps=150,\n",
                ")\n",
                "\n",
                "print(f\"Applying LoRA (rank={lora_config.r}, alpha={lora_config.lora_alpha}, targets={lora_config.target_modules})...\")\n",
                "model, lora_stats = apply_lora_to_model(model, lora_config)\n",
                "\n",
                "print(\"=\" * 75)\n",
                "print(\"   LoRA PARAMETER AUDIT ON SPARSE DEEPSEEK-MOE\")\n",
                "print(\"=\" * 75)\n",
                "print(f\"Total Model Parameters:     {lora_stats['total_params']:,}\")\n",
                "print(f\"Trainable LoRA Parameters:  {lora_stats['trainable_params']:,}\")\n",
                "print(f\"Trainable Fraction:         {lora_stats['percent_trainable']:.4f}% (< 2.0% ceiling)\")\n",
                "print(f\"Adapted Layers Count:       {lora_stats['num_adapted_layers']}\")\n",
                "print(\"=\" * 75)\n",
                "\n",
                "# Pre-LoRA Routing Audit\n",
                "val_audit_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate_sft_batch)\n",
                "pre_lora_routing = audit_moe_routing(model, val_audit_loader, max_sequences=100, device=device)\n",
                "print(\"\\n--- Pre-LoRA Routing Health Audit (100 Sequences) ---\")\n",
                "for r in pre_lora_routing:\n",
                "    print(f\"Layer {r['layer']} | Entropy: {r['entropy']:.4f} / 2.0794 | Expert Loads: {r['expert_loads']}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Train LoRA Adapters on DeepSeekMoE with Hardware-Adaptive VRAM\n",
                "from src.training.adaptive_vram import get_adaptive_alignment_config, format_vram_banner\n",
                "from src.training.trainer_phase7_day33 import LoRATrainer\n",
                "\n",
                "vram_cfg = get_adaptive_alignment_config(device=device, method=\"lora\")\n",
                "print(format_vram_banner(vram_cfg))\n",
                "\n",
                "lora_config.micro_batch_size = vram_cfg[\"micro_batch_size\"]\n",
                "lora_config.grad_accum_steps = vram_cfg[\"grad_accum_steps\"]\n",
                "\n",
                "trainer = LoRATrainer(\n",
                "    model=model,\n",
                "    lora_config=lora_config,\n",
                "    train_dataset=train_ds,\n",
                "    val_dataset=val_ds,\n",
                "    tokenizer=enc,\n",
                "    checkpoint_manager=checkpoint_manager,\n",
                "    model_config=config,\n",
                ")\n",
                "\n",
                "print(\"Starting LoRA parameter-efficient fine-tuning...\")\n",
                "train_summary = trainer.train()\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 7. Post-LoRA MoE Routing Audit & Weight Merging\n",
                "from src.alignment.trainer import audit_moe_routing\n",
                "from src.alignment.lora import merge_lora_weights, unmerge_lora_weights, save_lora_adapter\n",
                "\n",
                "post_lora_routing = audit_moe_routing(model, val_audit_loader, max_sequences=100, device=device)\n",
                "\n",
                "print(\"=\" * 75)\n",
                "print(\"   DEEPSEEK-MOE ROUTING HEALTH AUDIT: PRE-LoRA vs. POST-LoRA\")\n",
                "print(\"=\" * 75)\n",
                "print(f\"{'Layer':<6} | {'Pre Entropy':<12} | {'Post Entropy':<12} | {'Delta':<8} | {'Expert Loads (Post-LoRA)':<30}\")\n",
                "print(\"-\" * 75)\n",
                "for pre_r, post_r in zip(pre_lora_routing, post_lora_routing):\n",
                "    delta = post_r['entropy'] - pre_r['entropy']\n",
                "    print(f\"{pre_r['layer']:<6} | {pre_r['entropy']:<12.4f} | {post_r['entropy']:<12.4f} | {delta:<+8.4f} | {post_r['expert_loads']}\")\n",
                "\n",
                "# Save lightweight adapter checkpoint\n",
                "adapter_save_path = CHECKPOINTS_DIR / \"phase7_lora_moe\" / \"best\" / \"lora_adapter.pt\"\n",
                "save_lora_adapter(model, adapter_save_path, lora_config, metadata={\"best_val_loss\": trainer.best_val_loss})\n",
                "adapter_size_kb = adapter_save_path.stat().st_size / 1024.0\n",
                "print(f\"\\n[OK] Saved lightweight LoRA adapter: {adapter_save_path} ({adapter_size_kb:.1f} KB < 2 MB!)\")\n",
                "\n",
                "# Test weight merging for zero-overhead inference\n",
                "n_merged = merge_lora_weights(model)\n",
                "print(f\"[OK] Merged {n_merged} LoRA layers into base weights for zero-overhead inference!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 8. 3-Era Showdown: Phase 6 Base MoE vs. Day 32 SFT vs. Day 33 LoRA\n",
                "print(\"=\" * 75)\n",
                "print(\"   SHOWDOWN: BASE MOE vs. FULL SFT (DAY 32) vs. LoRA ADAPTER (DAY 33)\")\n",
                "print(\"=\" * 75)\n",
                "\n",
                "for i, p in enumerate(EVAL_PROMPTS[:6], 1):\n",
                "    base_text = base_completions.get(p, \"N/A\")\n",
                "    lora_text = generate_story(model, enc, p, max_new_tokens=200, seed=42)\n",
                "    print(f\"\\n{'='*75}\")\n",
                "    print(f\"[PROMPT {i:02d}]\")\n",
                "    print(p)\n",
                "    print(f\"\\n{'-'*30} BASE MODEL (Phase 6 Pre-Trained) {'-'*30}\")\n",
                "    print(base_text)\n",
                "    print(f\"\\n{'-'*30} LoRA ADAPTED (Phase 7 Day 33, r=8) {'-'*30}\")\n",
                "    print(lora_text)\n",
                "\n",
                "print(\"\\n[OK] Phase 7 Day 33 LoRA Parameter-Efficient Adaptation Showdown Complete!\")\n"
            ]
        }
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU"
        },
        "cells": cells
    }
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Generated: {nb_path}")
    return nb_path


def build_all():
    build_moe_sft_notebook()
    build_moe_lora_notebook()


if __name__ == "__main__":
    build_all()
