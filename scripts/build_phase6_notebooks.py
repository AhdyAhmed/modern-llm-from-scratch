"""
Script to build and update Phase 6 Jupyter notebooks:
1. notebooks/phase6_sparse_moe/01_fresh_training.ipynb
2. notebooks/phase6_sparse_moe/02_resume_training.ipynb
3. notebooks/phase6_sparse_moe/03_evaluate_best_model.ipynb
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path("notebooks/phase6_sparse_moe")
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def make_notebook(cells):
    return {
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


def markdown_cell(text):
    lines = [line + "\n" for line in text.split("\n")]
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }


def code_cell(code):
    lines = [line + "\n" for line in code.split("\n")]
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines
    }


# ==============================================================================
# Cell 1 Common: Environment & Workspace Discovery
# ==============================================================================
CELL_1_SOURCE = """# 1. Environment & Workspace Discovery (Run This First!)
import os, sys, time, json, math, torch
from pathlib import Path

# Robust Colab Detection & Drive Mount
try:
    import google.colab
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    LOCAL_SCRATCH_ROOT = Path("/content/local_gpt_cache")
    search_roots = [
        Path("/content/drive/MyDrive"),
        Path("/content/drive/Othercomputers"),
        Path("/content/drive/Computers"),
        Path("/content/drive")
    ]
    DRIVE_PROJECT_ROOT = None
    default_candidate = Path("/content/drive/MyDrive/gpt-from-scratch-upload")
    if (default_candidate / "src" / "config.py").exists():
        DRIVE_PROJECT_ROOT = default_candidate
    else:
        for s_root in search_roots:
            if not s_root.exists(): continue
            for candidate in s_root.glob("*/src/config.py"):
                DRIVE_PROJECT_ROOT = candidate.parent.parent
                break
            if DRIVE_PROJECT_ROOT: break
            for candidate in s_root.glob("*/*/src/config.py"):
                DRIVE_PROJECT_ROOT = candidate.parent.parent
                break
            if DRIVE_PROJECT_ROOT: break
            for candidate in s_root.glob("*/*/*/src/config.py"):
                DRIVE_PROJECT_ROOT = candidate.parent.parent
                break
            if DRIVE_PROJECT_ROOT: break
            
    if DRIVE_PROJECT_ROOT is None:
        for candidate in Path("/content/drive").glob("**/src/config.py"):
            DRIVE_PROJECT_ROOT = candidate.parent.parent
            break
else:
    DRIVE_PROJECT_ROOT = Path(".").resolve()
    LOCAL_SCRATCH_ROOT = Path("./local_cache").resolve()

assert DRIVE_PROJECT_ROOT is not None, "Error: Could not locate 'src/config.py'. Please mount Google Drive."
if str(DRIVE_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(DRIVE_PROJECT_ROOT))

os.chdir(str(DRIVE_PROJECT_ROOT))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("[OK] Project Root:", DRIVE_PROJECT_ROOT)
print("[OK] Working Directory:", Path.cwd())
print("[OK] Compute Device:", device)"""

SELF_HEALING_PRELUDE = """# Self-healing auto-discovery if Cell 1 was skipped or runtime restarted
if "src.config" not in sys.modules:
    import sys, os
    from pathlib import Path
    for cand in [Path("/content/drive/MyDrive/gpt-from-scratch-upload"), Path("/content/drive/MyDrive/gpt-from-scratch"), Path(".").resolve()]:
        if (cand / "src" / "config.py").exists():
            if str(cand.resolve()) not in sys.path:
                sys.path.insert(0, str(cand.resolve()))
            os.chdir(str(cand.resolve()))
            break
    if not any((Path(p) / "src" / "config.py").exists() for p in sys.path if Path(p).exists()):
        for p in Path("/content/drive").glob("**/src/config.py"):
            sys.path.insert(0, str(p.parent.parent))
            os.chdir(str(p.parent.parent))
            break
if "DRIVE_PROJECT_ROOT" not in globals() or DRIVE_PROJECT_ROOT is None:
    DRIVE_PROJECT_ROOT = Path(".").resolve()
if "device" not in globals():
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")"""


# ==============================================================================
# 01_fresh_training.ipynb
# ==============================================================================
p6_fresh_cells = [
    markdown_cell("""# Phase 6: Era 4 — DeepSeek-Style Sparse MoE Pre-Training (Fresh Run)

**Phase Goal**: Pre-train a frontier sparse Mixture-of-Experts (DeepSeekMoE) architecture:
- **Components**: RMSNorm + RoPE + Grouped-Query Attention (GQA, $H_{KV}=2$) + QK-Norm + **DeepSeekMoE FFN**.
- **DeepSeekMoE Innovations**:
  - $1$ Isolated Shared Expert (always active for common language representations).
  - $8$ Fine-grained Routed Experts (selecting Top-2 experts per token).
  - **Dynamic Step-Level Router Bias Update**: Auxiliary-loss-free load balancing via transactionally tracked step counts.
  - **Contiguous Grouped Dispatch**: Grouped token scatter-add eliminating fragmented per-expert forward loops.
  - **Exact Iso-Compute Parameter Calibration**: $d_{exp}=341$ matching active FFN parameters to Phase 4 SwiGLU dense control ($+0.16\\%$).
- **Target Output**: `checkpoints/phase6_deepseek_moe/best/best_model.pt`"""),

    code_cell(CELL_1_SOURCE),

    code_cell(SELF_HEALING_PRELUDE + """

# 2. Build Era 4 Sparse MoE Model & Pre-training Orchestrator
from src.config import get_era4_moe_config
from src.model.transformer import GPTModel
from src.model.moe import compute_moe_budget
from src.data.drive_cache import ensure_dataset_ready
from src.training.checkpoint import CheckpointManager
from src.training.trainer_phase6 import TrainerPhase6, Phase6TrainingConfig
from src.training.adaptive_vram import get_adaptive_vram_config, format_vram_banner
from src.training.observer import ExperimentObserver

PHASE_TAG = "phase6_deepseek_moe"

# ==============================================================================
# Hardware-Adaptive GPU VRAM Utilization Policy
# ==============================================================================
# Automatically scales micro-batch size to fully utilize available GPU VRAM.
# On NVIDIA L4 (22.5 GB), setting to 96 sequences utilizes ~88-91% VRAM (24,576 tokens/step).
# Set to an integer (e.g. 96, 112, 128) to manually override, or None for auto-tuning.
MANUAL_MICRO_BATCH_OVERRIDE = 96

# Set to an integer/float in minutes (e.g. 60.0) for a time-bounded session,
# or None to train to the full target steps without a 60-minute restriction (Phase 4 relax mode).
TIME_BUDGET_MINUTES = None

train_bin, val_bin, manifest = ensure_dataset_ready(
    dataset_name="tinystories",
    tokenizer_name="gpt2",
    drive_project_root=DRIVE_PROJECT_ROOT,
    local_scratch_root=LOCAL_SCRATCH_ROOT
)

# Hardware-Adaptive GPU VRAM Auto-Tuning
vram_cfg = get_adaptive_vram_config(
    device=device,
    total_token_budget=212_992_000,
    block_size=256,
    model_family="moe",
    precision="bf16",
    user_batch_size=MANUAL_MICRO_BATCH_OVERRIDE,
)

MICRO_BATCH_SIZE = vram_cfg["micro_batch_size"]
GRAD_ACCUM_STEPS = vram_cfg["grad_accum_steps"]
TARGET_STEPS = vram_cfg["target_steps"]
TOKENS_PER_STEP = vram_cfg["tokens_per_step"]

print("=" * 75)
print(f"🔥 ADAPTIVE VRAM ALLOCATION: {vram_cfg['gpu_name']} ({vram_cfg['total_vram_gb']} GB)")
print(f"  • Micro-Batch Size:       {MICRO_BATCH_SIZE} sequences per forward pass")
print(f"  • Grad Accumulation:      {GRAD_ACCUM_STEPS} step(s)")
print(f"  • Effective Batch Size:   {TOKENS_PER_STEP:,} tokens per optimizer update")
print(f"  • Target Total Steps:     {TARGET_STEPS:,} steps ({vram_cfg['total_tokens']:,} tokens)")
print("=" * 75)

# Configure Era 4 DeepSeekMoE with exact iso-compute expert hidden width (d_exp=341)
budget = compute_moe_budget(d_model=384, N_shared=1, K_routed=2, d_dense_ffn=1024)
print(f"[ISO-BUDGET] Exact Iso-Compute d_expert = {budget.d_expert_iso} (Active Params mismatch: {budget.param_mismatch_pct:+.2f}%)")

config = get_era4_moe_config(
    vocab_size=manifest["vocab_size"],
    block_size=256,
    n_layer=6,
    n_head=6,
    n_kv_head=2,
    n_embd=384,
    num_routed_experts=8,
    num_experts_per_tok=2,
    num_shared_experts=1,
    expert_hidden_dim=budget.d_expert_iso,
    router_bias_update_rate=1e-3,
)

model = GPTModel(config).to(device)
total_params = sum(p.numel() for p in model.parameters())
active_params = total_params - (6 * (8 - 2) * (3 * 384 * budget.d_expert_iso))
print(f"Built DeepSeekMoE Model: {total_params:,} total parameters ({active_params:,} active params/tok)")

checkpoint_manager = CheckpointManager(DRIVE_PROJECT_ROOT / "checkpoints")
observer = ExperimentObserver(DRIVE_PROJECT_ROOT / "logs" / "observations", PHASE_TAG)

p6_config = Phase6TrainingConfig(
    balancing_mode="selection_bias",
    router_bias_update_rate=1e-3,
    dispatch_mode="grouped",
    precision="bf16",
    grad_accum_steps=GRAD_ACCUM_STEPS,
    learning_rate=1e-3,
    min_lr=1e-4,
    weight_decay=0.1,
    total_steps=TARGET_STEPS,
    checkpoint_interval_steps=500,
    eval_interval_steps=500,
)

trainer = TrainerPhase6(
    model=model,
    config=config,
    train_bin_path=train_bin,
    val_bin_path=val_bin,
    training_config=p6_config,
    device=device.type if hasattr(device, 'type') else str(device),
)

results = trainer.train(
    time_budget_minutes=TIME_BUDGET_MINUTES,
    target_steps=TARGET_STEPS,
    phase_tag=PHASE_TAG,
    checkpoint_manager=checkpoint_manager,
    observer=observer,
    batch_size=MICRO_BATCH_SIZE,
    resume_from_best=False,
)

print("\\nPhase 6 MoE Pre-Training Finished:", results)"""),

    code_cell("""# 3. MoE Inference Verification & Routing Telemetry
import tiktoken

enc = tiktoken.get_encoding("gpt2")
prompt = "Once upon a time in a deep forest, a brave little rabbit"
tokens = enc.encode_ordinary(prompt)
x_prompt = torch.tensor([tokens], dtype=torch.long, device=device)

model.eval()
with torch.no_grad():
    generated_tokens = model.generate(x_prompt, max_new_tokens=64, temperature=0.8, top_k=40)

output_text = enc.decode(generated_tokens[0].tolist())
print("\\n=== Phase 6 MoE Generated Story ===")
print(output_text)

print("\\n=== Routing Health & Expert Bias Telemetry ===")
for i, layer in enumerate(model.get_moe_layers()):
    bias = layer.router.expert_bias.detach().cpu().tolist()
    bias_str = ", ".join(f"{b:+.4f}" for b in bias)
    print(f"Layer {i} Expert Biases: [{bias_str}]")""")
]

with open(NOTEBOOKS_DIR / "01_fresh_training.ipynb", "w", encoding="utf-8") as f:
    json.dump(make_notebook(p6_fresh_cells), f, indent=1)
print(f"[OK] Wrote {NOTEBOOKS_DIR / '01_fresh_training.ipynb'}")


# ==============================================================================
# 02_resume_training.ipynb
# ==============================================================================
p6_resume_cells = [
    markdown_cell("""# Phase 6: Resume DeepSeek-Style Sparse MoE Training

**Phase Goal**: Resumes pre-training `phase6_deepseek_moe` from the single-best checkpoint (`best_model.pt`) using `TrainerPhase6`.
- Restores model weights, optimizer state, step counter, and `StepLevelBalancingController` router bias vectors.
- Runs for an additional $N$ minutes under the same strict phase contracts and step-level balancing rules."""),

    code_cell(CELL_1_SOURCE),

    code_cell(SELF_HEALING_PRELUDE + """

# 2. Resume Phase 6 MoE Training with TrainerPhase6
from src.config import ModelConfig
from src.model.transformer import GPTModel
from src.data.drive_cache import ensure_dataset_ready
from src.training.checkpoint import CheckpointManager
from src.training.trainer_phase6 import TrainerPhase6, Phase6TrainingConfig
from src.training.adaptive_vram import get_adaptive_vram_config, format_vram_banner
from src.training.observer import ExperimentObserver

PHASE_TAG = "phase6_deepseek_moe"
# ==============================================================================
# Hardware-Adaptive GPU VRAM Utilization Policy (Resume)
# ==============================================================================
# Automatically scales micro-batch size to fully utilize available GPU VRAM.
# On NVIDIA L4 (22.5 GB), setting to 96 sequences utilizes ~88-91% VRAM (24,576 tokens/step).
# Set to an integer (e.g. 96, 112, 128) to manually override, or None for auto-tuning.
MANUAL_MICRO_BATCH_OVERRIDE = 96

# Set to an integer/float in minutes (e.g. 60.0) for a time-bounded session,
# or None to train to the full target steps without a 60-minute restriction (Phase 4 relax mode).
ADDITIONAL_MINUTES = None
CHECKPOINTS_DIR = DRIVE_PROJECT_ROOT / "checkpoints"
checkpoint_manager = CheckpointManager(CHECKPOINTS_DIR)

best_pt = CHECKPOINTS_DIR / PHASE_TAG / "best" / "best_model.pt"
if not best_pt.exists():
    raise FileNotFoundError(f"No checkpoint found at {best_pt}. Run fresh training first.")

raw_ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
config = ModelConfig(**raw_ckpt["meta"]["config"])
model = GPTModel(config).to(device)

train_bin, val_bin, manifest = ensure_dataset_ready(
    dataset_name="tinystories",
    tokenizer_name="gpt2",
    drive_project_root=DRIVE_PROJECT_ROOT,
    local_scratch_root=LOCAL_SCRATCH_ROOT
)

# Hardware-Adaptive GPU VRAM Auto-Tuning
vram_cfg = get_adaptive_vram_config(
    device=device,
    total_token_budget=212_992_000,
    block_size=256,
    model_family="moe",
    precision="bf16",
    user_batch_size=MANUAL_MICRO_BATCH_OVERRIDE,
)

MICRO_BATCH_SIZE = vram_cfg["micro_batch_size"]
GRAD_ACCUM_STEPS = vram_cfg["grad_accum_steps"]
TARGET_STEPS = vram_cfg["target_steps"]
TOKENS_PER_STEP = vram_cfg["tokens_per_step"]

print("=" * 75)
print(f"🔥 ADAPTIVE VRAM ALLOCATION (RESUME): {vram_cfg['gpu_name']} ({vram_cfg['total_vram_gb']} GB)")
print(f"  • Micro-Batch Size:       {MICRO_BATCH_SIZE} sequences per forward pass")
print(f"  • Grad Accumulation:      {GRAD_ACCUM_STEPS} step(s)")
print(f"  • Effective Batch Size:   {TOKENS_PER_STEP:,} tokens per optimizer update")
print(f"  • Target Total Steps:     {TARGET_STEPS:,} steps ({vram_cfg['total_tokens']:,} tokens)")
print("=" * 75)

p6_config = Phase6TrainingConfig(
    balancing_mode="selection_bias",
    router_bias_update_rate=1e-3,
    dispatch_mode="grouped",
    precision="bf16",
    grad_accum_steps=GRAD_ACCUM_STEPS,
    learning_rate=1e-3,
    min_lr=1e-4,
    weight_decay=0.1,
    total_steps=TARGET_STEPS,
    checkpoint_interval_steps=500,
    eval_interval_steps=500,
)

trainer = TrainerPhase6(
    model=model,
    config=config,
    train_bin_path=train_bin,
    val_bin_path=val_bin,
    training_config=p6_config,
    device=device.type if hasattr(device, 'type') else str(device),
)

observer = ExperimentObserver(DRIVE_PROJECT_ROOT / "logs" / "observations", f"{PHASE_TAG}_resumed")

results = trainer.train(
    time_budget_minutes=ADDITIONAL_MINUTES,
    target_steps=TARGET_STEPS,
    phase_tag=PHASE_TAG,
    checkpoint_manager=checkpoint_manager,
    observer=observer,
    batch_size=MICRO_BATCH_SIZE,
    resume_from_best=True,
)

print("\\nPhase 6 Resumed Training Complete:", results)"""),

    code_cell("""# 3. Sample Generation after Resumed Training
import tiktoken
enc = tiktoken.get_encoding("gpt2")
prompt = "One sunny day, a tiny owl decided to fly over the high mountain"
tokens = enc.encode_ordinary(prompt)
x_prompt = torch.tensor([tokens], dtype=torch.long, device=device)

model.eval()
with torch.no_grad():
    generated_tokens = model.generate(x_prompt, max_new_tokens=64, temperature=0.8, top_k=40)

print("\\n=== Resumed Model Generated Story ===")
print(enc.decode(generated_tokens[0].tolist()))""")
]

with open(NOTEBOOKS_DIR / "02_resume_training.ipynb", "w", encoding="utf-8") as f:
    json.dump(make_notebook(p6_resume_cells), f, indent=1)
print(f"[OK] Wrote {NOTEBOOKS_DIR / '02_resume_training.ipynb'}")


# ==============================================================================
# 03_evaluate_best_model.ipynb
# ==============================================================================
p6_eval_cells = [
    markdown_cell("""# Phase 6: Sparse DeepSeekMoE Evaluation & 4-Era Showdown

**Notebook Purpose**: Thoroughly evaluate the pre-trained **Era 4 Sparse DeepSeekMoE Model** (`best_model.pt`) and benchmark its empirical metrics against the **Era 1 (Phase 2) GPT-2 baseline**, **Era 2 (Phase 3) Modern Dynamics model**, and **Era 3 (Phase 4) Modern Dense model**.

### Architectural Stack Under Evaluation:
- **1 Isolated Shared Expert**: Always active to capture domain-invariant syntax and common knowledge.
- **8 Fine-grained Routed Experts**: Top-2 selected per token via unbiased gating softmax.
- **Auxiliary-Loss-Free Dynamic Selection Bias**: Step-level load balancing without polluting the gradient objective.
- **Contiguous Grouped Dispatch**: Dropless batched expert dispatch with full gradient flow.
- **Frontier Backbone**: RMSNorm + Rotary Position Embeddings (RoPE) + GQA ($H_{KV}=2$) + QK-Norm + FlashAttention SDPA.
- **Exact Iso-Compute Calibration**: $d_{exp}=341$ matching active FFN parameters to Phase 4 SwiGLU dense baseline ($+0.16\\%$).

### Evaluation Protocol:
1. **Checkpoint Inspection**: Reads step count, best validation loss, and elapsed training time from `best_meta.json`.
2. **Quantitative Validation Audit**: Computes exact Cross-Entropy Loss & Perplexity (PPL) over validation tokens (`val.bin`) across 20 batches.
3. **MoE Routing Entropy & Expert Utilization Analysis**: Measures token routing distribution, routing entropy, and load CV across all 6 layers.
4. **4-Era Comparative Showdown**: Head-to-head table comparing Era 1 (Phase 2), Era 2 (Phase 3), Era 3 (Phase 4), and Era 4 (Phase 6).
5. **Inference Latency & Throughput Profiling**: Autoregressive generation throughput (tokens/sec) and per-token decode latency (ms/token) with KV-caching.
6. **Qualitative Story Generation Benchmarks**: 4 diverse narrative prompts evaluated with balanced sampling.
7. **Sampling Strategy Showdown**: Greedy Decoding ($T=0.01$), Balanced Sampling ($T=0.7$, Top-$P=0.9$), and High Creativity ($T=1.0$).
8. **Phase 6 Microbenchmark Suite**: Grouped vs serial dispatch parity and routing performance."""),

    code_cell(CELL_1_SOURCE),

    code_cell(SELF_HEALING_PRELUDE + """

# 2. Load Phase 6 Best Checkpoint & Metadata
from src.training.checkpoint import CheckpointManager
from src.config import ModelConfig
from src.model.transformer import GPTModel
from src.model.moe import compute_moe_budget

PHASE_TAG = "phase6_deepseek_moe"
CHECKPOINTS_DIR = DRIVE_PROJECT_ROOT / "checkpoints"
checkpoint_manager = CheckpointManager(CHECKPOINTS_DIR)

best_pt = CHECKPOINTS_DIR / PHASE_TAG / "best" / "best_model.pt"
best_json = CHECKPOINTS_DIR / PHASE_TAG / "best" / "best_meta.json"

if not best_pt.exists():
    print(f"[NOTE] No checkpoint found yet at {best_pt}.")
    print("To generate it, run '01_fresh_training.ipynb' first!")
    meta = {}
else:
    meta = json.loads(best_json.read_text(encoding="utf-8")) if best_json.exists() else {}
    print("=" * 65)
    print(f"       BEST MODEL METRICS: {PHASE_TAG.upper()}")
    print("=" * 65)
    print(f"  • Trained Steps:       {meta.get('step', 'N/A'):,}")
    print(f"  • Best Val Loss:       {meta.get('val_loss', 'N/A')}")
    print(f"  • Val Perplexity:      {meta.get('val_ppl', 'N/A')}")
    print(f"  • Tokens Processed:    {meta.get('tokens_processed', 0):,}")
    print(f"  • Total Training Time: {meta.get('elapsed_seconds', 0) / 60:.1f} minutes")
    print("=" * 65)

    raw_ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    config = ModelConfig(**raw_ckpt["meta"]["config"])
    model = GPTModel(config).to(device)
    checkpoint_manager.load_best(PHASE_TAG, model=model, device=device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    d_exp = config.expert_hidden_dim or 341
    active_params = total_params - (config.n_layer * (config.num_routed_experts - config.num_experts_per_tok) * (3 * config.n_embd * d_exp))
    print(f"[OK] Loaded DeepSeekMoE Model ({total_params:,} total parameters | {active_params:,} active params/tok)")
    print(f"     Topology: 1 Shared Expert + {config.num_routed_experts} Routed Experts (Top-{config.num_experts_per_tok}) | d_exp={d_exp}")"""),

    code_cell("""# 3. Quantitative Validation Dataset Evaluation
from src.data.drive_cache import ensure_dataset_ready
from src.data.dataset import get_memmap_batch

if best_pt.exists():
    DATASET_NAME = "tinystories" if config.vocab_size > 1000 else "tinyshakespeare"
    TOKENIZER_NAME = "gpt2" if DATASET_NAME == "tinystories" else "char"

    train_bin, val_bin, manifest = ensure_dataset_ready(
        dataset_name=DATASET_NAME,
        tokenizer_name=TOKENIZER_NAME,
        drive_project_root=DRIVE_PROJECT_ROOT,
        local_scratch_root=LOCAL_SCRATCH_ROOT
    )

    EVAL_BATCHES = 20
    EVAL_BATCH_SIZE = 64
    print(f"Evaluating validation loss over {EVAL_BATCHES} batches (batch_size={EVAL_BATCH_SIZE}, block_size={config.block_size})...")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    losses = []
    with torch.no_grad():
        for b in range(EVAL_BATCHES):
            vx, vy = get_memmap_batch(val_bin, config.block_size, EVAL_BATCH_SIZE, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss, _ = model(vx, vy)
            losses.append(loss.item())

    mean_val_loss = sum(losses) / len(losses)
    eval_ppl = math.exp(min(20.0, mean_val_loss))

    print("-" * 55)
    print(f"  --> Phase 6 Mean Validation Loss: {mean_val_loss:.4f}")
    print(f"  --> Phase 6 Empirical PPL:        {eval_ppl:.2f}")
    print("-" * 55)
else:
    print("[SKIPPED] Checkpoint not found; run training first to evaluate on val.bin")"""),

    code_cell("""# 4. MoE Routing Distribution & Utilization Audit
if best_pt.exists():
    print("=" * 70)
    print("         MOE ROUTING HEALTH & EXPERT UTILIZATION AUDIT")
    print("=" * 70)

    moe_layers = model.get_moe_layers()
    vx, _ = get_memmap_batch(val_bin, config.block_size, 32, device)

    with torch.no_grad():
        _ = model(vx)

    num_routed = getattr(config, "num_routed_experts", 8)
    for i, layer in enumerate(moe_layers):
        stats = getattr(layer, "last_routing_stats", None) or getattr(layer, "last_stats", None) or getattr(layer.router, "last_stats", None)
        bias = getattr(layer, "expert_bias", None)
        if bias is None:
            bias = getattr(layer.router, "expert_bias")
        bias_np = bias.detach().cpu().numpy()
        counts = stats.expert_counts.cpu().numpy() if stats is not None else [0] * num_routed
        loads = (counts / max(1, counts.sum())) * 100.0

        print(f"\\n[Layer {i}]")
        print(f"  • Routing Entropy:    {stats.entropy:.4f} (max possible: {math.log(num_routed):.4f})" if stats else "  • No stats")
        print(f"  • Load CV (Std/Mean): {stats.cv_load:.4f}" if stats else "")
        print(f"  • Empty Experts:      {stats.empty_expert_count}" if stats else "")
        print(f"  • Expert Load Share:  [{', '.join(f'{l:4.1f}%' for l in loads)}]")
        print(f"  • Router Bias Vector: [{', '.join(f'{b:+.3f}' for b in bias_np)}]")
    print("=" * 70)
else:
    print("[SKIPPED] Checkpoint not found; skipping routing audit")"""),

    code_cell("""# 5. Head-to-Head 4-Era Comparative Showdown
p2_meta_path = CHECKPOINTS_DIR / "phase2_gpt2_baseline" / "best" / "best_meta.json"
p3_meta_path = CHECKPOINTS_DIR / "phase3_training_dynamics" / "best" / "best_meta.json"
p4_meta_path = CHECKPOINTS_DIR / "phase4_modern_dense" / "best" / "best_meta.json"
p6_meta_path = CHECKPOINTS_DIR / "phase6_deepseek_moe" / "best" / "best_meta.json"

p2_meta = json.loads(p2_meta_path.read_text(encoding="utf-8")) if p2_meta_path.exists() else {}
p3_meta = json.loads(p3_meta_path.read_text(encoding="utf-8")) if p3_meta_path.exists() else {}
p4_meta = json.loads(p4_meta_path.read_text(encoding="utf-8")) if p4_meta_path.exists() else {}
p6_meta = json.loads(p6_meta_path.read_text(encoding="utf-8")) if p6_meta_path.exists() else {}

print("=" * 128)
print("             4-ERA COMPARATIVE SHOWDOWN: ERA 1 vs. ERA 2 vs. ERA 3 vs. ERA 4 (SPARSE MOE)")
print("=" * 128)
header = f"{'Metric / Dimension':<22} | {'Era 1 (GPT-2)':<18} | {'Era 2 (Dynamics)':<18} | {'Era 3 (Modern Dense)':<22} | {'Era 4 (DeepSeekMoE)':<22}"
print(header)
print("-" * 128)
print(f"{'FFN Architecture':<22} | {'GELU MLP':<18} | {'GELU MLP':<18} | {'SwiGLU Dense':<22} | {'DeepSeekMoE (1S+8R, Top2)':<22}")
print(f"{'Active FFN Params':<22} | {'1,179,648/layer':<18} | {'1,179,648/layer':<18} | {'1,179,648/layer':<22} | {'1,181,568/layer (+0.16%)':<22}")
print(f"{'Total Model Params':<22} | {'29.5M':<18} | {'29.5M':<18} | {'28.7M':<22} | {'42.8M (Sparsely Activated)':<22}")
print(f"{'Attention Engine':<22} | {'Explicit O(T^2)':<18} | {'Flash SDPA':<18} | {'Flash SDPA (GQA 2KV)':<22} | {'Flash SDPA (GQA 2KV)':<22}")
print(f"{'Load Balancing':<22} | {'N/A (Dense)':<18} | {'N/A (Dense)':<18} | {'N/A (Dense)':<22} | {'Dynamic Selection Bias':<22}")
print(f"{'Training Precision':<22} | {'FP32':<18} | {'BF16 AMP':<18} | {'BF16 AMP':<22} | {'BF16 AMP':<22}")

p2_loss = p2_meta.get('val_loss', '1.3903 (historical)')
p3_loss = p3_meta.get('val_loss', '1.4218 (historical)')
p4_loss = p4_meta.get('val_loss', '1.3308 (historical)')
p6_loss = p6_meta.get('val_loss', 'Pending Run')
print(f"{'Best Validation Loss':<22} | {str(p2_loss):<18} | {str(p3_loss):<18} | {str(p4_loss):<22} | {str(p6_loss):<22}")

p2_ppl = p2_meta.get('val_ppl', '4.02 (historical)')
p3_ppl = p3_meta.get('val_ppl', '4.14 (historical)')
p4_ppl = p4_meta.get('val_ppl', '3.78 (historical)')
p6_ppl = p6_meta.get('val_ppl', 'Pending Run')
print(f"{'Validation Perplexity':<22} | {str(p2_ppl):<18} | {str(p3_ppl):<18} | {str(p4_ppl):<22} | {str(p6_ppl):<22}")

p2_tok = f"{p2_meta.get('tokens_processed', 212992000):,}"
p3_tok = f"{p3_meta.get('tokens_processed', 212992000):,}"
p4_tok = f"{p4_meta.get('tokens_processed', 212975616):,}" if p4_meta else 'Pending Run'
p6_tok = f"{p6_meta.get('tokens_processed', 0):,}" if p6_meta else 'Pending Run'
print(f"{'Tokens Processed':<22} | {p2_tok:<18} | {p3_tok:<18} | {p4_tok:<22} | {p6_tok:<22}")
print("=" * 128)"""),

    code_cell("""# 6. Inference Latency & Decode Throughput Benchmark (KV-Cache + MoE)
import tiktoken

if best_pt.exists():
    enc = tiktoken.get_encoding("gpt2")
    prompt = "Once upon a time in a magical valley, a curious young boy"
    tokens = enc.encode_ordinary(prompt)
    x_in = torch.tensor([tokens], dtype=torch.long, device=device)
    N_TOKENS = 128

    # Warmup with KV-cache
    with torch.no_grad():
        _ = model.generate(x_in, max_new_tokens=10, use_kv_cache=True)

    # Timed KV-cache decode run
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        _ = model.generate(x_in, max_new_tokens=N_TOKENS, use_kv_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    tok_per_sec = N_TOKENS / elapsed
    ms_per_tok = (elapsed / N_TOKENS) * 1000
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

    print("=" * 60)
    print("   PHASE 6 DEEPSEEKMOE INFERENCE & KV-CACHE BENCHMARK")
    print("=" * 60)
    print(f"  • Tokens Generated:     {N_TOKENS}")
    print(f"  • Elapsed Time:         {elapsed:.3f} s")
    print(f"  • Generation Speed:     {tok_per_sec:,.1f} tokens/second")
    print(f"  • Inter-Token Latency:  {ms_per_tok:.2f} ms/token")
    print(f"  • Peak VRAM Allocated:  {vram_mb:.1f} MB")
    print("=" * 60)
else:
    print("[SKIPPED] Checkpoint not found; skipping inference latency profiling")"""),

    code_cell("""# 7. Qualitative Story Generation Benchmarks
if best_pt.exists():
    PROMPTS = [
        "Once upon a time, a curious little girl named Lily found a hidden golden key in the garden.",
        "One sunny morning, a brave little rabbit decided to climb the tallest mountain in the forest.",
        "A small puppy named Toby wanted to learn how to swim in the cool river with his friends.",
        "In a peaceful village near the sea, an old sailor showed the children a mysterious seashell."
    ]

    def generate_story(prompt_text, max_new_tokens=90, temperature=0.7, top_k=40, top_p=0.9):
        tokens = enc.encode_ordinary(prompt_text)
        x = torch.tensor([tokens], dtype=torch.long, device=device)
        with torch.no_grad():
            gen_tokens = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                use_kv_cache=True
            )
        return enc.decode(gen_tokens[0].tolist())

    print("==================== GENERATION RESULTS (PHASE 6 DEEPSEEKMOE) ====================")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\\n--- [Story {i}] Balanced Sampling (Temp=0.7, Top-K=40, Top-P=0.9) ---")
        story = generate_story(prompt, max_new_tokens=90, temperature=0.7, top_k=40)
        print(story)
else:
    print("[SKIPPED] Checkpoint not found; skipping narrative generation")"""),

    code_cell("""# 8. Sampling Comparison: Greedy vs Balanced vs Creative
if best_pt.exists():
    test_prompt = "One rainy day, Mia was feeling lonely until a tiny bird tapped on her window."

    print("=== 1. GREEDY DECODING (Temp=0.01) - Maximum Likelihood ===")
    print(generate_story(test_prompt, max_new_tokens=70, temperature=0.01, top_k=1))

    print("\\n=== 2. BALANCED SAMPLING (Temp=0.7, Top-K=40, Top-P=0.9) ===")
    print(generate_story(test_prompt, max_new_tokens=70, temperature=0.7, top_k=40, top_p=0.9))

    print("\\n=== 3. HIGH CREATIVITY (Temp=1.0, Top-K=50) ===")
    print(generate_story(test_prompt, max_new_tokens=70, temperature=1.0, top_k=50))
else:
    print("[SKIPPED] Checkpoint not found; skipping sampling comparison")"""),

    code_cell("""# 9. Interactive Custom Prompt Sandbox & Phase 6 Microbenchmark Suite
if best_pt.exists():
    USER_PROMPT = "Once upon a time, two best friends discovered a mysterious flying machine in the forest."
    CUSTOM_LENGTH = 100
    CUSTOM_TEMP = 0.75

    print(f"Generating continuation for: '{USER_PROMPT}'\\n")
    result = generate_story(USER_PROMPT, max_new_tokens=CUSTOM_LENGTH, temperature=CUSTOM_TEMP, top_k=40)
    print(result)
    print("-" * 70)

# Microbenchmark Suite Execution
from src.training.benchmark_phase6 import run_phase6_benchmark_suite
print("\\nRunning DeepSeekMoE Microbenchmark Suite...")
bench_results = run_phase6_benchmark_suite(device=device.type if hasattr(device, 'type') else str(device))
print("\\n[OK] Phase 6 Evaluation and Microbenchmark Suite Completed Successfully!")""")
]

with open(NOTEBOOKS_DIR / "03_evaluate_best_model.ipynb", "w", encoding="utf-8") as f:
    json.dump(make_notebook(p6_eval_cells), f, indent=1)
print(f"[OK] Wrote {NOTEBOOKS_DIR / '03_evaluate_best_model.ipynb'}")
