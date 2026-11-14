"""
Phase 7 Day 36 Training & Evaluation Subsystem: Capstone Benchmark Driver (src/training/trainer_phase7_day36.py)

Drives consolidated multi-track benchmark qualification across project models:
- Runs standardized evaluation across Fluency, SFT, DPO, and Math tracks
- Audits alignment tax against baseline language modeling performance
- Generates side-by-side qualitative comparisons on fixed prompts
- Serializes evaluation reports and artifact lineage tables
"""

import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from configs.phase7_day36_capstone import Phase7CapstoneConfig
from src.alignment.capstone import (
    AlignmentTaxAuditor,
    CapstoneEvaluator,
    CapstoneScorecard,
    ModelArtifactRecord,
    ModelLineageRegistry,
)
from src.data.phase7_day36_capstone_data import (
    QualitativePromptItem,
    build_capstone_multitrack_datasets,
    get_standardized_qualitative_prompts,
)
from src.model.phase7_day36_model import Phase7CapstoneModel, build_phase7_capstone_model


def _load_adjacent_meta_config(ckpt_path: Path) -> Optional[Dict[str, Any]]:
    """Loads configuration dictionary from best_meta.json or adjacent metadata if present."""
    ckpt_path = Path(ckpt_path)
    candidates = [
        ckpt_path.parent / "best_meta.json",
        ckpt_path.with_suffix(".json"),
        ckpt_path.parent / f"{ckpt_path.stem}_meta.json",
    ]
    for cand in candidates:
        if cand.exists():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if isinstance(meta, dict) and "config" in meta and isinstance(meta["config"], dict):
                    return meta["config"]
            except Exception:
                pass
    return None


def _reconcile_model_config(
    default_cfg: Any,
    meta_cfg: Optional[Dict[str, Any]] = None,
    sd: Optional[Dict[str, torch.Tensor]] = None,
) -> Any:
    """Safely reconciles ModelConfig using metadata and tensor shapes from checkpoint state_dict."""
    import dataclasses
    from configs.base import ModelConfig

    cfg_dict = asdict(default_cfg)
    if meta_cfg:
        valid_keys = {f.name for f in dataclasses.fields(ModelConfig)}
        for k, v in meta_cfg.items():
            if k in valid_keys:
                cfg_dict[k] = v

    if sd is not None:
        if "wpe.weight" in sd:
            cfg_dict["block_size"] = sd["wpe.weight"].shape[0]
            if sd["wpe.weight"].ndim == 2:
                cfg_dict["n_embd"] = sd["wpe.weight"].shape[1]
        if "wte.weight" in sd:
            cfg_dict["vocab_size"] = sd["wte.weight"].shape[0]
            if sd["wte.weight"].ndim == 2:
                cfg_dict["n_embd"] = sd["wte.weight"].shape[1]
        for k, v in sd.items():
            if "w_gate.weight" in k:
                cfg_dict["expert_hidden_dim"] = v.shape[0]
                cfg_dict["moe_expert_dim"] = v.shape[0]
                break

    # Guard MHA n_kv_head divisibility in case n_head was modified
    if "n_head" in cfg_dict and cfg_dict.get("n_kv_head") is not None:
        if cfg_dict["n_head"] % cfg_dict["n_kv_head"] != 0:
            cfg_dict["n_kv_head"] = cfg_dict["n_head"]

    return ModelConfig(**cfg_dict)


class CapstoneBenchmarkRunner:
    """Orchestrates comprehensive multi-track benchmarking across all models."""

    def __init__(
        self,
        config: Optional[Phase7CapstoneConfig] = None,
        registry: Optional[ModelLineageRegistry] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config or Phase7CapstoneConfig()
        self.registry = registry or ModelLineageRegistry()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() and self.config.device == "cuda" else "cpu"
        )
        self.evaluator = CapstoneEvaluator(config=self.config)
        self.scorecard = CapstoneScorecard(registry=self.registry)
        self.qualitative_prompts = get_standardized_qualitative_prompts()

    def auto_discover_checkpoints(self, search_dir: Optional[Path] = None) -> Dict[str, Path]:
        """
        Discovers model checkpoints on disk that correspond to canonical records or phase models.
        Returns a dictionary mapping phase_tag -> Path to checkpoint.
        """
        base_dir = Path(search_dir) if search_dir else Path(getattr(self.registry, "repo_root", "."))
        discovered: Dict[str, Path] = {}
        for tag, record in self.registry.records.items():
            rel_p = record.checkpoint_rel_path
            resolved = self.registry._resolve_path(rel_p)
            if resolved and resolved.exists():
                discovered[tag] = resolved
            elif (base_dir / rel_p).exists():
                discovered[tag] = base_dir / rel_p

        # Also glob any .pt checkpoints in base_dir / checkpoints
        ckpt_dir = base_dir / "checkpoints"
        if ckpt_dir.exists():
            for p in ckpt_dir.glob("**/*.pt"):
                parts = p.parts
                for tag in self.registry.CANONICAL_RECORDS:
                    if tag in parts and tag not in discovered:
                        discovered[tag] = p
        return discovered

    def load_available_models(
        self,
        checkpoint_dict: Optional[Dict[str, Path]] = None,
        device: Optional[torch.device] = None,
        model_tags: Optional[List[str]] = None,
    ) -> Dict[str, Phase7CapstoneModel]:
        """
        Dynamically loads checkpointed models discovered on disk into Phase7CapstoneModel wrappers.
        Supports:
        - Phase 6 Base MoE
        - Phase 7 SFT
        - Phase 7 LoRA (reconstructed with adapter)
        - Phase 7 DPO
        - Phase 7 GRPO
        - Dense models (Phase 2, Phase 3, Phase 4)
        """
        target_device = device or self.device
        ckpts = checkpoint_dict if checkpoint_dict is not None else self.auto_discover_checkpoints()
        loaded_models: Dict[str, Phase7CapstoneModel] = {}

        from src.config import (
            get_era1_gpt2_config,
            get_era3_modern_config,
            get_era4_moe_config,
        )
        from src.model.phase6_model import Phase6MoEModel
        from src.model.phase7_day34_model import _extract_state_dict, _safe_load_checkpoint
        from src.model.transformer import GPTModel

        for tag, ckpt_path in ckpts.items():
            if model_tags is not None and tag not in model_tags:
                continue
            if not Path(ckpt_path).exists():
                continue
            ckpt_path = Path(ckpt_path)

            try:
                # 1. Sparse DeepSeekMoE architectures (Phase 6 & Phase 7 post-training)
                if any(moe_key in tag for moe_key in ["phase6_deepseek_moe", "phase7_sft_moe", "phase7_dpo_moe", "phase7_grpo_moe", "phase7_advanced_math_sft_moe", "phase7_math_sft_moe"]):
                    raw_state = _safe_load_checkpoint(ckpt_path, map_location="cpu")
                    sd = _extract_state_dict(raw_state)
                    meta_cfg = _load_adjacent_meta_config(ckpt_path)
                    moe_cfg = _reconcile_model_config(get_era4_moe_config(), meta_cfg, sd)
                    m = Phase6MoEModel(moe_cfg)
                    m.load_state_dict(sd, strict=False)
                    m.to(target_device)
                    m.eval()
                    loaded_models[tag] = build_phase7_capstone_model(base_model=m, model_tag=tag)

                # 2. LoRA Adapter model (Phase 7 Day 33)
                elif "phase7_lora_moe" in tag:
                    # Check base weights and metadata from SFT or DeepSeekMoE to ensure exact base dimensions
                    sft_path = ckpts.get("phase7_sft_moe") or ckpts.get("phase6_deepseek_moe")
                    base_sd = None
                    base_meta = None
                    if sft_path and Path(sft_path).exists():
                        base_sd = _extract_state_dict(_safe_load_checkpoint(sft_path, map_location="cpu"))
                        base_meta = _load_adjacent_meta_config(Path(sft_path))

                    lora_meta = _load_adjacent_meta_config(ckpt_path)
                    effective_meta = base_meta or lora_meta
                    moe_cfg = _reconcile_model_config(get_era4_moe_config(), effective_meta, base_sd)

                    base_m = Phase6MoEModel(moe_cfg)
                    if base_sd is not None:
                        base_m.load_state_dict(base_sd, strict=False)

                    from src.alignment.lora import load_lora_adapter
                    lora_m, _ = load_lora_adapter(base_m, ckpt_path)
                    lora_m.to(target_device)
                    lora_m.eval()
                    loaded_models[tag] = build_phase7_capstone_model(base_model=lora_m, model_tag=tag)

                # 3. Dense models (Phase 2 GPT-2, Phase 3, Phase 4)
                elif "phase2" in tag or "phase3" in tag:
                    raw_state = _safe_load_checkpoint(ckpt_path, map_location="cpu")
                    sd = _extract_state_dict(raw_state)
                    meta_cfg = _load_adjacent_meta_config(ckpt_path)
                    gpt_cfg = _reconcile_model_config(get_era1_gpt2_config(), meta_cfg, sd)
                    m = GPTModel(gpt_cfg)
                    m.load_state_dict(sd, strict=False)
                    m.to(target_device)
                    m.eval()
                    loaded_models[tag] = build_phase7_capstone_model(base_model=m, model_tag=tag)

                elif "phase4" in tag:
                    raw_state = _safe_load_checkpoint(ckpt_path, map_location="cpu")
                    sd = _extract_state_dict(raw_state)
                    meta_cfg = _load_adjacent_meta_config(ckpt_path)
                    p4_cfg = _reconcile_model_config(get_era3_modern_config(), meta_cfg, sd)
                    m = GPTModel(p4_cfg)
                    m.load_state_dict(sd, strict=False)
                    m.to(target_device)
                    m.eval()
                    loaded_models[tag] = build_phase7_capstone_model(base_model=m, model_tag=tag)

            except Exception as e:
                print(f"[!] Warning: Could not load model for '{tag}' from {ckpt_path}: {e}")

        return loaded_models

    def run_multi_track_qualification(
        self,
        models_to_eval: Optional[Dict[str, nn.Module]] = None,
        reference_model: Optional[nn.Module] = None,
        tokenizer: Any = None,
        datasets: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Executes multi-track evaluation across provided model instances or loads registered records.
        Returns unified multi-dimensional evaluation results.
        """
        vocab_size = 50257
        if models_to_eval:
            first_m = next(iter(models_to_eval.values()))
            if hasattr(first_m, "config") and hasattr(first_m.config, "vocab_size"):
                vocab_size = first_m.config.vocab_size
            elif (
                hasattr(first_m, "base_model")
                and hasattr(first_m.base_model, "config")
                and hasattr(first_m.base_model.config, "vocab_size")
            ):
                vocab_size = first_m.base_model.config.vocab_size

        if datasets is None:
            datasets = build_capstone_multitrack_datasets(self.config, tokenizer, vocab_size=vocab_size)
        results: Dict[str, Dict[str, Any]] = {}

        if models_to_eval is not None:
            for model_tag, model in models_to_eval.items():
                model = model.to(self.device)
                model_results: Dict[str, Any] = {}

                # 1. Fluency
                if "fluency" in datasets:
                    model_results["fluency"] = self.evaluator.eval_fluency(
                        model, datasets["fluency"], self.device
                    )

                # 2. SFT
                if "sft" in datasets:
                    model_results["sft"] = self.evaluator.eval_sft(
                        model, datasets["sft"], self.device
                    )

                # 3. DPO
                if "dpo" in datasets and reference_model is not None:
                    ref = reference_model.to(self.device)
                    model_results["dpo"] = self.evaluator.eval_dpo(
                        model, ref, datasets["dpo"], self.device
                    )

                # 4. Math
                if "math" in datasets:
                    model_results["math"] = self.evaluator.eval_math(
                        model, datasets["math"], self.device, tokenizer=tokenizer
                    )

                results[model_tag] = model_results

        # Audit alignment tax against canonical records
        records = self.registry.list_all_records()
        base_record = self.registry.get_record("phase6_deepseek_moe")
        base_ppl = base_record.base_val_ppl if base_record else 3.64

        alignment_taxes: Dict[str, Dict[str, Any]] = {}
        for r in records:
            if "phase7" in r.phase_tag:
                tax = AlignmentTaxAuditor.audit_tax(
                    pre_align_ppl=base_ppl,
                    post_align_ppl=r.base_val_ppl,
                    max_tax_threshold=0.50,
                )
                alignment_taxes[r.phase_tag] = tax

        return {
            "eval_results": results,
            "alignment_taxes": alignment_taxes,
            "leaderboard_records": [asdict(r) for r in records],
        }

    def generate_qualitative_showdown(
        self,
        models: Dict[str, Phase7CapstoneModel],
        tokenizer: Any,
        max_new_tokens: int = 48,
    ) -> List[Dict[str, Any]]:
        """Generates side-by-side completions across models on the fixed prompt benchmark."""
        showdown_records = []

        for p_item in self.qualitative_prompts:
            prompt_res = {
                "track": p_item.track,
                "prompt_id": p_item.prompt_id,
                "prompt_text": p_item.prompt_text,
                "target_answer": p_item.target_answer,
                "completions": {},
            }

            raw_tokens = tokenizer.encode(p_item.prompt_text)

            for model_tag, capstone_model in models.items():
                capstone_model = capstone_model.to(self.device)
                vocab_size = getattr(getattr(capstone_model, "config", None), "vocab_size", getattr(capstone_model, "vocab_size", 50257))
                safe_tokens = [t % vocab_size for t in raw_tokens]
                enc = torch.tensor([safe_tokens], dtype=torch.long, device=self.device)

                if hasattr(capstone_model, "generate_completion"):
                    out_tokens = capstone_model.generate_completion(
                        enc,
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        top_k=40,
                    )
                elif hasattr(capstone_model, "generate"):
                    out_tokens = capstone_model.generate(
                        enc,
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        top_k=40,
                    )
                else:
                    wrapped = build_phase7_capstone_model(capstone_model)
                    out_tokens = wrapped.generate_completion(
                        enc,
                        max_new_tokens=max_new_tokens,
                        temperature=0.7,
                        top_k=40,
                    )
                generated_text = tokenizer.decode(out_tokens[0].tolist())
                prompt_res["completions"][model_tag] = generated_text

            showdown_records.append(prompt_res)

        return showdown_records

    def save_reports(
        self,
        output_dir: Optional[Path] = None,
        showdown_records: Optional[List[Dict[str, Any]]] = None,
    ):
        """Exports leaderboard markdown and CSV artifacts, and qualitative showdown reports."""
        out_path = output_dir or Path(self.config.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Leaderboard CSV
        csv_file = out_path / "capstone_leaderboard.csv"
        self.scorecard.export_leaderboard_csv(csv_file)

        # 2. Markdown Report
        md_file = out_path / "phase7_day36_capstone.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(self.scorecard.generate_leaderboard_markdown() + "\n")

        # 3. Qualitative Showdown Artifacts
        if showdown_records is not None:
            json_file = out_path / "capstone_showdown_completions.json"
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(showdown_records, f, indent=2)

            md_showdown = out_path / "phase7_day36_showdown_completions.md"
            lines = [
                "# Phase 7 Capstone Qualitative Showdown Completions",
                "",
                "Side-by-side generations across canonical models on standardized benchmark prompts.",
                "",
            ]
            for item in showdown_records:
                track = item.get("track", "").upper()
                pid = item.get("prompt_id", "")
                tgt = item.get("target_answer", "")
                tgt_str = f" (Target: `{tgt}`)" if tgt else ""
                lines.append(f"## [{track}] Prompt `{pid}`{tgt_str}")
                lines.append(f"> **Prompt**: {item.get('prompt_text', '').strip()}")
                lines.append("")
                lines.append("| Model Tag | Generated Completion |")
                lines.append("| :--- | :--- |")
                for model_tag, completion in item.get("completions", {}).items():
                    safe_comp = completion.replace("\n", " ").replace("|", "\\|").strip()
                    lines.append(f"| `{model_tag}` | {safe_comp} |")
                lines.append("")
            with open(md_showdown, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")


# Standard day aliases
Phase7Day36Config = Phase7CapstoneConfig
TrainerPhase7Day36 = CapstoneBenchmarkRunner
CapstoneTrainer = CapstoneBenchmarkRunner
