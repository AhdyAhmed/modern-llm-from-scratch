"""
Phase 7 Day 36 PyTest Suite: Capstone Showdown & Multi-Track Handoff (tests/test_phase7_day36_capstone.py)

Comprehensive test battery validating:
1. Capstone configuration presets and track definitions
2. Model lineage registry, metadata schemas, and byte size accounting
3. Multi-track dataset split construction (Fluency, SFT, DPO, Math)
4. CapstoneEvaluator track metrics (NLL, PPL, Acc, Reward margin, Pass@1, Format)
5. Alignment tax auditor and threshold bounds (Delta PPL <= 0.50)
6. Qualitative benchmark prompt items across all 4 tracks
7. Scorecard serialization to Markdown and CSV
8. Phase7CapstoneModel wrapper and autoregressive generation
9. Standard .generate() API with nucleus top-p sampling
10. Robust eval_math across diverse dataset structures
11. Multi-model qualitative showdown generation
12. Non-destructive coexistence across all project phases
"""

import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List

import pytest
import torch
import torch.nn as nn

from configs.base import ModelConfig
from configs.phase7_day36_capstone import (
    Phase7CapstoneConfig,
    get_capstone_default_config,
    get_capstone_test_config,
)
from src.alignment.capstone import (
    AlignmentTaxAuditor,
    CapstoneEvaluator,
    CapstoneScorecard,
    ModelArtifactRecord,
    ModelLineageRegistry,
)
from src.config import get_era4_moe_config, get_tiny_test_config
from src.data.phase7_day36_capstone_data import (
    QualitativePromptItem,
    SimpleTokenizerFallback,
    build_capstone_multitrack_datasets,
    get_standardized_qualitative_prompts,
)
from src.model.phase6_model import Phase6MoEModel
from src.model.phase7_day36_model import Phase7CapstoneModel, build_phase7_capstone_model
from src.model.transformer import GPTModel
from src.training.trainer_phase7_day36 import CapstoneBenchmarkRunner


@pytest.fixture
def tiny_cfg():
    return get_tiny_test_config(vocab_size=100, n_embd=32, n_head=2, block_size=128)


@pytest.fixture
def capstone_cfg():
    return get_capstone_test_config()


def test_capstone_config_presets():
    """Validates default and test configuration presets."""
    default_cfg = get_capstone_default_config()
    test_cfg = get_capstone_test_config()

    assert len(default_cfg.eval_tracks) == 4
    assert "fluency" in default_cfg.eval_tracks
    assert "sft" in default_cfg.eval_tracks
    assert "dpo" in default_cfg.eval_tracks
    assert "math" in default_cfg.eval_tracks

    assert default_cfg.get_track_metric_name("fluency") == "val_ppl"
    assert default_cfg.get_track_metric_name("sft") == "assistant_nll"
    assert default_cfg.get_track_metric_name("dpo") == "preference_accuracy"
    assert default_cfg.get_track_metric_name("math") == "pass@1_accuracy"

    assert test_cfg.device == "cpu"
    assert test_cfg.batch_size == 4


def test_model_lineage_registry():
    """Validates canonical provenance records across all project eras."""
    registry = ModelLineageRegistry()
    records = registry.list_all_records()

    assert len(records) >= 8
    eras = [r.era_name for r in records]
    assert any("Era 1" in e for e in eras)
    assert any("Era 2" in e for e in eras)
    assert any("Era 3" in e for e in eras)
    assert any("Era 4" in e for e in eras)

    for r in records:
        assert r.total_params > 0
        assert r.trainable_params > 0
        assert r.trainable_pct > 0.0
        assert r.checkpoint_bytes > 0
        assert r.best_step > 0
        assert r.primary_metric_name != ""
        assert r.base_val_ppl > 0.0


def test_multitrack_dataset_splits(capstone_cfg):
    """Validates construction of held-out test datasets across all 4 tracks."""
    datasets = build_capstone_multitrack_datasets(capstone_cfg, vocab_size=100)

    for track in ["fluency", "sft", "dpo", "math"]:
        assert track in datasets
        assert len(datasets[track]) == capstone_cfg.max_eval_samples[track]

    # Verify fluency sequence indexing
    fl_sample = datasets["fluency"][0]
    assert "input_ids" in fl_sample
    assert "labels" in fl_sample
    assert fl_sample["input_ids"].shape == fl_sample["labels"].shape

    # Verify SFT indexing
    sft_sample = datasets["sft"][0]
    assert "input_ids" in sft_sample
    assert "labels" in sft_sample
    assert sft_sample["input_ids"].shape == (128,)

    # Verify DPO indexing
    dpo_sample = datasets["dpo"][0]
    assert "chosen_input_ids" in dpo_sample
    assert "rejected_input_ids" in dpo_sample

    # Verify Math indexing
    math_sample = datasets["math"][0]
    assert "prompt_ids" in math_sample
    assert "ground_truth" in math_sample


def test_capstone_evaluator_fluency(tiny_cfg, capstone_cfg):
    """Validates fluency track loss and perplexity evaluation."""
    evaluator = CapstoneEvaluator(capstone_cfg)
    model = GPTModel(tiny_cfg).eval()
    datasets = build_capstone_multitrack_datasets(capstone_cfg, vocab_size=tiny_cfg.vocab_size)

    res = evaluator.eval_fluency(model, datasets["fluency"], torch.device("cpu"))
    assert "val_loss" in res
    assert "val_ppl" in res
    assert res["val_loss"] > 0.0
    assert res["val_ppl"] >= 1.0


def test_capstone_evaluator_sft(tiny_cfg, capstone_cfg):
    """Validates SFT assistant-only NLL and token accuracy evaluation."""
    evaluator = CapstoneEvaluator(capstone_cfg)
    model = GPTModel(tiny_cfg).eval()
    datasets = build_capstone_multitrack_datasets(capstone_cfg, vocab_size=tiny_cfg.vocab_size)

    res = evaluator.eval_sft(model, datasets["sft"], torch.device("cpu"))
    assert "assistant_nll" in res
    assert "assistant_ppl" in res
    assert "token_accuracy" in res
    assert res["assistant_nll"] > 0.0
    assert 0.0 <= res["token_accuracy"] <= 1.0


def test_capstone_evaluator_dpo(tiny_cfg, capstone_cfg):
    """Validates DPO pairwise preference accuracy and implicit reward margin evaluation."""
    evaluator = CapstoneEvaluator(capstone_cfg)
    pol = GPTModel(tiny_cfg).eval()
    ref = GPTModel(tiny_cfg).eval()
    datasets = build_capstone_multitrack_datasets(capstone_cfg, vocab_size=tiny_cfg.vocab_size)

    res = evaluator.eval_dpo(pol, ref, datasets["dpo"], torch.device("cpu"))
    assert "dpo_loss" in res
    assert "preference_accuracy" in res
    assert "reward_margin" in res
    # At identical policy and reference, step-0 loss should be close to ln(2)
    assert abs(res["dpo_loss"] - math.log(2.0)) < 0.10


def test_capstone_evaluator_math(tiny_cfg, capstone_cfg):
    """Validates math reasoning regex answer verification and format adherence."""
    evaluator = CapstoneEvaluator(capstone_cfg)
    model = GPTModel(tiny_cfg).eval()
    datasets = build_capstone_multitrack_datasets(capstone_cfg, vocab_size=tiny_cfg.vocab_size)

    res = evaluator.eval_math(model, datasets["math"], torch.device("cpu"))
    assert "pass@1_accuracy" in res
    assert "format_adherence" in res
    assert 0.0 <= res["pass@1_accuracy"] <= 1.0
    assert 0.0 <= res["format_adherence"] <= 1.0


def test_alignment_tax_auditor():
    """Validates calculation of alignment tax and Delta PPL bounds."""
    # Compliant case (observed Day 35 GRPO)
    ok_res = AlignmentTaxAuditor.audit_tax(pre_align_ppl=3.64, post_align_ppl=3.82, max_tax_threshold=0.50)
    assert ok_res["tax_passed"] is True
    assert abs(ok_res["delta_ppl"] - 0.18) < 1e-4

    # Degraded policy case
    bad_res = AlignmentTaxAuditor.audit_tax(pre_align_ppl=3.64, post_align_ppl=4.50, max_tax_threshold=0.50)
    assert bad_res["tax_passed"] is False
    assert bad_res["delta_ppl"] > 0.50


def test_qualitative_prompt_benchmark():
    """Validates standardized benchmark prompts across all 4 tracks."""
    prompts = get_standardized_qualitative_prompts()
    assert len(prompts) >= 8

    by_track: Dict[str, List[QualitativePromptItem]] = {}
    for p in prompts:
        by_track.setdefault(p.track, []).append(p)

    assert len(by_track["fluency"]) >= 2
    assert len(by_track["sft"]) >= 2
    assert len(by_track["dpo"]) >= 1
    assert len(by_track["math"]) >= 3

    for m_item in by_track["math"]:
        assert m_item.target_answer is not None
        assert m_item.target_answer.isdigit()


def test_capstone_scorecard_export(tmp_path):
    """Validates scorecard serialization to Markdown and CSV."""
    registry = ModelLineageRegistry()
    scorecard = CapstoneScorecard(registry)

    md = scorecard.generate_leaderboard_markdown()
    assert "# Project Master Leaderboard" in md
    assert "phase2_gpt2_baseline" in md
    assert "phase6_deepseek_moe" in md

    csv_file = tmp_path / "leaderboard.csv"
    scorecard.export_leaderboard_csv(csv_file)
    assert csv_file.exists()
    content = csv_file.read_text(encoding="utf-8")
    assert "phase_tag,era_name" in content
    assert "phase7_grpo_moe" in content


def test_phase7_capstone_model_generation(tiny_cfg):
    """Validates Phase7CapstoneModel wrapper and autoregressive completion generation."""
    base_m = GPTModel(tiny_cfg)
    capstone_m = build_phase7_capstone_model(base_model=base_m, model_tag="test_capstone")

    summary = capstone_m.get_parameter_summary()
    assert summary["model_tag"] == "test_capstone"
    assert summary["total_params"] > 0
    assert summary["trainable_pct"] == 100.0

    prompt = torch.randint(0, tiny_cfg.vocab_size, (1, 8))
    out = capstone_m.generate_completion(prompt, max_new_tokens=10, temperature=0.7)
    assert out.shape == (1, 18)


def test_capstone_model_first_class_generate(tiny_cfg):
    """Validates first-class .generate() API, top-p nucleus sampling, and config properties."""
    base_m = GPTModel(tiny_cfg)
    capstone_m = build_phase7_capstone_model(base_model=base_m, model_tag="capstone_gen")

    assert capstone_m.block_size == tiny_cfg.block_size
    assert capstone_m.vocab_size == tiny_cfg.vocab_size
    assert capstone_m.config is not None

    prompt = torch.randint(0, tiny_cfg.vocab_size, (1, 6))
    # Test greedy decoding
    greedy_out = capstone_m.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert greedy_out.shape == (1, 11)

    # Test nucleus top-p decoding
    topp_out = capstone_m.generate(prompt, max_new_tokens=5, temperature=0.8, top_p=0.9, top_k=20)
    assert topp_out.shape == (1, 11)


def test_eval_math_custom_dataset_and_real_generation(tiny_cfg, capstone_cfg):
    """Validates eval_math with custom dataset format and real model generation."""
    evaluator = CapstoneEvaluator(capstone_cfg)
    model = build_phase7_capstone_model(base_model=GPTModel(tiny_cfg))
    tok = SimpleTokenizerFallback(vocab_size=tiny_cfg.vocab_size)

    custom_dataset = [
        {"prompt": "Problem: What is 2 + 2?\nAnswer:", "ground_truth": "4"},
        {"prompt": "Problem: What is 5 - 3?\nAnswer:", "ground_truth": "2"},
    ]
    res = evaluator.eval_math(model, custom_dataset, torch.device("cpu"), tokenizer=tok)
    assert "pass@1_accuracy" in res
    assert "format_adherence" in res
    assert 0.0 <= res["pass@1_accuracy"] <= 1.0


def test_qualitative_showdown_generation(tiny_cfg, capstone_cfg):
    """Validates side-by-side prompt showdown generation across multiple models."""
    runner = CapstoneBenchmarkRunner(config=capstone_cfg)
    tok = SimpleTokenizerFallback(vocab_size=tiny_cfg.vocab_size)

    m1 = build_phase7_capstone_model(base_model=GPTModel(tiny_cfg), model_tag="m1")
    m2 = build_phase7_capstone_model(base_model=GPTModel(tiny_cfg), model_tag="m2")

    showdown = runner.generate_qualitative_showdown(
        models={"model_a": m1, "model_b": m2},
        tokenizer=tok,
        max_new_tokens=8,
    )
    assert len(showdown) == len(runner.qualitative_prompts)
    first_record = showdown[0]
    assert "model_a" in first_record["completions"]
    assert "model_b" in first_record["completions"]


def test_runner_auto_discover_and_prebuilt_datasets(capstone_cfg):
    """Validates checkpoint auto-discovery and running multi-track qualification with prebuilt datasets."""
    runner = CapstoneBenchmarkRunner(config=capstone_cfg)
    discovered = runner.auto_discover_checkpoints()
    assert isinstance(discovered, dict)

    # Prebuild datasets and verify reuse without error
    datasets = build_capstone_multitrack_datasets(capstone_cfg)
    qual_res = runner.run_multi_track_qualification(datasets=datasets)
    assert "alignment_taxes" in qual_res
    assert "leaderboard_records" in qual_res
    assert len(qual_res["leaderboard_records"]) >= 8


def test_eval_math_dataloader_and_raw_model_showdown(tiny_cfg, capstone_cfg):
    """Validates eval_math with iterable/generator items and qualitative showdown with raw unwrapped GPTModel."""
    evaluator = CapstoneEvaluator(capstone_cfg)
    raw_model = GPTModel(tiny_cfg)
    tok = SimpleTokenizerFallback(vocab_size=tiny_cfg.vocab_size)

    # Iterable/generator without __getitem__ or .examples
    def custom_item_generator():
        yield {"prompt": "Solve: 10 - 4 = ?", "ground_truth": "6"}
        yield {"prompt": "Solve: 3 + 3 = ?", "ground_truth": "6"}

    res = evaluator.eval_math(raw_model, custom_item_generator(), torch.device("cpu"), tokenizer=tok)
    assert res["pass@1_accuracy"] >= 0.0
    assert res["format_adherence"] >= 0.0

    # Qualitative showdown with raw unwrapped GPTModel (not wrapped in Phase7CapstoneModel)
    runner = CapstoneBenchmarkRunner(config=capstone_cfg)
    showdown = runner.generate_qualitative_showdown(
        models={"raw_gpt": raw_model},
        tokenizer=tok,
        max_new_tokens=6,
    )
    assert len(showdown) == len(runner.qualitative_prompts)
    assert "raw_gpt" in showdown[0]["completions"]


def test_capstone_improvements_and_edge_cases(tiny_cfg, capstone_cfg):
    """Validates 1D prompt handling, selective multitrack building, dynamic SFT padding, and NaN tax audits."""
    # 1. 1D prompt handling on Phase7CapstoneModel
    model = build_phase7_capstone_model(base_model=GPTModel(tiny_cfg))
    prompt_1d = torch.randint(0, tiny_cfg.vocab_size, (5,))
    out_1d = model.generate_completion(prompt_1d, max_new_tokens=4, temperature=0.7)
    assert out_1d.dim() == 1
    assert out_1d.size(0) == 9

    # 2. Selective multitrack building
    selective_cfg = Phase7CapstoneConfig(eval_tracks=("fluency", "math"))
    sub_ds = build_capstone_multitrack_datasets(selective_cfg)
    assert "fluency" in sub_ds
    assert "math" in sub_ds
    assert "sft" not in sub_ds
    assert "dpo" not in sub_ds

    # 3. Dynamic SFT batch padding with unequal lengths
    from src.alignment.dataset import collate_sft_batch
    batch_items = [
        {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])},
        {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([4, 5])},
    ]
    collated = collate_sft_batch(batch_items, pad_token_id=0)
    assert collated["input_ids"].shape == (2, 3)
    assert collated["labels"].shape == (2, 3)
    assert collated["labels"][1, 2].item() == -100

    # 4. NaN / Inf alignment tax rejection
    tax_nan = AlignmentTaxAuditor.audit_tax(pre_align_ppl=3.64, post_align_ppl=float("nan"))
    assert not tax_nan["tax_passed"]
    tax_inf = AlignmentTaxAuditor.audit_tax(pre_align_ppl=3.64, post_align_ppl=float("inf"))
    assert not tax_inf["tax_passed"]


def test_runner_load_models_and_showdown_artifact_export(tiny_cfg, capstone_cfg):
    """Validates model loading dispatch and full showdown artifact export (JSON + Markdown)."""
    runner = CapstoneBenchmarkRunner(config=capstone_cfg)
    m = build_phase7_capstone_model(base_model=GPTModel(tiny_cfg), model_tag="test_m")
    tok = SimpleTokenizerFallback(vocab_size=tiny_cfg.vocab_size)

    showdown = runner.generate_qualitative_showdown(models={"test_m": m}, tokenizer=tok, max_new_tokens=5)
    assert len(showdown) == len(runner.qualitative_prompts)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        runner.save_reports(output_dir=tmp_path, showdown_records=showdown)
        assert (tmp_path / "capstone_leaderboard.csv").exists()
        assert (tmp_path / "phase7_day36_capstone.md").exists()
        assert (tmp_path / "capstone_showdown_completions.json").exists()
        assert (tmp_path / "phase7_day36_showdown_completions.md").exists()


def test_runner_dynamic_checkpoint_dimension_reconciliation(capstone_cfg):
    """Verifies that runner dynamically reconciles block_size, vocab_size, and expert_hidden_dim across eras."""
    import json
    from configs.phase2 import get_phase2_config
    from configs.phase6 import get_phase6_config
    from configs.phase7_day33_lora import Phase7LoRAConfig
    from src.alignment.lora import apply_lora_to_model, save_lora_adapter

    runner = CapstoneBenchmarkRunner(config=capstone_cfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Phase 2 with block_size=256, vocab_size=50257
        p2_dir = tmp / "phase2"
        p2_dir.mkdir()
        p2_cfg = get_phase2_config(vocab_size=50257, block_size=256, n_layer=1, n_head=2, n_embd=64)
        p2_m = GPTModel(p2_cfg)
        p2_ckpt = p2_dir / "best_model.pt"
        torch.save({"model_state_dict": p2_m.state_dict()}, p2_ckpt)
        with open(p2_dir / "best_meta.json", "w") as f:
            json.dump({"config": {"vocab_size": 50257, "block_size": 256, "n_embd": 64, "n_head": 2, "n_layer": 1}}, f)

        # 2. Phase 6 / SFT with expert_hidden_dim=96, vocab_size=50257
        p6_dir = tmp / "phase7_sft_moe"
        p6_dir.mkdir()
        p6_cfg = get_phase6_config(vocab_size=50257, block_size=128, n_layer=1, n_head=2, n_embd=64, expert_hidden_dim=96, moe_expert_dim=96)
        p6_m = Phase6MoEModel(p6_cfg)
        p6_ckpt = p6_dir / "best_model.pt"
        torch.save({"model_state_dict": p6_m.state_dict()}, p6_ckpt)
        with open(p6_dir / "best_meta.json", "w") as f:
            json.dump({"config": {"vocab_size": 50257, "block_size": 128, "n_embd": 64, "n_head": 2, "n_layer": 1, "expert_hidden_dim": 96, "moe_expert_dim": 96}}, f)

        # 3. LoRA adapter referencing the SFT model
        lora_dir = tmp / "phase7_lora_moe"
        lora_dir.mkdir()
        lora_cfg = Phase7LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
        lora_m, _ = apply_lora_to_model(p6_m, lora_cfg)
        lora_ckpt = lora_dir / "lora_adapter.pt"
        save_lora_adapter(lora_m, lora_ckpt, lora_cfg)
        with open(lora_dir / "best_meta.json", "w") as f:
            json.dump({"config": {"vocab_size": 50257, "block_size": 128, "n_embd": 64, "n_head": 2, "n_layer": 1, "expert_hidden_dim": 96, "moe_expert_dim": 96}}, f)

        ckpt_dict = {
            "phase2_gpt2_baseline": p2_ckpt,
            "phase7_sft_moe": p6_ckpt,
            "phase7_lora_moe": lora_ckpt,
        }

        loaded = runner.load_available_models(checkpoint_dict=ckpt_dict)
        assert "phase2_gpt2_baseline" in loaded
        assert "phase7_sft_moe" in loaded
        assert "phase7_lora_moe" in loaded
        assert loaded["phase2_gpt2_baseline"].base_model.wpe.weight.shape[0] == 256
        assert loaded["phase7_sft_moe"].base_model.blocks[0].ffn._impl.shared_experts[0].w_gate.weight.shape[0] == 96
        assert loaded["phase7_lora_moe"].base_model.blocks[0].ffn._impl.shared_experts[0].w_gate.weight.shape[0] == 96


def test_nondestructive_coexistence(tiny_cfg):
    """Guarantees operational integrity of all completed phases alongside Day 36."""
    from src.model.phase7_day32_model import Phase7SFTModel
    from src.model.phase7_day33_model import Phase7LoRAModel
    from src.model.phase7_day34_model import Phase7DPOModel
    from src.model.phase7_day35_model import Phase7GRPOModel

    m_gpt2 = GPTModel(tiny_cfg)
    m_moe = Phase6MoEModel(get_era4_moe_config(vocab_size=100, n_embd=32, n_head=2, block_size=128, n_layer=1))
    m_capstone = build_phase7_capstone_model(base_model=m_moe)

    assert m_gpt2 is not None
    assert m_moe is not None
    assert m_capstone is not None
