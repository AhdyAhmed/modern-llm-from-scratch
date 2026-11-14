from pathlib import Path
import time
import numpy as np
import torch
from src.config import get_tiny_test_config
from src.data.dataset import MemmapDataset
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager
from src.training.optimizer import configure_optimizers
from src.training.train import Trainer


def test_checkpoint_directory_structure(tmp_path: Path):
    mgr = CheckpointManager(tmp_path / "checkpoints")
    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    optim = configure_optimizers(model)

    res = mgr.save(
        phase_tag="phase2_test",
        model=model,
        optimizer=optim,
        config=cfg,
        step=100,
        val_loss=3.5,
        tokens_processed=1000,
        elapsed_sec=10.0,
    )

    phase_dir = tmp_path / "checkpoints" / "phase2_test"
    # By default, ONLY best is saved
    assert (phase_dir / "best" / "best_model.pt").exists()
    assert (phase_dir / "best" / "best_meta.json").exists()
    assert not (phase_dir / "latest").exists()
    assert not (phase_dir / "history").exists()
    assert res["is_best"]


def test_best_model_overwrite_logic(tmp_path: Path):
    mgr = CheckpointManager(tmp_path / "checkpoints")
    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    optim = configure_optimizers(model)

    # 1. First save with val_loss = 3.5 -> should be best
    r1 = mgr.save("p2", model, optim, cfg, step=100, val_loss=3.5, tokens_processed=1000, elapsed_sec=10.0)
    assert r1["is_best"]

    # 2. Second save with val_loss = 4.0 (worse) -> should NOT be best
    r2 = mgr.save("p2", model, optim, cfg, step=200, val_loss=4.0, tokens_processed=2000, elapsed_sec=20.0)
    assert not r2["is_best"]

    best_meta = (tmp_path / "checkpoints" / "p2" / "best" / "best_meta.json").read_text()
    assert "3.5" in best_meta

    # 3. Third save with val_loss = 2.8 (better) -> should overwrite best
    r3 = mgr.save("p2", model, optim, cfg, step=300, val_loss=2.8, tokens_processed=3000, elapsed_sec=30.0)
    assert r3["is_best"]

    best_meta_new = (tmp_path / "checkpoints" / "p2" / "best" / "best_meta.json").read_text()
    assert "2.8" in best_meta_new


def test_no_history_or_latest_folders_created(tmp_path: Path):
    mgr = CheckpointManager(tmp_path / "checkpoints")
    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    optim = configure_optimizers(model)

    # Save multiple steps with improving and non-improving losses
    for step, loss in [(100, 3.5), (200, 3.8), (300, 2.9), (400, 3.1)]:
        mgr.save(
            "p2",
            model,
            optim,
            cfg,
            step=step,
            val_loss=loss,
            tokens_processed=step * 10,
            elapsed_sec=step,
        )

    phase_dir = tmp_path / "checkpoints" / "p2"
    # ONLY best folder should exist
    assert (phase_dir / "best" / "best_model.pt").exists()
    assert (phase_dir / "best" / "best_meta.json").exists()
    assert not (phase_dir / "latest").exists(), "Latest folder was created!"
    assert not (phase_dir / "history").exists(), "History folder was created!"


def test_phase_dependency_resolution(tmp_path: Path):
    mgr = CheckpointManager(tmp_path / "checkpoints")
    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    optim = configure_optimizers(model)

    # Pretrain Phase 4
    mgr.save("phase4_dense", model, optim, cfg, step=1000, val_loss=2.1, tokens_processed=50000, elapsed_sec=50.0)

    # Phase 7 SFT resolves Phase 4 dependency
    dep_ckpt = mgr.resolve_dependency("phase4_dense")
    assert dep_ckpt.name == "best_model.pt"
    assert "phase4_dense" in str(dep_ckpt)


def test_trainer_time_budget_and_resume(tmp_path: Path):
    bin_path = tmp_path / "data.bin"
    tokens = np.random.randint(0, 60, size=300).astype(np.uint16)
    tokens.tofile(bin_path)

    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    device = torch.device("cpu")
    mgr = CheckpointManager(tmp_path / "checkpoints")

    trainer = Trainer(
        model=model,
        config=cfg,
        train_bin=bin_path,
        val_bin=bin_path,
        device=device,
    )

    # Train for 0.02 minutes (1.2 seconds)
    t0 = time.time()
    res = trainer.train(
        time_budget_minutes=0.02,
        batch_size=2,
        phase_tag="test_time",
        checkpoint_manager=mgr,
        checkpoint_interval_steps=5,
        eval_interval_steps=5,
    )
    elapsed = time.time() - t0
    assert elapsed < 5.0, f"Training did not respect time budget! Elapsed: {elapsed}"
    assert trainer.current_step > 0

    first_step = trainer.current_step

    # Verify ONLY best_model.pt exists
    best_pt = tmp_path / "checkpoints" / "test_time" / "best" / "best_model.pt"
    assert best_pt.exists()
    assert not (tmp_path / "checkpoints" / "test_time" / "latest").exists()
    assert not (tmp_path / "checkpoints" / "test_time" / "history").exists()

    # Now resume training with a fresh model from the saved BEST checkpoint
    model_resumed = GPTModel(cfg)
    trainer2 = Trainer(
        model=model_resumed,
        config=cfg,
        train_bin=bin_path,
        val_bin=bin_path,
        device=device,
    )

    meta = trainer2.resume_from_checkpoint(best_pt, checkpoint_manager=mgr)

    assert trainer2.current_step == meta["step"]
    assert trainer2.current_step > 0
    assert trainer2.best_val_loss == meta["val_loss"]

    # Train for 5 more steps
    trainer2.train(
        max_steps=5,
        batch_size=2,
        phase_tag="test_time",
        checkpoint_manager=mgr,
    )
    assert trainer2.current_step == meta["step"] + 5


def test_checkpoint_manager_max_to_keep_and_save_best(tmp_path: Path):
    import json
    # Tests that CheckpointManager accepts max_to_keep=1 without TypeError
    mgr = CheckpointManager(tmp_path / "checkpoints", max_to_keep=1)
    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    optim = configure_optimizers(model)

    # Test save_best method
    res = mgr.save_best(
        model=model,
        optimizer=optim,
        step=50,
        val_loss=0.45,
        phase_tag="dpo_test",
        config=cfg,
        metadata={"preference_accuracy": 0.95},
    )
    assert res["is_best"]
    best_pt = tmp_path / "checkpoints" / "dpo_test" / "best" / "best_model.pt"
    assert best_pt.exists()
    best_meta = json.loads((tmp_path / "checkpoints" / "dpo_test" / "best" / "best_meta.json").read_text())
    assert best_meta["preference_accuracy"] == 0.95

