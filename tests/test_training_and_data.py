from pathlib import Path
import numpy as np
import torch
from src.config import get_tiny_test_config
from src.data.dataset import MemmapDataset, get_memmap_batch
from src.model.transformer import GPTModel
from src.training.observer import ExperimentObserver
from src.training.optimizer import configure_optimizers
from src.training.scheduler import get_cosine_lr


def test_optimizer_parameter_grouping():
    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    optimizer = configure_optimizers(model, weight_decay=0.1)

    # Two param groups: decay and no-decay
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_cosine_learning_rate():
    max_lr = 1e-3
    min_lr = 1e-4
    warmup = 10
    total = 100

    lr_0 = get_cosine_lr(0, warmup, total, max_lr, min_lr)
    assert lr_0 < max_lr

    lr_warmup = get_cosine_lr(warmup - 1, warmup, total, max_lr, min_lr)
    assert abs(lr_warmup - max_lr) < 1e-5

    lr_end = get_cosine_lr(total + 5, warmup, total, max_lr, min_lr)
    assert lr_end == min_lr


def test_memmap_dataset_and_batch(tmp_path: Path):
    bin_file = tmp_path / "test.bin"
    tokens = np.arange(100, dtype=np.uint16)
    tokens.tofile(bin_file)

    ds = MemmapDataset(bin_file, block_size=10)
    assert len(ds) == 100 - 10 - 1
    x, y = ds[0]
    assert x.shape == (10,)
    assert y.shape == (10,)
    assert (y - x == 1).all()
    ds.close()

    device = torch.device("cpu")
    bx, by = get_memmap_batch(bin_file, block_size=10, batch_size=4, device=device)
    assert bx.shape == (4, 10)
    assert by.shape == (4, 10)


def test_observer_report_generation(tmp_path: Path):
    obs = ExperimentObserver(tmp_path, "test_phase")
    device = torch.device("cpu")
    obs.start_run(device)
    obs.step(100)
    obs.record_step(
        step=10,
        train_loss=3.8,
        val_loss=3.5,
        val_ppl=33.1,
        lr=1e-3,
        speed_tok_s=5000.0,
        vram_mb=120.0,
        elapsed_min=0.5,
    )

    cfg = get_tiny_test_config()
    model = GPTModel(cfg)
    summary = obs.finalize_run(model, val_loss=3.5)

    assert summary["phase_tag"] == "test_phase"
    assert summary["val_loss"] == 3.5
    assert (tmp_path / "test_phase.md").exists()
    assert (tmp_path / "metrics_history.csv").exists()
    assert (tmp_path / "test_phase_steps.csv").exists()
