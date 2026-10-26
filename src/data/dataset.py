"""
Memory-Mapped Streaming Dataset & Batch Sampling (src/data/dataset.py)

Implements:
- `MemmapDataset`: Zero-copy dataset sampling directly from disk shards using `numpy.memmap`
- `get_memmap_batch`: Low-latency batch sampler with pinned memory and async CUDA transfers
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapDataset(Dataset):
    """
    Zero-RAM Streaming Dataset wrapping flat binary `.bin` token files.

    Uses `np.memmap` to access token sequences on-demand without loading gigabytes
    of raw tokens into system RAM.
    """

    def __init__(self, bin_path: Path, block_size: int, dtype: np.dtype = np.uint16):
        self.bin_path = Path(bin_path)
        self.block_size = block_size
        self.dtype = dtype
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        self.num_samples = len(self.data) - block_size - 1
        assert self.num_samples > 0, (
            f"Dataset at {bin_path} has {len(self.data)} tokens, which is smaller "
            f"than block_size + 1 ({block_size + 1})"
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y

    def close(self):
        """Releases the underlying mmap buffer handle (critical on Windows)."""
        if hasattr(self.data, "_mmap") and self.data._mmap is not None:
            try:
                self.data._mmap.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_memmap_batch(
    bin_path: Path,
    block_size: int,
    batch_size: int,
    device: torch.device,
    dtype: np.dtype = np.uint16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Samples a random batch of (x, y) token sequences directly from a memory-mapped `.bin` shard.
    Transfers asynchronously to GPU using pinned memory when running on CUDA.
    """
    data = np.memmap(bin_path, dtype=dtype, mode="r")
    max_idx = len(data) - block_size - 1
    assert max_idx > 0, f"Binary shard {bin_path} too small for block_size {block_size}"

    ix = torch.randint(max_idx, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack(
        [torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix]
    )

    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)

    return x, y
