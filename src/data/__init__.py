"""
Data Pipeline & Streaming Package (src/data/__init__.py)

Exposes:
- `ensure_dataset_ready`: Smart Drive cache resolution and NVMe staging engine
- `is_cache_valid`: Integrity check for tokenized datasets
- `build_tinyshakespeare_char_pipeline`: Built-in char-level dataset downloader
- `MemmapDataset`: Zero-RAM torch Dataset for flat memory-mapped `.bin` shards
- `get_memmap_batch`: Fast asynchronous batch sampler with GPU pinned memory
"""

from src.data.dataset import MemmapDataset, get_memmap_batch
from src.data.drive_cache import (
    REQUIRED_FILES,
    build_tinyshakespeare_char_pipeline,
    ensure_dataset_ready,
    is_cache_valid,
)

__all__ = [
    "REQUIRED_FILES",
    "ensure_dataset_ready",
    "is_cache_valid",
    "build_tinyshakespeare_char_pipeline",
    "MemmapDataset",
    "get_memmap_batch",
]
