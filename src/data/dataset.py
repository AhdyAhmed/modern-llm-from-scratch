"""
Dataset Package (src/data/dataset.py)

Central dataset exports. Delegates to Phase 2 data loader and central base dataset.
"""

from src.data.base_dataset import load_token_memmap, pad_and_collate_sequences, slice_causal_tokens
from src.data.phase2_data import MemmapDataset, get_memmap_batch

__all__ = [
    "MemmapDataset",
    "get_memmap_batch",
    "load_token_memmap",
    "slice_causal_tokens",
    "pad_and_collate_sequences",
]
