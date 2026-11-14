"""
Data Package (src/data/__init__.py)

Exports dataset pipelines across all phases:
- Base: `load_token_memmap`, `slice_causal_tokens`, `pad_and_collate_sequences`
- Phase 1: `ensure_dataset_ready`, `is_cache_valid`, `build_tinyshakespeare_char_pipeline`, `build_tinystories_pipeline`
- Phase 2: `MemmapDataset`, `get_memmap_batch`
- Phase 7: `SFTDataset`, `PromptTemplate`, `collate_sft_batch`
"""

from src.data.base_dataset import load_token_memmap, pad_and_collate_sequences, slice_causal_tokens
from src.data.dataset import MemmapDataset, get_memmap_batch
from src.data.dataset_cache import (
    ensure_cached_structured_dataset,
    is_dataset_cache_valid,
    load_structured_dataset_cache,
    resolve_dataset_cache_dir,
    resolve_project_cache_root,
    save_structured_dataset_cache,
)
from src.data.drive_cache import (
    build_tinyshakespeare_char_pipeline,
    build_tinystories_pipeline,
    ensure_dataset_ready,
    is_cache_valid,
)
from src.data.phase7_data import (
    PromptTemplate,
    SFTDataset,
    SFTExample,
    build_instruction_story_dataset,
    collate_sft_batch,
    get_hand_checked_sft_fixture,
    prepare_sft_pair,
)

__all__ = [
    "load_token_memmap",
    "slice_causal_tokens",
    "pad_and_collate_sequences",
    "MemmapDataset",
    "get_memmap_batch",
    "ensure_dataset_ready",
    "is_cache_valid",
    "build_tinyshakespeare_char_pipeline",
    "build_tinystories_pipeline",
    "ensure_cached_structured_dataset",
    "load_structured_dataset_cache",
    "save_structured_dataset_cache",
    "is_dataset_cache_valid",
    "resolve_dataset_cache_dir",
    "resolve_project_cache_root",
    "PromptTemplate",
    "SFTDataset",
    "SFTExample",
    "build_instruction_story_dataset",
    "collate_sft_batch",
    "prepare_sft_pair",
    "get_hand_checked_sft_fixture",
]
