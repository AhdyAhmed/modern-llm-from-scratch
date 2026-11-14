"""
Phase 1 Configuration: Foundation, Dual-Folder Sync & Data Pipeline (configs/phase1.py)

Defines configurations for character and BPE tokenizers, Drive dataset caching,
and zero-copy np.memmap binary streaming.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Phase1DataConfig:
    """Configuration for Phase 1 data pipeline and tokenization."""
    dataset_name: str = "tinystories"
    tokenizer_type: str = "bpe"        # "char" or "bpe"
    vocab_size: int = 50257
    block_size: int = 512
    cache_dir: Path = Path("data_cache")
    pin_memory: bool = True
    num_workers: int = 0
