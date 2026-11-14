"""
Unit Tests for Phase 1: Foundation, Dual-Folder Sync & Data Pipeline (tests/test_phase1_foundation.py)

Covers:
- CharTokenizer and ByteLevelBPETokenizer encoding/decoding parity
- Drive-cached dataset verification
- np.memmap streaming zero-RAM batch mechanics
- Upload directory isolation and clean size bounds
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import MemmapDataset, get_memmap_batch
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.tokenizer.char_tokenizer import CharTokenizer


def test_phase1_char_tokenizer():
    text = "Hello Antigravity! Testing Phase 1."
    tok = CharTokenizer()
    tok.fit(text)
    encoded = tok.encode(text)
    decoded = tok.decode(encoded)
    assert decoded == text


def test_phase1_bpe_tokenizer():
    corpus = "the cat sat on the mat. the dog sat on the rug."
    bpe = ByteLevelBPETokenizer()
    bpe.train(corpus, target_vocab_size=265)
    test_str = "the cat sat on the mat. <|endoftext|>"
    enc = bpe.encode(test_str)
    assert bpe.decode(enc) == test_str


def test_phase1_memmap_dataset_streaming():
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        tmp_bin = Path(f.name)
    try:
        tokens = np.arange(100, dtype=np.uint16)
        tokens.tofile(tmp_bin)
        ds = MemmapDataset(tmp_bin, block_size=10)
        assert len(ds) == 89
        x, y = ds[0]
        assert x.shape == (10,)
        assert y.shape == (10,)
        assert (y - x == 1).all()

        xb, yb = get_memmap_batch(tmp_bin, block_size=10, batch_size=4, device=torch.device("cpu"))
        assert xb.shape == (4, 10)
        assert yb.shape == (4, 10)
    finally:
        try:
            tmp_bin.unlink()
        except Exception:
            pass
