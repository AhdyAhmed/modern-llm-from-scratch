"""
Phase 1 Pre-Flight Verification Suite (scripts/verify_phase1.py)

Performs comprehensive diagnostic checks on Phase 1:
1. Character & Byte-Level BPE tokenizers lossless round-trip.
2. Zero-RAM np.memmap streaming & batching mechanics.
3. Upload workspace size assertion (< 5.0 MB) & binary isolation.
"""

import gc
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from scripts.verify_common import execute_audit_suite, run_check
from src.data.dataset import MemmapDataset, get_memmap_batch
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.tokenizer.char_tokenizer import CharTokenizer


def check_tokenizer_roundtrip() -> str:
    test_str = "Pre-flight verification for GPT from scratch! <|endoftext|>"
    # 1. Char tokenizer
    ctok = CharTokenizer()
    ctok.fit(test_str)
    assert ctok.decode(ctok.encode(test_str)) == test_str

    # 2. ByteLevel BPE tokenizer
    bpe = ByteLevelBPETokenizer()
    bpe.train("Hello world from scratch! Hello world again and again!", target_vocab_size=270)
    encoded = bpe.encode("Hello world from scratch! <|endoftext|>")
    decoded = bpe.decode(encoded)
    assert decoded == "Hello world from scratch! <|endoftext|>"
    return "Both Char and Byte-Level BPE tokenizers passed 100% lossless round-trip"


def check_memmap_streaming() -> str:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        tmp_bin = Path(f.name)
    try:
        tokens = np.arange(100, dtype=np.uint16)
        tokens.tofile(tmp_bin)
        ds = MemmapDataset(tmp_bin, block_size=10)
        assert len(ds) == 89
        bx, by = get_memmap_batch(tmp_bin, block_size=10, batch_size=4, device=torch.device("cpu"))
        assert bx.shape == (4, 10)
        assert (by - bx == 1).all()

        if hasattr(ds.data, "_mmap") and ds.data._mmap is not None:
            ds.data._mmap.close()
        del ds, bx, by
        gc.collect()

        return "Zero-RAM memmap batching verified (correct token slicing, y = x[1:])"
    finally:
        try:
            if tmp_bin.exists():
                tmp_bin.unlink()
        except PermissionError:
            pass


def check_upload_isolation() -> str:
    upload_dir = repo_root.parent / "gpt-from-scratch-upload"
    if not upload_dir.exists():
        return "Upload folder not found (skipped)"

    forbidden = {".bin", ".parquet", ".arrow", ".pt", ".pth", ".tar", ".gz"}
    heavy_files = []
    total_bytes = 0
    upload_dir = upload_dir.resolve()
    for f in upload_dir.rglob("*"):
        if f.is_file():
            rel = f.relative_to(upload_dir)
            if any(part.startswith(".") for part in rel.parts) or "data_cache" in rel.parts or "checkpoints" in rel.parts:
                continue
            total_bytes += f.stat().st_size
            if f.suffix.lower() in forbidden:
                heavy_files.append(f.name)

    total_mb = total_bytes / (1024 * 1024)
    assert not heavy_files, f"Heavy binary files leaked into upload folder: {heavy_files}"
    assert total_mb < 5.0, f"Upload directory exceeds 5MB ({total_mb:.2f}MB)"
    return f"Upload workspace clean: {total_mb:.2f} MB (< 5.0 MB limit), 0 heavy binary leaks"


def main():
    checks: List[Tuple[str, Callable[[], str]]] = [
        ("Tokenizer Lossless Round-Trip", check_tokenizer_roundtrip),
        ("Memmap Zero-RAM Streaming", check_memmap_streaming),
        ("Upload Workspace Sync & Isolation", check_upload_isolation),
    ]

    ok = execute_audit_suite(
        title="gpt-from-scratch: PHASE 1 FOUNDATION PRE-FLIGHT VERIFICATION",
        checks=checks,
        success_msg="Phase 1 Foundation and Data pipeline verified. Ready for Phase 2.",
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
