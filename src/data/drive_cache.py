"""
Smart Google Drive & Colab Dataset Pipeline (src/data/drive_cache.py)

Resolves and caches datasets directly inside the Google Drive project folder
(`gpt-from-scratch-upload/data_cache/<dataset_name>/<tokenizer_name>/`).
- Cache Hit: Bypasses network downloads, validates shards, and stages sequentially
  to Colab's ephemeral local NVMe for near-zero latency memmap I/O.
- Cache Miss: Automatically downloads dataset, runs tokenization pipeline,
  persists binary shards to Google Drive, and stages locally.
"""

import json
import os
import pickle
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

REQUIRED_FILES = ("train.bin", "val.bin", "meta.pkl", "manifest.json")

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINY_STORIES_VAL_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
)
TINY_STORIES_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
)


def download_url_authenticated(url: str, dest_path: Path):
    """Downloads a file with optional Hugging Face Bearer authentication token."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from dotenv import load_dotenv
            load_dotenv()
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        except ImportError:
            pass
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            pass

    headers = {"User-Agent": "gpt-from-scratch/1.0"}
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as f_out:
        shutil.copyfileobj(resp, f_out)


def is_cache_valid(cache_dir: Path, expected_vocab_size: Optional[int] = None) -> bool:
    """Verify all required binary shards and manifest metadata exist and are non-empty."""
    if not cache_dir.exists():
        return False
    for fname in REQUIRED_FILES:
        fpath = cache_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            return False
    try:
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete" or manifest.get("train_tokens", 0) <= 0:
            return False
        if expected_vocab_size is not None and manifest.get("vocab_size") != expected_vocab_size:
            return False
        return True
    except Exception:
        return False


def build_tinyshakespeare_char_pipeline(output_dir: Path) -> Dict:
    """Download TinyShakespeare and build char-level `train.bin`, `val.bin`, and `meta.pkl`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_txt_path = output_dir / "input.txt"
    if not raw_txt_path.exists():
        print(f"Downloading TinyShakespeare from {TINY_SHAKESPEARE_URL}...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, raw_txt_path)

    data = raw_txt_path.read_text(encoding="utf-8")
    chars = sorted(list(set(data)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    # 90% train, 10% val split
    n = len(data)
    train_data = data[: int(n * 0.9)]
    val_data = data[int(n * 0.9) :]

    train_ids = np.array([stoi[c] for c in train_data], dtype=np.uint16)
    val_ids = np.array([stoi[c] for c in val_data], dtype=np.uint16)

    train_ids.tofile(output_dir / "train.bin")
    val_ids.tofile(output_dir / "val.bin")

    meta = {"vocab_size": vocab_size, "itos": itos, "stoi": stoi, "tokenizer": "char"}
    with open(output_dir / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    if raw_txt_path.exists():
        raw_txt_path.unlink()

    return {
        "dataset_name": "tinyshakespeare",
        "tokenizer_name": "char",
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "created_at_unix": time.time(),
        "status": "complete",
    }


def build_tinystories_pipeline(output_dir: Path, max_train_bytes: Optional[int] = None) -> Dict:
    """
    Downloads TinyStories and tokenizes using GPT-2 BPE into flat uint16 binary shards.
    Produces high-quality, fluent story generation for 15M-85M parameter models.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        eot_token = enc.eot_token
    except ImportError:
        raise ImportError("tiktoken is required for TinyStories tokenization. Run: pip install tiktoken")

    val_txt_path = output_dir / "tinystories_val.txt"
    train_txt_path = output_dir / "tinystories_train.txt"

    # 1. Download Validation Shard (~20MB)
    if not val_txt_path.exists():
        print(f"Downloading TinyStories validation shard from {TINY_STORIES_VAL_URL}...")
        download_url_authenticated(TINY_STORIES_VAL_URL, val_txt_path)

    val_text = val_txt_path.read_text(encoding="utf-8")
    val_ids = np.array(enc.encode_ordinary(val_text), dtype=np.uint16)
    val_ids.tofile(output_dir / "val.bin")
    val_txt_path.unlink()
    print(f"Tokenized TinyStories validation: {len(val_ids):,} tokens")

    # 2. Download Training Shard
    if not train_txt_path.exists():
        print(f"Downloading TinyStories training data from {TINY_STORIES_TRAIN_URL}...")
        download_url_authenticated(TINY_STORIES_TRAIN_URL, train_txt_path)

    # Stream in chunks to keep RAM light
    train_tokens_list = []
    chunk_size = 50 * 1024 * 1024  # 50MB chunks
    bytes_read = 0
    with open(train_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            tokens = enc.encode_ordinary(chunk)
            train_tokens_list.extend(tokens)
            bytes_read += len(chunk.encode("utf-8"))
            if max_train_bytes and bytes_read >= max_train_bytes:
                break

    train_ids = np.array(train_tokens_list, dtype=np.uint16)
    train_ids.tofile(output_dir / "train.bin")
    train_txt_path.unlink()
    print(f"Tokenized TinyStories training: {len(train_ids):,} tokens")

    meta = {
        "vocab_size": enc.n_vocab,
        "tokenizer": "gpt2_bpe",
        "eot_token": eot_token,
    }
    with open(output_dir / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    return {
        "dataset_name": "tinystories",
        "tokenizer_name": "gpt2",
        "vocab_size": enc.n_vocab,
        "dtype": "uint16",
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "created_at_unix": time.time(),
        "status": "complete",
    }


DATASET_BUILDERS: Dict[str, Callable[[Path], Dict]] = {
    "tinyshakespeare": build_tinyshakespeare_char_pipeline,
    "tinystories": build_tinystories_pipeline,
}


def ensure_dataset_ready(
    dataset_name: str = "tinyshakespeare",
    tokenizer_name: str = "char",
    drive_project_root: Optional[Path] = None,
    local_scratch_root: Optional[Path] = None,
    expected_vocab_size: Optional[int] = None,
    build_pipeline_fn: Optional[Callable[[Path], Dict]] = None,
) -> Tuple[Path, Path, Dict]:
    """
    Primary entrypoint for all local and Google Colab training phases:
    1. Checks if `drive_project_root/data_cache/<dataset_name>/<tokenizer_name>` exists.
    2. Cache Hit: skips downloading/tokenizing and stages `.bin` files to fast local NVMe.
    3. Cache Miss: runs `build_pipeline_fn`, persists `.bin` shards to Drive, and stages locally.
    """
    drive_root = drive_project_root or Path(".")
    drive_cache_dir = drive_root / "data_cache" / dataset_name / tokenizer_name

    if local_scratch_root is None:
        local_cache_dir = drive_cache_dir
    else:
        local_cache_dir = local_scratch_root / "data_cache" / dataset_name / tokenizer_name
    local_cache_dir.mkdir(parents=True, exist_ok=True)

    pipeline_fn = build_pipeline_fn or DATASET_BUILDERS.get(
        dataset_name, build_tinyshakespeare_char_pipeline
    )

    t0 = time.time()
    if is_cache_valid(drive_cache_dir, expected_vocab_size):
        print(f"[CACHE HIT] Found verified dataset in project Drive folder: {drive_cache_dir}")
        if local_cache_dir.resolve() != drive_cache_dir.resolve():
            for fname in REQUIRED_FILES:
                src, dst = drive_cache_dir / fname, local_cache_dir / fname
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dst)
            print(f"[STAGED] Copied cached shards to fast local disk ({local_cache_dir}) in {time.time() - t0:.2f}s")
    else:
        print(
            f"[CACHE MISS] Dataset '{dataset_name}/{tokenizer_name}' not found in Drive ({drive_cache_dir}). "
            "Running download & preprocessing pipeline..."
        )
        manifest_data = pipeline_fn(local_cache_dir)
        manifest_data["status"] = "complete"
        (local_cache_dir / "manifest.json").write_text(
            json.dumps(manifest_data, indent=2), encoding="utf-8"
        )

        if local_cache_dir.resolve() != drive_cache_dir.resolve():
            drive_cache_dir.mkdir(parents=True, exist_ok=True)
            for fname in REQUIRED_FILES:
                shutil.copy2(local_cache_dir / fname, drive_cache_dir / fname)
        print(
            f"[CACHE SAVED] Persisted tokenized dataset to Drive ({drive_cache_dir}) in {time.time() - t0:.2f}s"
        )

    manifest = json.loads((local_cache_dir / "manifest.json").read_text(encoding="utf-8"))
    return local_cache_dir / "train.bin", local_cache_dir / "val.bin", manifest
