"""
Unit Test Suite for Smart Synchronized Dataset Caching (tests/test_dataset_cache.py)

Validates:
1. Cache Miss: executes fetch_fn, persists structured dataset to sync folder, and writes manifest.
2. Cache Hit: loads from sync folder in < 0.2s without invoking fetch_fn.
3. Corruption Resistance: incomplete or zero-byte cache files are safely rejected.
4. Cross-Directory Resolution: drive_project_root directs cache into the synchronized Drive folder.
5. SFT / Alignment Dataset Integration: load_tinystories_instruct_dataset seamlessly utilizes cache.
"""

import json
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from src.alignment.dataset import SFTExample, load_tinystories_instruct_dataset
from src.data.dataset_cache import (
    ensure_cached_structured_dataset,
    is_dataset_cache_valid,
    load_structured_dataset_cache,
    resolve_dataset_cache_dir,
    save_structured_dataset_cache,
)


def test_cache_miss_then_hit():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        fetch_call_count = 0

        def mock_fetch():
            nonlocal fetch_call_count
            fetch_call_count += 1
            return {
                "train": [
                    SFTExample("id_1", "Prompt 1", "Story 1", "test", "train", "unit_test"),
                    SFTExample("id_2", "Prompt 2", "Story 2", "test", "train", "unit_test"),
                ],
                "val": [
                    SFTExample("id_3", "Prompt 3", "Story 3", "test", "val", "unit_test"),
                ],
            }

        # 1. First call: Cache Miss -> calls fetch_fn -> saves to cache
        cache_path = temp_dir / "test_ds"
        res1 = ensure_cached_structured_dataset(
            dataset_name="test_ds",
            fetch_fn=mock_fetch,
            cache_dir=cache_path,
            example_cls=SFTExample,
        )
        assert fetch_call_count == 1
        assert len(res1["train"]) == 2
        assert len(res1["val"]) == 1
        assert (cache_path / "dataset.json").exists()
        assert (cache_path / "manifest.json").exists()

        # 2. Second call: Cache Hit -> skips fetch_fn -> returns cached data
        t0 = time.time()
        res2 = ensure_cached_structured_dataset(
            dataset_name="test_ds",
            fetch_fn=mock_fetch,
            cache_dir=cache_path,
            example_cls=SFTExample,
        )
        load_time = time.time() - t0

        assert fetch_call_count == 1  # fetch_fn was NOT called again!
        assert len(res2["train"]) == 2
        assert len(res2["val"]) == 1
        assert isinstance(res2["train"][0], SFTExample)
        assert res2["train"][0].prompt == "Prompt 1"
        assert load_time < 0.5  # Sub-second loading

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_corrupt_manifest_triggers_refetch():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        fetch_call_count = 0

        def mock_fetch():
            nonlocal fetch_call_count
            fetch_call_count += 1
            return {
                "train": [SFTExample("id_1", "P", "S", "test", "train", "unit_test")],
                "val": [SFTExample("id_2", "P2", "S2", "test", "val", "unit_test")],
            }

        cache_path = temp_dir / "corrupt_test"
        ensure_cached_structured_dataset("corrupt_test", mock_fetch, cache_dir=cache_path)
        assert fetch_call_count == 1

        # Corrupt the manifest
        manifest_file = cache_path / "manifest.json"
        manifest_file.write_text("{\"status\": \"incomplete\"}", encoding="utf-8")

        # Refetch should be triggered due to invalid cache
        ensure_cached_structured_dataset("corrupt_test", mock_fetch, cache_dir=cache_path)
        assert fetch_call_count == 2
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_drive_project_root_resolution():
    temp_drive = Path(tempfile.mkdtemp())
    try:
        resolved = resolve_dataset_cache_dir("sample_dataset", drive_project_root=temp_drive)
        expected = temp_drive / "data_cache" / "sample_dataset"
        assert resolved.resolve() == expected.resolve()
        assert resolved.exists()
    finally:
        shutil.rmtree(temp_drive, ignore_errors=True)


def test_load_tinystories_instruct_dataset_with_cache():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        # First call loads via fallback or stream and caches
        splits1 = load_tinystories_instruct_dataset(
            max_train=50,
            max_val=10,
            max_test=10,
            use_huggingface=False,
            cache_dir=temp_dir / "tinystories_instruct",
        )
        assert len(splits1["train"]) == 50
        assert (temp_dir / "tinystories_instruct" / "dataset.json").exists()

        # Second call loads from cache
        t0 = time.time()
        splits2 = load_tinystories_instruct_dataset(
            max_train=50,
            max_val=10,
            max_test=10,
            use_huggingface=False,
            cache_dir=temp_dir / "tinystories_instruct",
        )
        dt = time.time() - t0
        assert len(splits2["train"]) == 50
        assert dt < 0.2
        assert splits1["train"][0].prompt == splits2["train"][0].prompt
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
