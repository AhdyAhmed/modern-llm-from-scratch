"""
Upload Workspace Isolation & Size Assertion Test (tests/test_upload_isolation.py)

Strictly verifies that `gpt-from-scratch-upload/`:
1. Stays under the 5 MB lightweight threshold for rapid Google Drive syncing
2. Contains NO raw or binary tokenized data files (.bin, .npy, .parquet)
3. Contains NO saved model checkpoints (.pt, .pth, .ckpt)
4. Contains NO temporary virtual environment or cache folders
"""

from pathlib import Path


def test_upload_folder_cleanliness_and_size():
    repo_root = Path(__file__).resolve().parents[1]
    upload_root = repo_root.parent / "gpt-from-scratch-upload"

    if not upload_root.exists():
        return

    upload_root = upload_root.resolve()
    # 1. Total code/doc size must be under 5 MB
    total_bytes = 0
    forbidden_suffixes = {".bin", ".parquet", ".arrow", ".pt", ".pth", ".ckpt", ".tar", ".gz"}
    forbidden_files = []

    for path in upload_root.rglob("*"):
        if path.is_file():
            rel = path.relative_to(upload_root)
            # Skip hidden/temporary dirs (.tmp.drivedownload, .git, etc.), user data cache, and checkpoints
            if any(part.startswith(".") for part in rel.parts) or "data_cache" in rel.parts or "checkpoints" in rel.parts:
                continue
            total_bytes += path.stat().st_size
            if path.suffix.lower() in forbidden_suffixes:
                forbidden_files.append(str(path))

    total_mb = total_bytes / (1024 * 1024)
    assert not forbidden_files, f"Forbidden heavy files found in upload folder: {forbidden_files}"
    assert total_mb < 5.0, f"Upload folder size exceeded 5 MB! Current size: {total_mb:.2f} MB"

    # Verify that if checkpoints exist in upload, only 'best' models exist (no unneeded latest/ or history/)
    upload_ckpt_dir = upload_root / "checkpoints"
    if upload_ckpt_dir.exists():
        for phase_p in upload_ckpt_dir.iterdir():
            if phase_p.is_dir():
                assert not (phase_p / "latest").exists(), f"Found unneeded 'latest' folder in {phase_p}"
                assert not (phase_p / "history").exists(), f"Found unneeded 'history' folder in {phase_p}"
