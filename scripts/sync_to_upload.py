"""
Dual-Folder Synchronization Utility (scripts/sync_to_upload.py)

Mirrors lightweight source code, configs, docs, and Colab notebooks from `gpt-from-scratch/`
into `gpt-from-scratch-upload/` while excluding large datasets (`data/`), local checkpoints,
and virtual environments so Google Drive stays lightweight.
Also supports `--pull-logs` to copy Colab observation reports back to `gpt-from-scratch/logs/observations/`.
"""

import argparse
import shutil
from pathlib import Path

ALLOWED_SUFFIXES = {".py", ".md", ".ipynb", ".yaml", ".yml", ".json", ".txt", ".csv"}
ALLOWED_EXACT_NAMES = {".gitignore", ".env", ".env.example"}
TOP_LEVEL_EXCLUDED = {"data", "data_cache", "checkpoints", ".git", ".venv", ".pytest_cache", "wandb"}
ANY_LEVEL_EXCLUDED = {"__pycache__", ".pytest_cache", ".git", "assets"}


def resolve_default_paths() -> tuple[Path, Path]:
    """
    Intelligently determines local_dir and upload_dir based on script location
    and current working directory.
    """
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent  # .../gpt-from-scratch

    parent_dir = repo_root.parent  # .../gpt_from_scratch_project
    upload_sibling = parent_dir / "gpt-from-scratch-upload"

    cwd = Path.cwd().resolve()
    if cwd == repo_root:
        return Path("."), upload_sibling
    elif cwd == parent_dir:
        return Path("gpt-from-scratch"), Path("gpt-from-scratch-upload")
    else:
        return repo_root, upload_sibling


def sync_code_to_upload(local_root: Path, upload_root: Path) -> int:
    local_root = local_root.resolve()
    upload_root = upload_root.resolve()
    copied_count = 0

    # Prune any excluded directories from upload_root if present
    for excluded in ANY_LEVEL_EXCLUDED:
        for p in list(upload_root.rglob(excluded)):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)

    # Prune any unallowed files in mirrored code directories of upload_root
    for p in list(upload_root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(upload_root)
            if rel.parts and rel.parts[0] in TOP_LEVEL_EXCLUDED:
                continue
            if p.suffix not in ALLOWED_SUFFIXES and p.name not in ALLOWED_EXACT_NAMES:
                p.unlink(missing_ok=True)

    for src_path in local_root.rglob("*"):
        if src_path.is_dir():
            continue
        rel = src_path.relative_to(local_root)
        # Exclude top-level storage directories (data/, checkpoints/, etc.)
        if rel.parts and rel.parts[0] in TOP_LEVEL_EXCLUDED:
            continue
        # Exclude any level temporary directories (__pycache__, etc.)
        if any(part in ANY_LEVEL_EXCLUDED for part in rel.parts):
            continue
        if src_path.suffix not in ALLOWED_SUFFIXES and src_path.name not in ALLOWED_EXACT_NAMES:
            continue
        dst_path = upload_root / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        copied_count += 1
    return copied_count


def pull_logs_from_upload(local_root: Path, upload_root: Path) -> int:
    local_root = local_root.resolve()
    upload_root = upload_root.resolve()
    upload_obs = upload_root / "logs" / "observations"
    local_obs = local_root / "logs" / "observations"
    if not upload_obs.exists():
        return 0
    local_obs.mkdir(parents=True, exist_ok=True)
    pulled = 0
    for log_file in upload_obs.glob("*.md"):
        shutil.copy2(log_file, local_obs / log_file.name)
        pulled += 1
    for csv_file in upload_obs.glob("*.csv"):
        shutil.copy2(csv_file, local_obs / csv_file.name)
        pulled += 1
    return pulled


def pull_cache_from_upload(local_root: Path, upload_root: Path) -> int:
    """Pulls lightweight structured dataset caches (JSON) from Drive upload folder to local."""
    local_root = local_root.resolve()
    upload_root = upload_root.resolve()
    upload_cache = upload_root / "data_cache"
    local_cache = local_root / "data_cache"
    if not upload_cache.exists():
        return 0
    local_cache.mkdir(parents=True, exist_ok=True)
    pulled = 0
    for json_file in upload_cache.rglob("*.json"):
        rel = json_file.relative_to(upload_cache)
        dest = local_cache / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(json_file, dest)
        pulled += 1
    return pulled


def sync_cache_to_upload(local_root: Path, upload_root: Path) -> int:
    """Syncs local lightweight structured dataset caches (JSON) to Drive upload folder."""
    local_root = local_root.resolve()
    upload_root = upload_root.resolve()
    local_cache = local_root / "data_cache"
    upload_cache = upload_root / "data_cache"
    if not local_cache.exists():
        return 0
    upload_cache.mkdir(parents=True, exist_ok=True)
    synced = 0
    for json_file in local_cache.rglob("*.json"):
        rel = json_file.relative_to(local_cache)
        dest = upload_cache / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(json_file, dest)
        synced += 1
    return synced


if __name__ == "__main__":
    default_local, default_upload = resolve_default_paths()

    parser = argparse.ArgumentParser(description="Sync gpt-from-scratch and gpt-from-scratch-upload.")
    parser.add_argument("--local-dir", type=Path, default=default_local, help="Path to local workspace")
    parser.add_argument("--upload-dir", type=Path, default=default_upload, help="Path to upload workspace")
    parser.add_argument(
        "--pull-logs", action="store_true", help="Pull Colab observation logs back to local folder"
    )
    parser.add_argument(
        "--pull-cache", action="store_true", help="Pull cached datasets from Drive upload folder to local"
    )
    parser.add_argument(
        "--sync-cache", action="store_true", help="Push local structured dataset cache to Drive upload folder"
    )
    args = parser.parse_args()

    if args.pull_logs:
        n_logs = pull_logs_from_upload(args.local_dir, args.upload_dir)
        print(f"Pulled {n_logs} observation log(s) from {args.upload_dir} to {args.local_dir}.")
    elif args.pull_cache:
        n_cache = pull_cache_from_upload(args.local_dir, args.upload_dir)
        print(f"Pulled {n_cache} cached dataset file(s) from {args.upload_dir} to {args.local_dir}.")
    elif args.sync_cache:
        n_cache = sync_cache_to_upload(args.local_dir, args.upload_dir)
        print(f"Synced {n_cache} cached dataset file(s) from {args.local_dir} to {args.upload_dir}.")
    else:
        n_files = sync_code_to_upload(args.local_dir, args.upload_dir)
        print(f"Synced {n_files} lightweight source/doc file(s) to {args.upload_dir}.")
