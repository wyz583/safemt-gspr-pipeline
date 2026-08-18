#!/usr/bin/env python3
"""Upload one large dataset file and its card to a private HF dataset repo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_repo_path(value: str) -> PurePosixPath:
    # PowerShell users naturally enter Windows separators; HF repository paths
    # are POSIX paths, so normalize before validating and uploading.
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
        raise ValueError("--path-in-repo must be a relative path such as data/train.parquet")
    if path.parts[0] != "data":
        raise ValueError("--path-in-repo must be under data/")
    return path


def prepare_staging(
    data_file: Path,
    readme: Path,
    staging_dir: Path,
    path_in_repo: PurePosixPath,
) -> Path:
    data_file = data_file.resolve(strict=True)
    readme = readme.resolve(strict=True)
    staging_dir = staging_dir.resolve()
    staged_data = staging_dir.joinpath(*path_in_repo.parts)
    staged_readme = staging_dir / "README.md"
    staged_data.parent.mkdir(parents=True, exist_ok=True)

    if staged_data.exists():
        if not os.path.samefile(data_file, staged_data):
            raise FileExistsError(f"staged data is not the requested hard link: {staged_data}")
    else:
        os.link(data_file, staged_data)

    source_readme_sha = file_sha256(readme)
    if staged_readme.exists():
        if file_sha256(staged_readme) != source_readme_sha:
            shutil.copyfile(readme, staged_readme)
    else:
        shutil.copyfile(readme, staged_readme)

    allowed = {"README.md", path_in_repo.as_posix()}
    actual = {
        path.relative_to(staging_dir).as_posix()
        for path in staging_dir.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(staging_dir).parts
    }
    if actual != allowed:
        raise ValueError(f"unexpected staging files: {sorted(actual - allowed)}")
    return staging_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--readme", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--path-in-repo", required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("HF_TOKEN is not set in this PowerShell session")

    path_in_repo = validate_repo_path(args.path_in_repo)
    staging_dir = prepare_staging(
        args.data_file,
        args.readme,
        args.staging_dir,
        path_in_repo,
    )
    api = HfApi(token=token)
    account = api.whoami()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )
    api.update_repo_settings(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=True,
    )
    api.upload_large_folder(
        repo_id=args.repo_id,
        folder_path=staging_dir,
        repo_type="dataset",
        private=True,
        num_workers=args.workers,
    )

    info = api.repo_info(repo_id=args.repo_id, repo_type="dataset", files_metadata=False)
    if not info.private:
        raise RuntimeError(f"repository is not private: {args.repo_id}")
    remote_files = set(api.list_repo_files(repo_id=args.repo_id, repo_type="dataset"))
    required = {"README.md", path_in_repo.as_posix()}
    missing = required - remote_files
    unexpected = remote_files - required - {".gitattributes"}
    if missing or unexpected:
        raise RuntimeError(
            f"remote verification failed: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    print(
        json.dumps(
            {
                "ok": True,
                "account": account.get("name"),
                "repo_id": args.repo_id,
                "private": info.private,
                "remote_files": sorted(remote_files),
                "staging_dir": str(staging_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
