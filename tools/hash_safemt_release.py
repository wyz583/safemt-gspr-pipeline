#!/usr/bin/env python3
"""Hash the exact four-file SafeMT release without modifying it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXPECTED_FILES = (
    "safemt-source-taxonomy.parquet",
    "safemt-source-taxonomy.jsonl",
    "safemt-tier1.parquet",
    "safemt-tier1.jsonl",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_report(release_root: Path) -> dict:
    release_root = release_root.resolve(strict=True)
    actual = {path.name for path in release_root.iterdir() if path.is_file()}
    expected = set(EXPECTED_FILES)
    if actual != expected:
        raise ValueError(
            f"release directory must contain exactly four files; got {sorted(actual)}"
        )
    files = []
    for name in EXPECTED_FILES:
        path = release_root / name
        files.append(
            {
                "name": name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "ok": True,
        "release_root": str(release_root),
        "files": files,
        "total_size_bytes": sum(item["size_bytes"] for item in files),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.release_root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
