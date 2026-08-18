#!/usr/bin/env python3
"""Build a byte-level manifest for SafeMT shards in the fixed source release."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from convert_multitask_release import DATASETS, SPLITS, discover_shards  # noqa: E402


SIDECARS = (
    "README.md",
    "split_counts.json",
    "SOURCE_VERIFICATION.md",
    "source_verification.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path: Path, root: Path, *, parquet: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if parquet:
        entry["rows"] = pq.ParquetFile(path).metadata.num_rows
    return entry


def build_manifest(input_root: Path) -> dict[str, Any]:
    input_root = input_root.resolve(strict=True)
    spec = DATASETS["SafeMT"]
    shards: list[dict[str, Any]] = []
    split_rows: dict[str, int] = {}
    for split in SPLITS:
        paths = discover_shards(input_root, spec, split)
        entries = [file_entry(path, input_root, parquet=True) for path in paths]
        shards.extend(entries)
        split_rows[split] = sum(int(entry["rows"]) for entry in entries)

    sidecars = []
    for name in SIDECARS:
        path = input_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        sidecars.append(file_entry(path, input_root, parquet=False))

    canonical = json.dumps(
        {"shards": shards, "sidecars": sidecars},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "ok": True,
        "snapshot_kind": "selected_gspr3_source_release",
        "scope": "SafeMT shards and required release sidecars",
        "boundary_note": (
            "This snapshot is the selected GSPR3 source release, not a fresh "
            "download or reconstruction of the upstream SafeMT selection pipeline."
        ),
        "input_root": str(input_root),
        "shards": len(shards),
        "rows": sum(split_rows.values()),
        "split_rows": split_rows,
        "files": shards,
        "sidecars": sidecars,
        "canonical_manifest_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = build_manifest(args.input_root)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "shards": report["shards"],
                "rows": report["rows"],
                "canonical_manifest_sha256": report[
                    "canonical_manifest_sha256"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
