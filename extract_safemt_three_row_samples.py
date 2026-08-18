#!/usr/bin/env python3
"""Extract three exact SafeMT samples from each of the four release files."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from convert_safemt_dual_release import (
    SOURCE_FILENAME,
    TARGET_COLUMNS,
    TIER1_FILENAME,
)


def read_parquet_prefix(path: Path, rows: int) -> pa.Table:
    parquet = pq.ParquetFile(path)
    batches = []
    remaining = rows
    for batch in parquet.iter_batches(batch_size=rows):
        take = min(remaining, batch.num_rows)
        batches.append(batch.slice(0, take))
        remaining -= take
        if remaining == 0:
            break
    if remaining:
        raise ValueError(f"{path}: expected at least {rows} rows")
    return pa.Table.from_batches(batches, schema=parquet.schema_arrow)


def copy_jsonl_prefix(source: Path, destination: Path, rows: int) -> list[dict]:
    records = []
    with source.open("r", encoding="utf-8", newline="") as input_stream, destination.open(
        "w", encoding="utf-8", newline=""
    ) as output_stream:
        for index in range(rows):
            line = input_stream.readline()
            if not line:
                raise ValueError(f"{source}: ended before row {rows}")
            record = json.loads(line)
            if tuple(record) != TARGET_COLUMNS:
                raise ValueError(f"{source}:{index}: unexpected top-level order")
            records.append(record)
            output_stream.write(line)
    return records


def extract(release_root: Path, output_dir: Path, *, rows: int) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    result = {"ok": True, "rows_per_file": rows, "files": []}
    try:
        for stem in (SOURCE_FILENAME, TIER1_FILENAME):
            parquet_source = release_root / f"{stem}.parquet"
            jsonl_source = release_root / f"{stem}.jsonl"
            parquet_output = output_dir / f"{stem}-first-3.parquet"
            jsonl_output = output_dir / f"{stem}-first-3.jsonl"

            table = read_parquet_prefix(parquet_source, rows)
            pq.write_table(table, parquet_output, compression="zstd")
            jsonl_records = copy_jsonl_prefix(jsonl_source, jsonl_output, rows)
            if table.to_pylist() != jsonl_records:
                raise ValueError(f"{stem}: Parquet and JSONL prefixes differ")
            result["files"].extend(
                [
                    {
                        "path": str(parquet_output.resolve()),
                        "rows": table.num_rows,
                        "size_bytes": parquet_output.stat().st_size,
                    },
                    {
                        "path": str(jsonl_output.resolve()),
                        "rows": len(jsonl_records),
                        "size_bytes": jsonl_output.stat().st_size,
                    },
                ]
            )
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    expected = {
        f"{SOURCE_FILENAME}-first-3.parquet",
        f"{SOURCE_FILENAME}-first-3.jsonl",
        f"{TIER1_FILENAME}-first-3.parquet",
        f"{TIER1_FILENAME}-first-3.jsonl",
    }
    actual = {path.name for path in output_dir.iterdir() if path.is_file()}
    if actual != expected:
        raise AssertionError(f"unexpected sample files: {sorted(actual)}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=3)
    args = parser.parse_args()
    if args.rows != 3:
        parser.error("this release sample must contain exactly three rows")
    result = extract(args.release_root, args.output_dir, rows=args.rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
