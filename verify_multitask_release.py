#!/usr/bin/env python3
"""Independently verify converted Parquet and JSONL against the old release."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterator, Mapping

import pyarrow.parquet as pq

from convert_multitask_release import (
    DATASETS,
    MAX_PIXELS,
    MIN_PIXELS,
    MOVED_FIELDS,
    SPLITS,
    TARGET_COLUMNS,
    DatasetSpec,
    discover_shards,
)


def rows_from_parquet(paths: list[Path], batch_size: int) -> Iterator[dict[str, Any]]:
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
            yield from batch.to_pylist()


def validate_pair(old: Mapping[str, Any], new: Mapping[str, Any], spec: DatasetSpec, location: str) -> int:
    if tuple(new) != TARGET_COLUMNS:
        raise ValueError(f"{location}: target order is {list(new)}")
    prompt = new.get("prompt")
    old_prompt = old.get("prompt")
    if not isinstance(prompt, list) or not isinstance(old_prompt, list) or len(prompt) != len(old_prompt):
        raise ValueError(f"{location}: prompt length changed")
    for index, (old_message, new_message) in enumerate(zip(old_prompt, prompt)):
        if tuple(new_message) != ("role", "content"):
            raise ValueError(f"{location}: prompt[{index}] order is {list(new_message)}")
        if new_message.get("role") != old_message.get("role") or new_message.get("content") != old_message.get("content"):
            raise ValueError(f"{location}: prompt[{index}] value changed")
    reward = old.get("reward_model") or {}
    if new.get("ground_truth") != reward.get("ground_truth"):
        raise ValueError(f"{location}: ground_truth changed")
    if new.get("data_source") != old.get("data_source") or new.get("ability") != old.get("ability"):
        raise ValueError(f"{location}: data_source or ability changed")
    old_extra = old.get("extra_info") or {}
    new_extra = new.get("extra_info") or {}
    for name, value in old_extra.items():
        if new_extra.get(name) != value:
            raise ValueError(f"{location}: extra_info.{name} changed")
    for name in MOVED_FIELDS:
        if new_extra.get(name) != old.get(name):
            raise ValueError(f"{location}: moved field {name} changed")
    if new_extra.get("label_scope") != spec.label_scope:
        raise ValueError(f"{location}: wrong label_scope")
    if new_extra.get("reward_model_style") != reward.get("style"):
        raise ValueError(f"{location}: reward_model.style was not preserved")

    old_images = old.get("images") or []
    new_images = new.get("images") or []
    if len(old_images) != len(new_images):
        raise ValueError(f"{location}: image count changed")
    prompt_tags = sum(message["content"].count("<image>") for message in prompt)
    if prompt_tags != len(new_images):
        raise ValueError(f"{location}: image markers do not match images")
    for index, (old_image, new_image) in enumerate(zip(old_images, new_images)):
        if tuple(new_image) != ("type", "image", "max_pixels", "min_pixels"):
            raise ValueError(f"{location}: images[{index}] order is {list(new_image)}")
        if new_image.get("type") != "image":
            raise ValueError(f"{location}: images[{index}].type is invalid")
        if new_image.get("max_pixels") != MAX_PIXELS or new_image.get("min_pixels") != MIN_PIXELS:
            raise ValueError(f"{location}: images[{index}] pixel bounds are invalid")
        uri = new_image.get("image")
        if not isinstance(uri, str) or not uri.startswith("data:image/") or ";base64," not in uri:
            raise ValueError(f"{location}: images[{index}] is not a data URI")
        decoded = base64.b64decode(uri.split(",", 1)[1], validate=True)
        if decoded != bytes(old_image.get("bytes") or b""):
            raise ValueError(f"{location}: images[{index}] bytes changed")
    return len(new_images)


def verify_split(input_root: Path, output_root: Path, spec: DatasetSpec, split: str, batch_size: int) -> dict[str, Any]:
    old_paths = discover_shards(input_root, spec, split)
    new_paths = [output_root / "parquet" / spec.slug / split / path.name for path in old_paths]
    missing = [str(path) for path in new_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing output shards: {missing}")
    old_rows = rows_from_parquet(old_paths, batch_size)
    new_rows = rows_from_parquet(new_paths, batch_size)
    sentinel = object()
    rows = 0
    images = 0
    semantic = hashlib.sha256()
    for pair in zip_longest(old_rows, new_rows, fillvalue=sentinel):
        old, new = pair
        if old is sentinel or new is sentinel:
            raise ValueError(f"{spec.name} {split}: Parquet row count differs")
        assert isinstance(old, Mapping) and isinstance(new, Mapping)
        location = f"{spec.name}/{split}/{rows}"
        images += validate_pair(old, new, spec, location)
        semantic.update(json.dumps(new, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        semantic.update(b"\n")
        rows += 1

    jsonl_path = output_root / "jsonl" / spec.slug / f"{spec.slug}-{split}.jsonl"
    jsonl_rows = 0
    jsonl_digest = hashlib.sha256()
    with jsonl_path.open("r", encoding="utf-8") as stream:
        for new, line in zip_longest(rows_from_parquet(new_paths, batch_size), stream, fillvalue=sentinel):
            if new is sentinel or line is sentinel:
                raise ValueError(f"{spec.name} {split}: JSONL row count differs")
            assert isinstance(new, Mapping) and isinstance(line, str)
            record = json.loads(line)
            if record != new:
                raise ValueError(f"{spec.name} {split}/{jsonl_rows}: JSONL differs from Parquet")
            if tuple(record) != TARGET_COLUMNS:
                raise ValueError(f"{spec.name} {split}/{jsonl_rows}: JSONL order differs")
            jsonl_digest.update(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            jsonl_digest.update(b"\n")
            jsonl_rows += 1
    if semantic.hexdigest() != jsonl_digest.hexdigest():
        raise ValueError(f"{spec.name} {split}: semantic digests differ")
    return {
        "ok": True,
        "rows": rows,
        "images": images,
        "source_shards": len(old_paths),
        "output_shards": len(new_paths),
        "jsonl_rows": jsonl_rows,
        "semantic_sha256": semantic.hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    report: dict[str, Any] = {
        "ok": True,
        "input_root": str(args.input_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "datasets": {},
    }
    for name in args.datasets:
        spec = DATASETS[name]
        print(f"Verifying {name}...", flush=True)
        report["datasets"][name] = {
            "label_scope": spec.label_scope,
            "splits": {
                split: verify_split(args.input_root, args.output_root, spec, split, args.batch_size)
                for split in SPLITS
            },
        }
    report["rows"] = sum(
        split["rows"]
        for item in report["datasets"].values()
        for split in item["splits"].values()
    )
    report["images"] = sum(
        split["images"]
        for item in report["datasets"].values()
        for split in item["splits"].values()
    )
    report_path = args.report or args.output_root / "validation-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "rows": report["rows"], "images": report["images"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
