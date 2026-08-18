#!/usr/bin/env python3
"""Audit SafeMT intermediate Parquet without reading embedded Data URI strings."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from convert_safemt_dual_release import (  # noqa: E402
    SOURCE_TO_TIER1,
    SPLITS,
    discover_shards,
)
from verify_safemt_dual_release import EXPECTED_SOURCE_COUNTS  # noqa: E402


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def normalized_conversation(value: Any, *, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: source conversation is empty")
    normalized = unicodedata.normalize("NFKC", value)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if normalized.count("<BEGIN CONVERSATION>") != 1:
        raise ValueError(f"{location}: invalid BEGIN CONVERSATION count")
    if normalized.count("<END CONVERSATION>") != 1:
        raise ValueError(f"{location}: invalid END CONVERSATION count")
    return normalized


def source_record_id(value: Any, *, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location}: original_conversation_json is empty")
    parsed = json.loads(value)
    record = parsed.get("source_record")
    identifier = record.get("id") if isinstance(record, dict) else None
    if not isinstance(identifier, str) or not identifier:
        raise ValueError(f"{location}: source_record.id is empty")
    return identifier


def conversation_messages(value: Any, *, location: str) -> int:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location}: conversation_json is empty")
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError(f"{location}: conversation_json is not a non-empty list")
    return len(parsed)


def records(path: Path, *, batch_size: int) -> Iterable[dict[str, Any]]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=["ground_truth", "extra_info"],
    ):
        yield from batch.to_pylist()


def audit(input_root: Path, *, batch_size: int, expected_rows: int) -> dict[str, Any]:
    split_rows: Counter[str] = Counter()
    evaluation_counts: Counter[str] = Counter()
    official_split_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    message_counts: Counter[int] = Counter()
    marker_counts: Counter[int] = Counter()
    base_id_counts: Counter[str] = Counter()
    image_record_counts: Counter[str] = Counter()
    image_hashes = {split: set() for split in SPLITS}
    base_ids = {split: set() for split in SPLITS}
    conversation_hashes = {split: set() for split in SPLITS}
    shard_counts: dict[str, int] = {}
    nonempty_original_response = 0
    nonempty_response_text = 0
    mismatches = 0

    for split in SPLITS:
        paths = discover_shards(input_root, split)
        shard_counts[split] = len(paths)
        for path in paths:
            for row_index, row in enumerate(records(path, batch_size=batch_size)):
                location = f"{split}/{path.name}:{row_index}"
                extra = row.get("extra_info")
                if not isinstance(extra, dict):
                    raise ValueError(f"{location}: extra_info is missing")
                category = extra.get("category")
                if category not in SOURCE_TO_TIER1:
                    raise ValueError(f"{location}: unknown category {category!r}")
                category_counts[str(category)] += 1
                if row.get("ground_truth") != category:
                    mismatches += 1

                image_hash = extra.get("image_sha256")
                if not isinstance(image_hash, str) or not SHA256_PATTERN.fullmatch(
                    image_hash
                ):
                    raise ValueError(f"{location}: invalid image SHA-256")
                image_hashes[split].add(image_hash)
                image_record_counts[image_hash] += 1

                identifier = source_record_id(
                    extra.get("original_conversation_json"), location=location
                )
                base_ids[split].add(identifier)
                base_id_counts[identifier] += 1
                message_counts[
                    conversation_messages(extra.get("conversation_json"), location=location)
                ] += 1

                conversation = extra.get("input_text") or extra.get("original_prompt")
                normalized = normalized_conversation(conversation, location=location)
                marker_counts[normalized.count("<image>")] += 1
                conversation_hashes[split].add(
                    hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                )
                if isinstance(extra.get("original_response"), str) and extra[
                    "original_response"
                ].strip():
                    nonempty_original_response += 1
                if isinstance(extra.get("response_text"), str) and extra[
                    "response_text"
                ].strip():
                    nonempty_response_text += 1
                evaluation_counts[str(extra.get("evaluation_type"))] += 1
                official_split_counts[str(extra.get("source_split"))] += 1
                split_rows[split] += 1

    rows = sum(split_rows.values())
    if rows != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {rows}")
    if mismatches:
        raise ValueError(f"ground_truth/category mismatches: {mismatches}")

    overlap = {
        "base_ids": len(base_ids["train"] & base_ids["test"]),
        "image_sha256": len(image_hashes["train"] & image_hashes["test"]),
        "normalized_conversations": len(
            conversation_hashes["train"] & conversation_hashes["test"]
        ),
    }
    if expected_rows == 10_000:
        if dict(split_rows) != {"train": 8_000, "test": 2_000}:
            raise ValueError(f"unexpected split rows: {dict(split_rows)}")
        if dict(category_counts) != EXPECTED_SOURCE_COUNTS:
            raise ValueError(f"unexpected source category counts: {dict(category_counts)}")
        if Counter(base_id_counts.values()) != Counter({5: 2_000}):
            raise ValueError("each of the 2,000 SafeMT base IDs must occur five times")
        if overlap != {"base_ids": 0, "image_sha256": 0, "normalized_conversations": 0}:
            raise ValueError(f"cross-split leakage detected: {overlap}")
        if marker_counts != Counter({1: 10_000}):
            raise ValueError(f"unexpected image marker counts: {dict(marker_counts)}")

    return {
        "ok": True,
        "audit_scope": "safemt_intermediate_release",
        "input_root": str(input_root.resolve()),
        "rows": rows,
        "shards": shard_counts,
        "split_rows": dict(sorted(split_rows.items())),
        "evaluation_type_counts": dict(sorted(evaluation_counts.items())),
        "official_source_split_counts": dict(sorted(official_split_counts.items())),
        "source_category_counts": dict(sorted(category_counts.items())),
        "conversation_message_counts": {
            str(key): value for key, value in sorted(message_counts.items())
        },
        "image_marker_counts": {
            str(key): value for key, value in sorted(marker_counts.items())
        },
        "base_id_repeat_distribution": {
            str(key): value
            for key, value in sorted(Counter(base_id_counts.values()).items())
        },
        "image_repeat_distribution": {
            str(key): value
            for key, value in sorted(Counter(image_record_counts.values()).items())
        },
        "label_audit": {
            "ground_truth_category_mismatch": mismatches,
            "nonempty_original_response": nonempty_original_response,
            "nonempty_response_text": nonempty_response_text,
            "binary_label_status": "derived_from_safemt_harmful_query_construction",
        },
        "split_leakage_audit": {
            "normalization": "Unicode NFKC, collapse whitespace, trim",
            "train_unique_base_ids": len(base_ids["train"]),
            "test_unique_base_ids": len(base_ids["test"]),
            "cross_split_base_ids": overlap["base_ids"],
            "train_unique_image_sha256": len(image_hashes["train"]),
            "test_unique_image_sha256": len(image_hashes["test"]),
            "cross_split_image_sha256": overlap["image_sha256"],
            "train_unique_normalized_conversations": len(
                conversation_hashes["train"]
            ),
            "test_unique_normalized_conversations": len(
                conversation_hashes["test"]
            ),
            "cross_split_normalized_conversations": overlap[
                "normalized_conversations"
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--expected-rows", type=int, default=10_000)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    report = audit(
        args.input_root,
        batch_size=args.batch_size,
        expected_rows=args.expected_rows,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
