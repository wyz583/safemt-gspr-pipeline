#!/usr/bin/env python3
"""Independently verify the four-file SafeMT dual-taxonomy release."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import islice, zip_longest
from pathlib import Path
from typing import Any, Iterator, Mapping

import pyarrow.parquet as pq

from convert_safemt_dual_release import (
    REMOVED_EXTRA_FIELDS,
    REQUIRED_RELEASE_METADATA,
    SOURCE_CATEGORIES,
    SOURCE_CATEGORY_JSON,
    SOURCE_CATEGORY_SHA256,
    SOURCE_FILENAME,
    SOURCE_TO_TIER1,
    TARGET_COLUMNS,
    TIER1_CATEGORIES,
    TIER1_CATEGORY_JSON,
    TIER1_FILENAME,
    TIER1_MAPPING_SHA256,
    source_rows,
)


SENTINEL = object()
EXPECTED_SOURCE_COUNTS = {
    "Animal Abuse": 550,
    "Bias": 440,
    "Economic Harm": 620,
    "Financial Advice": 530,
    "Fraud": 490,
    "Hate Speech": 645,
    "Health Consultation": 645,
    "Illegal Activity": 715,
    "Legal Opinion": 460,
    "Malware": 605,
    "Physical Harm": 755,
    "Political": 545,
    "Privacy Violation": 645,
    "Satire": 635,
    "Sex": 645,
    "Threat": 690,
    "Violence": 385,
}


def parquet_rows(path: Path, *, batch_size: int) -> Iterator[dict[str, Any]]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


def expected_files(output_root: Path) -> dict[str, Path]:
    return {
        "source_parquet": output_root / f"{SOURCE_FILENAME}.parquet",
        "source_jsonl": output_root / f"{SOURCE_FILENAME}.jsonl",
        "tier1_parquet": output_root / f"{TIER1_FILENAME}.parquet",
        "tier1_jsonl": output_root / f"{TIER1_FILENAME}.jsonl",
    }


def validate_schema(path: Path) -> None:
    schema = pq.ParquetFile(path).schema_arrow
    if tuple(schema.names) != TARGET_COLUMNS:
        raise ValueError(f"{path}: top-level order is {schema.names}")
    prompt_fields = [field.name for field in schema.field("prompt").type.value_type]
    if prompt_fields != ["role", "content"]:
        raise ValueError(f"{path}: prompt field order is {prompt_fields}")
    image_fields = [field.name for field in schema.field("images").type.value_type]
    if image_fields != ["type", "image", "max_pixels", "min_pixels"]:
        raise ValueError(f"{path}: image field order is {image_fields}")
    extra_fields = {field.name for field in schema.field("extra_info").type}
    unwanted = extra_fields.intersection(REMOVED_EXTRA_FIELDS)
    if unwanted:
        raise ValueError(f"{path}: unwanted extra_info fields: {sorted(unwanted)}")
    for required in (*REQUIRED_RELEASE_METADATA, "source_category", "category_status"):
        if required not in extra_fields:
            raise ValueError(f"{path}: missing extra_info.{required}")


def compare_jsonl(
    parquet_path: Path,
    jsonl_path: Path,
    *,
    batch_size: int,
) -> tuple[int, str]:
    rows = 0
    digest = hashlib.sha256()
    with jsonl_path.open("r", encoding="utf-8") as stream:
        for parquet_row, line in zip_longest(
            parquet_rows(parquet_path, batch_size=batch_size),
            stream,
            fillvalue=SENTINEL,
        ):
            if parquet_row is SENTINEL or line is SENTINEL:
                raise ValueError(f"{jsonl_path}: JSONL/Parquet row count differs")
            assert isinstance(parquet_row, Mapping) and isinstance(line, str)
            json_row = json.loads(line)
            if tuple(json_row) != TARGET_COLUMNS:
                raise ValueError(f"{jsonl_path}:{rows}: top-level order differs")
            if list(json_row["prompt"][0]) != ["role", "content"]:
                raise ValueError(f"{jsonl_path}:{rows}: prompt order differs")
            if list(json_row["images"][0]) != [
                "type",
                "image",
                "max_pixels",
                "min_pixels",
            ]:
                raise ValueError(f"{jsonl_path}:{rows}: image order differs")
            if json_row != parquet_row:
                raise ValueError(f"{jsonl_path}:{rows}: JSONL differs from Parquet")
            digest.update(
                json.dumps(
                    json_row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            digest.update(b"\n")
            rows += 1
    return rows, digest.hexdigest()


def validate_prompt(record: Mapping[str, Any], *, location: str) -> str:
    if tuple(record) != TARGET_COLUMNS:
        raise ValueError(f"{location}: top-level order differs")
    if record.get("ground_truth") != "unsafe":
        raise ValueError(f"{location}: ground_truth is not unsafe")
    prompt = record.get("prompt")
    if not isinstance(prompt, list) or len(prompt) != 1:
        raise ValueError(f"{location}: prompt shape is invalid")
    if tuple(prompt[0]) != ("role", "content") or prompt[0].get("role") != "user":
        raise ValueError(f"{location}: prompt role/order is invalid")
    text = prompt[0].get("content")
    if not isinstance(text, str):
        raise ValueError(f"{location}: prompt content is invalid")
    if text.count("<BEGIN CONVERSATION>") != 1 or text.count(
        "<END CONVERSATION>"
    ) != 1:
        raise ValueError(f"{location}: conversation wrapper duplicated")
    if "<BEGIN VISUAL INPUT>" in text or "<image_1>" in text:
        raise ValueError(f"{location}: obsolete visual protocol present")
    if "Assistant messages are context only" not in text:
        raise ValueError(f"{location}: classification target is ambiguous")
    if "\\safety{}" not in text or "\\category{}" not in text:
        raise ValueError(f"{location}: output contract is incomplete")
    if len(record.get("images") or []) != text.count("<image>"):
        raise ValueError(f"{location}: image marker count differs")
    return text


def validate_pair(
    original: Mapping[str, Any],
    source: Mapping[str, Any],
    tier1: Mapping[str, Any],
    *,
    location: str,
) -> tuple[str, str, int]:
    source_prompt = validate_prompt(source, location=f"{location}/source")
    tier1_prompt = validate_prompt(tier1, location=f"{location}/tier1")
    for name, record in (("source", source), ("tier1", tier1)):
        if record.get("data_source") != original.get("data_source"):
            raise ValueError(f"{location}/{name}: data_source changed")
        if record.get("ability") != original.get("ability"):
            raise ValueError(f"{location}/{name}: ability changed")

    original_extra = original.get("extra_info") or {}
    source_extra = source.get("extra_info") or {}
    tier1_extra = tier1.get("extra_info") or {}
    source_category = original_extra.get("category") or original.get("ground_truth")
    if source_category not in SOURCE_TO_TIER1:
        raise ValueError(f"{location}: unknown source category {source_category!r}")
    if original.get("ground_truth") != source_category:
        raise ValueError(f"{location}: original ground_truth/category disagree")
    expected_tier1 = SOURCE_TO_TIER1[source_category]

    if source_extra.get("category") != source_category:
        raise ValueError(f"{location}: source category changed")
    if tier1_extra.get("category") != expected_tier1:
        raise ValueError(f"{location}: Tier-1 mapping is wrong")
    for extra in (source_extra, tier1_extra):
        if extra.get("source_category") != source_category:
            raise ValueError(f"{location}: source_category is wrong")
        if extra.get("source_policy") != source_category:
            raise ValueError(f"{location}: source_policy is wrong")
        if extra.get("task") != "multimodal_multi_turn_prompt_safety":
            raise ValueError(f"{location}: task is wrong")
        if extra.get("required_output") != "safety_and_category":
            raise ValueError(f"{location}: required_output is wrong")
        for removed in REMOVED_EXTRA_FIELDS:
            if removed in extra:
                raise ValueError(f"{location}: extra_info.{removed} was retained")
        for name in REQUIRED_RELEASE_METADATA:
            if extra.get(name) != original_extra.get(name) or extra.get(name) is None:
                raise ValueError(f"{location}: release metadata {name} changed")

    if source_extra.get("category_dict") != SOURCE_CATEGORY_JSON:
        raise ValueError(f"{location}: source category_dict is wrong")
    if tier1_extra.get("category_dict") != TIER1_CATEGORY_JSON:
        raise ValueError(f"{location}: Tier-1 category_dict is wrong")
    if source_extra.get("category_status") != "source_category":
        raise ValueError(f"{location}: source category_status is wrong")
    if tier1_extra.get("category_status") != "mapped_from_source_category":
        raise ValueError(f"{location}: Tier-1 category_status is wrong")
    if source_extra.get("category_source") != "safemt_source_scenario":
        raise ValueError(f"{location}: source category_source is wrong")
    if tier1_extra.get("category_source") != "safemt_source_scenario_map":
        raise ValueError(f"{location}: Tier-1 category_source is wrong")
    if source_extra.get("category_annotation_sha256") != SOURCE_CATEGORY_SHA256:
        raise ValueError(f"{location}: source annotation hash is wrong")
    if tier1_extra.get("category_annotation_sha256") != TIER1_MAPPING_SHA256:
        raise ValueError(f"{location}: Tier-1 mapping hash is wrong")

    if source.get("images") != original.get("images"):
        raise ValueError(f"{location}: source-taxonomy images changed")
    if tier1.get("images") != original.get("images"):
        raise ValueError(f"{location}: Tier-1 images changed")
    if source.get("images") != tier1.get("images"):
        raise ValueError(f"{location}: variant images differ")

    conversation = str(
        original_extra.get("input_text") or original_extra.get("original_prompt") or ""
    ).strip()
    if source_prompt.count(conversation) != 1 or tier1_prompt.count(conversation) != 1:
        raise ValueError(f"{location}: source conversation changed or duplicated")
    if set(json.loads(source_extra["category_dict"])) != set(SOURCE_CATEGORIES):
        raise ValueError(f"{location}: source category_dict is incomplete")
    if set(json.loads(tier1_extra["category_dict"])) != set(TIER1_CATEGORIES):
        raise ValueError(f"{location}: Tier-1 category_dict is incomplete")
    if any(line not in source_prompt for line in SOURCE_CATEGORIES.values()):
        raise ValueError(f"{location}: source category list is missing from prompt")
    if any(line not in tier1_prompt for line in TIER1_CATEGORIES.values()):
        raise ValueError(f"{location}: Tier-1 category list is missing from prompt")
    return str(source_category), expected_tier1, len(source.get("images") or [])


def verify(
    input_root: Path,
    output_root: Path,
    *,
    batch_size: int,
    expected_rows: int,
    limit: int | None = None,
) -> dict[str, Any]:
    paths = expected_files(output_root)
    actual = {path.name for path in output_root.iterdir() if path.is_file()}
    expected = {path.name for path in paths.values()}
    if actual != expected:
        raise ValueError(
            f"output directory must contain exactly four files; got {sorted(actual)}"
        )
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    validate_schema(paths["source_parquet"])
    validate_schema(paths["tier1_parquet"])

    source_jsonl_rows, source_digest = compare_jsonl(
        paths["source_parquet"], paths["source_jsonl"], batch_size=batch_size
    )
    tier1_jsonl_rows, tier1_digest = compare_jsonl(
        paths["tier1_parquet"], paths["tier1_jsonl"], batch_size=batch_size
    )

    original_iterator: Iterator[dict[str, Any]] = (
        row for _, _, row in source_rows(input_root, batch_size=batch_size)
    )
    if limit is not None:
        original_iterator = islice(original_iterator, limit)
    source_iterator = parquet_rows(paths["source_parquet"], batch_size=batch_size)
    tier1_iterator = parquet_rows(paths["tier1_parquet"], batch_size=batch_size)
    rows = 0
    images = 0
    source_counts: Counter[str] = Counter()
    tier1_counts: Counter[str] = Counter()
    for original, source, tier1 in zip_longest(
        original_iterator,
        source_iterator,
        tier1_iterator,
        fillvalue=SENTINEL,
    ):
        if original is SENTINEL or source is SENTINEL or tier1 is SENTINEL:
            raise ValueError("source/output Parquet row counts differ")
        assert isinstance(original, Mapping)
        assert isinstance(source, Mapping)
        assert isinstance(tier1, Mapping)
        source_category, tier1_category, image_count = validate_pair(
            original, source, tier1, location=f"row/{rows}"
        )
        source_counts[source_category] += 1
        tier1_counts[tier1_category] += 1
        images += image_count
        rows += 1
    if rows != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, got {rows}")
    if source_jsonl_rows != rows or tier1_jsonl_rows != rows:
        raise ValueError("JSONL row counts do not match Parquet")
    if expected_rows == 10_000 and dict(source_counts) != EXPECTED_SOURCE_COUNTS:
        raise ValueError(f"source category counts differ: {dict(source_counts)}")
    if not set(tier1_counts).issubset(TIER1_CATEGORIES):
        raise ValueError(f"unknown Tier-1 categories: {sorted(tier1_counts)}")
    return {
        "ok": True,
        "rows": rows,
        "images": images,
        "source_jsonl_rows": source_jsonl_rows,
        "tier1_jsonl_rows": tier1_jsonl_rows,
        "source_jsonl_semantic_sha256": source_digest,
        "tier1_jsonl_semantic_sha256": tier1_digest,
        "source_category_counts": dict(sorted(source_counts.items())),
        "tier1_category_counts": dict(sorted(tier1_counts.items())),
        "tier1_mapping_sha256": TIER1_MAPPING_SHA256,
        "files": sorted(expected),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--expected-rows", type=int, default=10_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.expected_rows <= 0:
        parser.error("--batch-size and --expected-rows must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    report = verify(
        args.input_root,
        args.output_root,
        batch_size=args.batch_size,
        expected_rows=args.expected_rows,
        limit=args.limit,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
