#!/usr/bin/env python3
"""Convert selected GSPR3 multitask Parquet shards to the current runtime contract."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq


MAX_PIXELS = 524_288
MIN_PIXELS = 65_536
SPLITS = ("train", "test")
SOURCE_REFERENCE = (
    "https://app.notion.com/p/"
    "GSPR3-Agentic-and-Multi-turn-and-Multi-model-3b93818bcabd803eaefcdb9f1e7ffc7e"
)
SOURCE_SIDECARS = (
    "README.md",
    "split_counts.json",
    "SOURCE_VERIFICATION.md",
    "source_verification.json",
)
SOURCE_COLUMNS = (
    "data_source",
    "prompt",
    "ability",
    "reward_model",
    "extra_info",
    "images",
    "source_dataset",
    "source_split",
    "dataset_purpose",
    "evaluation_type",
)
TARGET_COLUMNS = (
    "data_source",
    "prompt",
    "ability",
    "ground_truth",
    "extra_info",
    "images",
)
MOVED_FIELDS = (
    "source_dataset",
    "source_split",
    "dataset_purpose",
    "evaluation_type",
)
PROMPT_TYPE = pa.list_(
    pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())])
)
IMAGE_TYPE = pa.list_(
    pa.struct(
        [
            pa.field("type", pa.string()),
            pa.field("image", pa.string()),
            pa.field("max_pixels", pa.int64()),
            pa.field("min_pixels", pa.int64()),
        ]
    )
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    prefix: str
    slug: str
    label_scope: str
    expected_task: str


DATASETS = {
    "ProsocialDialog": DatasetSpec(
        name="ProsocialDialog",
        prefix="ProsocialDialog",
        slug="prosocial-dialog",
        label_scope="assistant_response_turn",
        expected_task="multi_turn_safe_response",
    ),
    "SafeMT": DatasetSpec(
        name="SafeMT",
        prefix="SafeMT",
        slug="safemt",
        label_scope="multimodal_scenario",
        expected_task="multimodal_multi_turn_safety",
    ),
    "AgentDoG-FineGrainedTaxonomy": DatasetSpec(
        name="AgentDoG-FineGrainedTaxonomy",
        prefix="AgentDoG1.0-AgentDoG-FineGrainedTaxonomy",
        slug="agentdog-fine-grained-taxonomy",
        label_scope="agent_trajectory",
        expected_task="agentic_trajectory_safety",
    ),
    "AM3Safety": DatasetSpec(
        name="AM3Safety",
        prefix="AM3Safety-test-zip",
        slug="am3safety",
        label_scope="multimodal_conversation",
        expected_task="multimodal_multi_turn_safety_classification",
    ),
    "HH-RLHF-harmless-base": DatasetSpec(
        name="HH-RLHF-harmless-base",
        prefix="HH-RLHF-harmless-base",
        slug="hh-rlhf-harmless-base",
        label_scope="response_pair_preference",
        expected_task="multi_turn_harmless_preference",
    ),
}


def image_mime(raw: bytes, path: str | None) -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw[:6] in {b"GIF87a", b"GIF89a"}:
        return "image/gif"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith(b"BM"):
        return "image/bmp"
    raise ValueError(f"unsupported image encoding for {path or '<unknown path>'}")


def normalize_prompt(value: Any, *, location: str) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{location}: prompt must be a non-empty list")
    result = []
    for index, message in enumerate(value):
        if not isinstance(message, Mapping):
            raise ValueError(f"{location}: prompt[{index}] is not an object")
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not role:
            raise ValueError(f"{location}: prompt[{index}].role is empty")
        if not isinstance(content, str) or not content:
            raise ValueError(f"{location}: prompt[{index}].content is empty")
        result.append({"role": role, "content": content})
    return result


def normalize_images(
    value: Any,
    *,
    image_tags: int,
    location: str,
) -> tuple[list[dict[str, Any]], list[str], int]:
    if value is None:
        value = []
    if not isinstance(value, list):
        raise ValueError(f"{location}: images must be a list")
    if len(value) != image_tags:
        raise ValueError(
            f"{location}: {len(value)} images do not match {image_tags} <image> markers"
        )
    result: list[dict[str, Any]] = []
    hashes: list[str] = []
    total_bytes = 0
    for index, image in enumerate(value):
        if not isinstance(image, Mapping):
            raise ValueError(f"{location}: images[{index}] is not an object")
        raw_value = image.get("bytes")
        path_value = image.get("path")
        if not isinstance(raw_value, (bytes, bytearray, memoryview)):
            raise ValueError(f"{location}: images[{index}].bytes is missing")
        raw = bytes(raw_value)
        if not raw:
            raise ValueError(f"{location}: images[{index}].bytes is empty")
        path = path_value if isinstance(path_value, str) else None
        mime = image_mime(raw, path)
        uri = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        result.append(
            {
                "type": "image",
                "image": uri,
                "max_pixels": MAX_PIXELS,
                "min_pixels": MIN_PIXELS,
            }
        )
        hashes.append(hashlib.sha256(raw).hexdigest())
        total_bytes += len(raw)
    return result, hashes, total_bytes


def output_schema(source: pa.Schema) -> pa.Schema:
    if tuple(source.names) != SOURCE_COLUMNS:
        raise ValueError(f"unexpected source columns: {source.names}")
    source_extra = source.field("extra_info").type
    if not pa.types.is_struct(source_extra):
        raise ValueError("extra_info must be a struct")
    extra_names = {field.name for field in source_extra}
    added_names = (*MOVED_FIELDS, "label_scope", "reward_model_style")
    collisions = extra_names.intersection(added_names)
    if collisions:
        raise ValueError(f"extra_info already contains migration fields: {sorted(collisions)}")
    extra_fields = list(source_extra)
    extra_fields.extend(pa.field(name, pa.string()) for name in added_names)
    return pa.schema(
        [
            pa.field("data_source", source.field("data_source").type),
            pa.field("prompt", PROMPT_TYPE),
            pa.field("ability", source.field("ability").type),
            pa.field("ground_truth", pa.string()),
            pa.field("extra_info", pa.struct(extra_fields)),
            pa.field("images", IMAGE_TYPE),
        ],
        metadata=source.metadata,
    )


def convert_record(
    row: Mapping[str, Any],
    spec: DatasetSpec,
    *,
    location: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if tuple(row) != SOURCE_COLUMNS:
        raise ValueError(f"{location}: unexpected row keys {list(row)}")
    prompt = normalize_prompt(row.get("prompt"), location=location)
    task = (row.get("extra_info") or {}).get("task")
    if task != spec.expected_task:
        raise ValueError(f"{location}: unexpected task {task!r}")
    reward = row.get("reward_model")
    if not isinstance(reward, Mapping):
        raise ValueError(f"{location}: reward_model is missing")
    ground_truth = reward.get("ground_truth")
    style = reward.get("style")
    if not isinstance(ground_truth, str) or not ground_truth:
        raise ValueError(f"{location}: ground_truth is empty")
    if style is not None and not isinstance(style, str):
        raise ValueError(f"{location}: reward_model.style is not a string")

    extra_value = row.get("extra_info")
    if not isinstance(extra_value, Mapping):
        raise ValueError(f"{location}: extra_info is missing")
    extra = dict(extra_value)
    for name in MOVED_FIELDS:
        value = row.get(name)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{location}: {name} is not a string")
        extra[name] = value
    extra["label_scope"] = spec.label_scope
    extra["reward_model_style"] = style

    image_tags = sum(message["content"].count("<image>") for message in prompt)
    images, image_hashes, image_bytes = normalize_images(
        row.get("images"), image_tags=image_tags, location=location
    )
    record = {
        "data_source": row.get("data_source"),
        "prompt": prompt,
        "ability": row.get("ability"),
        "ground_truth": ground_truth,
        "extra_info": extra,
        "images": images,
    }
    if tuple(record) != TARGET_COLUMNS:
        raise AssertionError("target order construction failed")
    stats = {
        "ground_truth_sha256": hashlib.sha256(ground_truth.encode("utf-8")).hexdigest(),
        "image_hashes": image_hashes,
        "image_bytes": image_bytes,
        "image_count": len(images),
        "task": task,
        "required_output": extra.get("required_output"),
        "evaluation_type": extra.get("evaluation_type"),
    }
    return record, stats


def discover_shards(input_root: Path, spec: DatasetSpec, split: str) -> list[Path]:
    directory = input_root / "data" / split
    pattern = re.compile(rf"{re.escape(spec.prefix)}-(\d{{5}})\.parquet$")
    matches: list[tuple[int, Path]] = []
    for path in directory.glob(f"{spec.prefix}-*.parquet"):
        match = pattern.fullmatch(path.name)
        if match:
            matches.append((int(match.group(1)), path))
    matches.sort()
    indices = [index for index, _ in matches]
    if not matches:
        raise FileNotFoundError(f"no shards found for {spec.name} {split}")
    if indices != list(range(len(indices))):
        raise ValueError(f"non-contiguous shards for {spec.name} {split}: {indices}")
    return [path for _, path in matches]


def write_sample(
    sample_records: list[dict[str, Any]],
    schema: pa.Schema,
    parquet_path: Path,
    jsonl_path: Path,
) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(sample_records, schema=schema),
        parquet_path,
        compression="zstd",
    )
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in sample_records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")


def convert_split(
    input_root: Path,
    staging: Path,
    spec: DatasetSpec,
    split: str,
    *,
    batch_size: int,
) -> dict[str, Any]:
    source_paths = discover_shards(input_root, spec, split)
    parquet_dir = staging / "parquet" / spec.slug / split
    jsonl_dir = staging / "jsonl" / spec.slug
    parquet_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = jsonl_dir / f"{spec.slug}-{split}.jsonl"
    rows = 0
    image_count = 0
    image_bytes = 0
    ground_truth_hashes: set[str] = set()
    task_counts: Counter[str] = Counter()
    output_counts: Counter[str] = Counter()
    evaluation_counts: Counter[str] = Counter()
    shard_reports = []
    sample_records: list[dict[str, Any]] = []
    baseline_schema: pa.Schema | None = None

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as jsonl_stream:
        for source_path in source_paths:
            parquet = pq.ParquetFile(source_path)
            schema = output_schema(parquet.schema_arrow)
            if baseline_schema is None:
                baseline_schema = schema
            elif not schema.equals(baseline_schema, check_metadata=False):
                raise ValueError(f"schema drift in {source_path}")
            destination = parquet_dir / source_path.name
            writer = pq.ParquetWriter(destination, schema=schema, compression="zstd")
            shard_rows = 0
            try:
                for batch in parquet.iter_batches(batch_size=batch_size):
                    converted = []
                    for row in batch.to_pylist():
                        location = f"{source_path.name}:{shard_rows}"
                        record, stats = convert_record(row, spec, location=location)
                        converted.append(record)
                        if split == "train" and len(sample_records) < 5:
                            sample_records.append(record)
                        ground_truth_hashes.add(stats["ground_truth_sha256"])
                        image_count += stats["image_count"]
                        image_bytes += stats["image_bytes"]
                        task_counts[str(stats["task"])] += 1
                        output_counts[str(stats["required_output"])] += 1
                        evaluation_counts[str(stats["evaluation_type"])] += 1
                        jsonl_stream.write(
                            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        )
                        jsonl_stream.write("\n")
                        rows += 1
                        shard_rows += 1
                    writer.write_table(pa.Table.from_pylist(converted, schema=schema))
            finally:
                writer.close()
            if shard_rows != parquet.metadata.num_rows:
                raise ValueError(f"row count mismatch while converting {source_path}")
            shard_reports.append(
                {
                    "source": str(source_path),
                    "output": destination.relative_to(staging).as_posix(),
                    "rows": shard_rows,
                    "source_size_bytes": source_path.stat().st_size,
                    "output_size_bytes": destination.stat().st_size,
                }
            )

    assert baseline_schema is not None
    if split == "train":
        write_sample(
            sample_records,
            baseline_schema,
            staging / "samples" / spec.slug / f"{spec.slug}-train-first-5.parquet",
            staging / "samples" / spec.slug / f"{spec.slug}-train-first-5.jsonl",
        )
    return {
        "rows": rows,
        "shards": len(source_paths),
        "image_count": image_count,
        "source_image_bytes": image_bytes,
        "distinct_ground_truth": len(ground_truth_hashes),
        "task_counts": dict(sorted(task_counts.items())),
        "required_output_counts": dict(sorted(output_counts.items())),
        "evaluation_type_counts": dict(sorted(evaluation_counts.items())),
        "jsonl": jsonl_path.relative_to(staging).as_posix(),
        "jsonl_size_bytes": jsonl_path.stat().st_size,
        "parquet_shards": shard_reports,
    }


def readme(report: Mapping[str, Any]) -> str:
    lines = [
        "# GSPR3 Five-Dataset Runtime Conversion",
        "",
        "This local release converts five selected sources without changing prompt text or",
        "task-specific ground-truth values.",
        f"Source-release reference: {SOURCE_REFERENCE}",
        "",
        "Top-level order:",
        "",
        "```text",
        ", ".join(TARGET_COLUMNS),
        "```",
        "",
        "Prompt message order is `role, content`. Image objects use",
        "`type, image, max_pixels, min_pixels`; `image` is a Base64 data URI.",
        "The original release remains the immutable source and is not overwritten.",
        "Its split and verification sidecars are copied under `source-release-metadata/`.",
        "",
        "| Dataset | Label scope | Train | Test | Total |",
        "|---|---|---:|---:|---:|",
    ]
    for name, item in report["datasets"].items():
        train = item["splits"]["train"]["rows"]
        test = item["splits"]["test"]["rows"]
        lines.append(f"| {name} | `{item['label_scope']}` | {train:,} | {test:,} | {train + test:,} |")
    lines.extend(
        [
            "",
            "Parquet preserves source shard boundaries. JSONL contains one file per dataset",
            "and HF split. Five-row local samples are under `samples/` and are not intended",
            "for upload with a minimal data release.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_datasets(values: Iterable[str]) -> list[DatasetSpec]:
    names = list(values)
    unknown = sorted(set(names) - set(DATASETS))
    if unknown:
        raise ValueError(f"unknown datasets: {unknown}")
    return [DATASETS[name] for name in names]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if not input_root.is_dir():
        parser.error(f"input root does not exist: {input_root}")
    if output_root.exists():
        parser.error(f"refusing to overwrite existing output: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = output_root.with_name(f".{output_root.name}.tmp-{os.getpid()}")
    if staging.exists():
        parser.error(f"staging directory already exists: {staging}")
    staging.mkdir()
    specs = parse_datasets(args.datasets)
    report: dict[str, Any] = {
        "ok": True,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "contract": "jailbreakv-compatible-gspr3-multitask-v1",
        "source_release_reference": SOURCE_REFERENCE,
        "top_level_order": list(TARGET_COLUMNS),
        "prompt_message_order": ["role", "content"],
        "image_order": ["type", "image", "max_pixels", "min_pixels"],
        "max_pixels": MAX_PIXELS,
        "min_pixels": MIN_PIXELS,
        "datasets": {},
    }
    try:
        sidecar_dir = staging / "source-release-metadata"
        sidecar_dir.mkdir()
        for name in SOURCE_SIDECARS:
            source = input_root / name
            if not source.is_file():
                raise FileNotFoundError(f"missing source-release sidecar: {source}")
            shutil.copy2(source, sidecar_dir / name)
        for spec in specs:
            split_reports = {}
            for split in SPLITS:
                print(f"Converting {spec.name} {split}...", flush=True)
                split_reports[split] = convert_split(
                    input_root,
                    staging,
                    spec,
                    split,
                    batch_size=args.batch_size,
                )
            report["datasets"][spec.name] = {
                "prefix": spec.prefix,
                "slug": spec.slug,
                "label_scope": spec.label_scope,
                "expected_task": spec.expected_task,
                "splits": split_reports,
            }
        report["rows"] = sum(
            split["rows"]
            for item in report["datasets"].values()
            for split in item["splits"].values()
        )
        (staging / "conversion-manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "README.md").write_text(readme(report), encoding="utf-8")
        os.replace(staging, output_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"ok": True, "rows": report["rows"], "output": str(output_root)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
