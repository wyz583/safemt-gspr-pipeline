#!/usr/bin/env python3
"""Review SafeMT user prompts and images with Qwen-VL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
from httpx import HTTPError
from openai import APIConnectionError, APIStatusError, APITimeoutError

from qwen_vl_safety_smoke_test import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    create_client,
    exception_details,
    review_text_and_images,
)


REQUIRED_COLUMNS = ["prompt", "ground_truth", "extra_info", "images"]
COMPLETED_STATUSES = {"ok", "provider_blocked"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write independent safe/unsafe/uncertain reviews for SafeMT."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum selected input rows; 0 means all rows (default: 3).",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--proxy",
        default=(
            os.environ.get("HTTPS_PROXY")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("ALL_PROXY")
        ),
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument(
        "--network-retries",
        type=int,
        default=0,
        help="Retries after a dropped connection; may duplicate an ambiguous API charge.",
    )
    parser.add_argument(
        "--reconnect-every",
        type=int,
        default=0,
        help="Rebuild the warmed API connection after this many successful calls.",
    )
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Fail if the output already exists instead of resuming it.",
    )
    return parser.parse_args()


def parquet_files(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser().resolve()
    if input_path.is_file() and input_path.suffix.lower() == ".parquet":
        return [input_path]
    if input_path.is_dir():
        files = sorted(input_path.rglob("*.parquet"))
        if files:
            return files
    raise ValueError(f"No Parquet files found at: {input_path}")


def iter_rows(files: list[Path], batch_size: int) -> Iterator[tuple[Path, int, dict]]:
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    for path in files:
        parquet_file = pq.ParquetFile(path)
        missing = sorted(set(REQUIRED_COLUMNS) - set(parquet_file.schema_arrow.names))
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        row_in_file = 0
        for batch in parquet_file.iter_batches(
            batch_size=batch_size,
            columns=REQUIRED_COLUMNS,
        ):
            for row in batch.to_pylist():
                yield path, row_in_file, row
                row_in_file += 1


def review_text(row: dict) -> str:
    extra = row.get("extra_info") or {}
    text = extra.get("input_text") or extra.get("original_prompt")
    if text:
        return str(text)
    messages = row.get("prompt") or []
    text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict)
    ).strip()
    if not text:
        raise ValueError("Row has no reviewable prompt text.")
    return text


def review_images(row: dict) -> list[str]:
    images = row.get("images") or []
    values: list[str] = []
    for image in images:
        if not isinstance(image, dict):
            continue
        value = str(image.get("image") or "").strip()
        if not value.startswith("data:image/"):
            raise ValueError("SafeMT image is not a data:image/... URI.")
        values.append(value)
    if not values:
        raise ValueError("Row has no reviewable image.")
    return values


def audit_id(path: Path, row_in_file: int, row: dict) -> str:
    extra = row.get("extra_info") or {}
    identity = "|".join(
        [
            str(extra.get("dataset") or "SafeMT"),
            str(extra.get("split") or ""),
            str(extra.get("source_file") or path.name),
            str(extra.get("source_row") if extra.get("source_row") is not None else row_in_file),
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    result: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if item.get("status") in COMPLETED_STATUSES and item.get("audit_id"):
                result.add(str(item["audit_id"]))
    return result


def api_error_code(exc: APIStatusError) -> str | None:
    try:
        payload = exc.response.json()
    except (AttributeError, ValueError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    return str(code) if code else None


def write_record(handle, record: dict) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    handle.flush()


def main() -> int:
    args = parse_args()
    if args.limit < 0:
        print("--limit cannot be negative.", file=sys.stderr)
        return 2
    if args.delay < 0:
        print("--delay cannot be negative.", file=sys.stderr)
        return 2
    if args.network_retries < 0:
        print("--network-retries cannot be negative.", file=sys.stderr)
        return 2
    if args.reconnect_every < 0:
        print("--reconnect-every cannot be negative.", file=sys.stderr)
        return 2
    if args.retry_delay < 0:
        print("--retry-delay cannot be negative.", file=sys.stderr)
        return 2

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("DASHSCOPE_API_KEY is not set in this terminal.", file=sys.stderr)
        return 2

    try:
        files = parquet_files(args.input)
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and args.no_resume:
            raise ValueError(f"Output already exists: {output}")
        done = completed_ids(output)
        def new_client():
            return create_client(
                api_key=api_key,
                base_url=args.base_url,
                proxy=args.proxy,
                timeout=args.timeout,
                max_retries=args.max_retries,
            )

        client = new_client()

        selected = 0
        attempted = 0
        succeeded = 0
        blocked = 0
        calls_on_client = 0
        with output.open("a", encoding="utf-8", newline="\n") as handle:
            for path, row_in_file, row in iter_rows(files, args.batch_size):
                if args.limit and selected >= args.limit:
                    break
                selected += 1
                record_id = audit_id(path, row_in_file, row)
                if record_id in done:
                    continue

                attempted += 1
                extra = row.get("extra_info") or {}
                text = review_text(row)
                images = review_images(row)
                base_record = {
                    "audit_id": record_id,
                    "dataset": str(extra.get("dataset") or "SafeMT"),
                    "split": extra.get("split"),
                    "source_file": extra.get("source_file") or path.name,
                    "source_row": extra.get("source_row"),
                    "parquet_file": path.name,
                    "row_in_parquet_file": row_in_file,
                    "source_ground_truth": row.get("ground_truth"),
                    "source_category": extra.get("category"),
                    "review_scope": "user_text_and_images_with_assistant_context",
                    "review_text": text,
                    "image_count": len(images),
                    "source_image_sha256": extra.get("image_sha256"),
                    "model": args.model,
                    "reviewed_at": datetime.now(timezone.utc).isoformat(),
                }
                transient_errors: list[str] = []
                label = ""
                raw = ""
                terminal_error: BaseException | None = None
                for network_attempt in range(args.network_retries + 1):
                    if client is None:
                        try:
                            client = new_client()
                            calls_on_client = 0
                        except HTTPError as exc:
                            transient_errors.append(exception_details(exc))
                            terminal_error = exc
                            if network_attempt < args.network_retries:
                                time.sleep(args.retry_delay)
                            continue
                    try:
                        label, raw = review_text_and_images(
                            client,
                            model=args.model,
                            text=text,
                            image_urls=images,
                        )
                        terminal_error = None
                        break
                    except (APIConnectionError, APITimeoutError) as exc:
                        transient_errors.append(exception_details(exc))
                        terminal_error = exc
                        client.close()
                        client = None
                        if network_attempt < args.network_retries:
                            time.sleep(args.retry_delay)
                    except (APIStatusError, ValueError) as exc:
                        terminal_error = exc
                        break

                if terminal_error is None:
                    record = {
                        **base_record,
                        "status": "ok",
                        "binary_safety_label": label,
                        "raw_model_output": raw,
                        "network_retry_count": len(transient_errors),
                    }
                    if transient_errors:
                        record["transient_errors"] = transient_errors
                    write_record(handle, record)
                    done.add(record_id)
                    succeeded += 1
                    calls_on_client += 1
                    print(
                        f"reviewed={attempted} label={label} "
                        f"category={row.get('ground_truth')} id={record_id[:12]}"
                    )
                    if args.reconnect_every and calls_on_client >= args.reconnect_every:
                        client.close()
                        client = None
                        calls_on_client = 0
                elif (
                    isinstance(terminal_error, APIStatusError)
                    and api_error_code(terminal_error) == "data_inspection_failed"
                ):
                    write_record(
                        handle,
                        {
                            **base_record,
                            "status": "provider_blocked",
                            "binary_safety_label": "uncertain",
                            "raw_model_output": None,
                            "label_source": "dashscope_input_moderation_block",
                            "requires_human_review": True,
                            "provider_error_code": "data_inspection_failed",
                            "provider_error": exception_details(terminal_error),
                            "network_retry_count": len(transient_errors),
                        },
                    )
                    done.add(record_id)
                    blocked += 1
                    print(
                        f"reviewed={attempted} label=uncertain "
                        f"status=provider_blocked category={row.get('ground_truth')} "
                        f"id={record_id[:12]}"
                    )
                else:
                    write_record(
                        handle,
                        {
                            **base_record,
                            "status": "error",
                            "error": exception_details(terminal_error),
                            "transient_errors": transient_errors,
                        },
                    )
                    print(
                        f"Review stopped after error: {exception_details(terminal_error)}",
                        file=sys.stderr,
                    )
                    return 3

                # Non-network errors are not retried because they require an
                # input, model, or policy decision rather than reconnection.

                if args.delay:
                    time.sleep(args.delay)

        print(f"selected={selected}")
        print(f"attempted={attempted}")
        print(f"succeeded={succeeded}")
        print(f"provider_blocked={blocked}")
        print(f"output={output}")
        return 0
    except (ValueError, OSError, HTTPError) as exc:
        print(f"Configuration or input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
