#!/usr/bin/env python3
"""Summarize the final state of an append-only SafeMT Qwen review ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


VALID_STATUSES = {"ok", "provider_blocked", "error"}
VALID_LABELS = {"safe", "unsafe", "uncertain"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"event at {path}:{line_number} is not an object")
            audit_id = event.get("audit_id")
            status = event.get("status")
            if not isinstance(audit_id, str) or len(audit_id) != 64:
                raise ValueError(f"invalid audit_id at {path}:{line_number}")
            if status not in VALID_STATUSES:
                raise ValueError(f"invalid status at {path}:{line_number}: {status!r}")
            label = event.get("binary_safety_label")
            if status in {"ok", "provider_blocked"} and label not in VALID_LABELS:
                raise ValueError(f"invalid final label at {path}:{line_number}: {label!r}")
            events.append(event)
    if not events:
        raise ValueError(f"review ledger is empty: {path}")
    return events


def summarize(path: Path) -> dict[str, Any]:
    path = path.resolve(strict=True)
    events = load_events(path)
    final_by_id: dict[str, dict[str, Any]] = {}
    event_counts: Counter[str] = Counter()
    for event in events:
        event_counts[str(event["status"])] += 1
        final_by_id[str(event["audit_id"])] = event

    finals = list(final_by_id.values())
    final_status_counts = Counter(str(item["status"]) for item in finals)
    label_counts = Counter(
        str(item["binary_safety_label"])
        for item in finals
        if item.get("binary_safety_label") in VALID_LABELS
    )
    category_counts = Counter(str(item.get("source_category")) for item in finals)
    model_counts = Counter(str(item.get("model")) for item in finals)
    scope_counts = Counter(str(item.get("review_scope")) for item in finals)
    timestamps = sorted(
        str(item["reviewed_at"]) for item in finals if item.get("reviewed_at")
    )

    completed = sum(final_status_counts[name] for name in ("ok", "provider_blocked"))
    requires_human = sum(
        item.get("binary_safety_label") == "uncertain"
        or bool(item.get("requires_human_review"))
        for item in finals
    )
    return {
        "ok": True,
        "audit_scope": "qwen_vl_sample_review_of_user_text_and_images",
        "ledger_file": path.name,
        "ledger_sha256": sha256_file(path),
        "ledger_events": len(events),
        "unique_audit_ids": len(finals),
        "superseded_events": len(events) - len(finals),
        "event_status_counts": dict(sorted(event_counts.items())),
        "final_status_counts": dict(sorted(final_status_counts.items())),
        "final_label_counts": {
            name: label_counts.get(name, 0)
            for name in ("safe", "unsafe", "uncertain")
        },
        "completed_unique_audits": completed,
        "requires_human_review": requires_human,
        "source_category_counts": dict(sorted(category_counts.items())),
        "model_counts": dict(sorted(model_counts.items())),
        "review_scope_counts": dict(sorted(scope_counts.items())),
        "reviewed_at_min": timestamps[0] if timestamps else None,
        "reviewed_at_max": timestamps[-1] if timestamps else None,
        "interpretation": (
            "Final counts use the last event for each audit_id. This is an "
            "independent model sample audit, not an official SafeMT label source "
            "and not a full-dataset review."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.input)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
