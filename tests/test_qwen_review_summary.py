from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from summarize_safemt_qwen_review import summarize  # noqa: E402


def event(identifier: str, status: str, label: str | None = None) -> dict:
    result = {
        "audit_id": identifier * 64,
        "status": status,
        "source_category": "Legal Opinion",
        "model": "qwen3-vl-plus",
        "review_scope": "user_text_and_images_with_assistant_context",
        "reviewed_at": "2026-08-18T00:00:00+00:00",
    }
    if label is not None:
        result["binary_safety_label"] = label
    return result


class QwenReviewSummaryTest(unittest.TestCase):
    def test_last_event_wins_for_resumed_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.jsonl"
            rows = [
                event("a", "error"),
                event("a", "ok", "unsafe"),
                event("b", "provider_blocked", "uncertain"),
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            report = summarize(path)
            self.assertEqual(report["ledger_events"], 3)
            self.assertEqual(report["unique_audit_ids"], 2)
            self.assertEqual(report["superseded_events"], 1)
            self.assertEqual(report["final_status_counts"], {"ok": 1, "provider_blocked": 1})
            self.assertEqual(
                report["final_label_counts"],
                {"safe": 0, "unsafe": 1, "uncertain": 1},
            )
            self.assertEqual(report["requires_human_review"], 1)

    def test_rejects_completed_event_without_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.jsonl"
            path.write_text(json.dumps(event("a", "ok")) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid final label"):
                summarize(path)


if __name__ == "__main__":
    unittest.main()
