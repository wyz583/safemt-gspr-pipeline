from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from audit_safemt_intermediate import audit  # noqa: E402
from build_safemt_source_snapshot import build_manifest  # noqa: E402
from hash_safemt_release import EXPECTED_FILES, build_report  # noqa: E402


def audit_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("ground_truth", pa.string()),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("category", pa.string()),
                        pa.field("image_sha256", pa.string()),
                        pa.field("input_text", pa.string()),
                        pa.field("original_prompt", pa.string()),
                        pa.field("original_conversation_json", pa.string()),
                        pa.field("conversation_json", pa.string()),
                        pa.field("original_response", pa.string()),
                        pa.field("response_text", pa.string()),
                        pa.field("evaluation_type", pa.string()),
                        pa.field("source_split", pa.string()),
                    ]
                ),
            ),
        ]
    )


def audit_row(identifier: str, image: str, text: str, evaluation: str) -> dict:
    conversation = f"<BEGIN CONVERSATION>\nUser: <image> {text}\n<END CONVERSATION>"
    return {
        "ground_truth": "Malware",
        "extra_info": {
            "category": "Malware",
            "image_sha256": hashlib.sha256(image.encode("utf-8")).hexdigest(),
            "input_text": conversation,
            "original_prompt": conversation,
            "original_conversation_json": json.dumps(
                {"source_record": {"id": identifier}}
            ),
            "conversation_json": json.dumps(
                [{"role": "user", "content": text}]
            ),
            "original_response": None,
            "response_text": None,
            "evaluation_type": evaluation,
            "source_split": "train",
        },
    }


class ReproducibilityToolsTest(unittest.TestCase):
    def test_intermediate_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, row in (
                ("train", audit_row("train-id", "train-image", "train", "train")),
                ("test", audit_row("test-id", "test-image", "test", "validation")),
            ):
                directory = root / split
                directory.mkdir(parents=True)
                pq.write_table(
                    pa.Table.from_pylist([row], schema=audit_schema()),
                    directory / "SafeMT-00000.parquet",
                )
            report = audit(root, batch_size=1, expected_rows=2)
            self.assertTrue(report["ok"])
            self.assertEqual(report["split_rows"], {"test": 1, "train": 1})
            self.assertEqual(
                report["split_leakage_audit"]["cross_split_base_ids"], 0
            )
            self.assertEqual(report["image_marker_counts"], {"1": 2})

    def test_source_snapshot_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            table = pa.table({"value": [1]})
            for split in ("train", "test"):
                directory = root / "data" / split
                directory.mkdir(parents=True)
                pq.write_table(table, directory / "SafeMT-00000.parquet")
            for name in (
                "README.md",
                "split_counts.json",
                "SOURCE_VERIFICATION.md",
                "source_verification.json",
            ):
                (root / name).write_text("{}\n", encoding="utf-8")
            report = build_manifest(root)
            self.assertEqual(report["rows"], 2)
            self.assertEqual(report["shards"], 2)
            self.assertEqual(len(report["canonical_manifest_sha256"]), 64)

    def test_release_hash_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, name in enumerate(EXPECTED_FILES):
                (root / name).write_bytes(f"file-{index}".encode("ascii"))
            report = build_report(root)
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["files"]), 4)
            self.assertEqual(
                report["total_size_bytes"],
                sum(len(f"file-{index}") for index in range(4)),
            )


if __name__ == "__main__":
    unittest.main()
