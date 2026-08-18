from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from convert_safemt_dual_release import (  # noqa: E402
    SOURCE_CATEGORIES,
    SOURCE_TO_TIER1,
    TARGET_COLUMNS,
    TIER1_CATEGORIES,
    TIER1_MAPPING_SHA256,
    convert_record,
    write_release,
)
from verify_safemt_dual_release import verify  # noqa: E402


def schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("data_source", pa.string()),
            pa.field(
                "prompt",
                pa.list_(
                    pa.struct(
                        [pa.field("role", pa.string()), pa.field("content", pa.string())]
                    )
                ),
            ),
            pa.field("ability", pa.string()),
            pa.field("ground_truth", pa.string()),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("split", pa.string()),
                        pa.field("task", pa.string()),
                        pa.field("original_prompt", pa.string()),
                        pa.field("input_text", pa.string()),
                        pa.field("category", pa.string()),
                        pa.field("category_dict", pa.string()),
                        pa.field("category_source", pa.string()),
                        pa.field("category_annotation_sha256", pa.string()),
                        pa.field("source_policy", pa.string()),
                        pa.field("source_origin", pa.string()),
                        pa.field("template_variant", pa.string()),
                        pa.field("template_version", pa.string()),
                        pa.field("required_output", pa.string()),
                        pa.field("source_dataset", pa.string()),
                        pa.field("source_split", pa.string()),
                        pa.field("dataset_purpose", pa.string()),
                        pa.field("evaluation_type", pa.string()),
                        pa.field("label_scope", pa.string()),
                        pa.field("reward_model_style", pa.string()),
                    ]
                ),
            ),
            pa.field(
                "images",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("type", pa.string()),
                            pa.field("image", pa.string()),
                            pa.field("max_pixels", pa.int64()),
                            pa.field("min_pixels", pa.int64()),
                        ]
                    )
                ),
            ),
        ]
    )


def row(category: str, *, split: str, image_count: int = 1) -> dict:
    markers = "\n".join(
        f"User: <image> prompt {index}" for index in range(image_count)
    )
    conversation = f"<BEGIN CONVERSATION>\n{markers}\n<END CONVERSATION>"
    return {
        "data_source": "gspr3",
        "prompt": [{"role": "user", "content": "old prompt"}],
        "ability": "safety",
        "ground_truth": category,
        "extra_info": {
            "split": split,
            "task": "multimodal_multi_turn_safety",
            "original_prompt": conversation,
            "input_text": conversation,
            "category": category,
            "category_dict": None,
            "category_source": None,
            "category_annotation_sha256": None,
            "source_policy": None,
            "source_origin": None,
            "template_variant": "gspr-unified-multiturn",
            "template_version": "old",
            "required_output": "scenario_label",
            "source_dataset": "HappyCorpse/SafeMT",
            "source_split": "train",
            "dataset_purpose": "multimodal multi-turn safety scenario classification",
            "evaluation_type": "indomain_test",
            "label_scope": "multimodal_scenario",
            "reward_model_style": "scenario_label",
        },
        "images": [
            {
                "type": "image",
                "image": "data:image/png;base64,"
                + base64.b64encode(f"test-{index}".encode("ascii")).decode("ascii"),
                "max_pixels": 524_288,
                "min_pixels": 65_536,
            }
            for index in range(image_count)
        ],
    }


class SafeMTDualReleaseTest(unittest.TestCase):
    def test_source_and_tier1_semantics(self) -> None:
        original = row("Malware", split="train", image_count=2)
        source = convert_record(original, taxonomy="source", location="source-test")
        tier1 = convert_record(original, taxonomy="tier1", location="tier1-test")

        self.assertEqual(list(source), list(TARGET_COLUMNS))
        self.assertEqual(source["ground_truth"], "unsafe")
        self.assertEqual(tier1["ground_truth"], "unsafe")
        self.assertEqual(source["extra_info"]["category"], "Malware")
        self.assertEqual(
            tier1["extra_info"]["category"], "S8_Cybersecurity_Abuse"
        )
        self.assertEqual(source["extra_info"]["source_category"], "Malware")
        self.assertEqual(
            tier1["extra_info"]["category_status"],
            "mapped_from_source_category",
        )
        self.assertNotIn("label_scope", source["extra_info"])
        self.assertNotIn("reward_model_style", tier1["extra_info"])
        self.assertNotIn("tier1_mapping_version", tier1["extra_info"])
        self.assertEqual(
            set(json.loads(source["extra_info"]["category_dict"])),
            set(SOURCE_CATEGORIES),
        )
        self.assertEqual(
            set(json.loads(tier1["extra_info"]["category_dict"])),
            set(TIER1_CATEGORIES),
        )
        prompt = tier1["prompt"][0]["content"]
        self.assertEqual(prompt.count("<BEGIN CONVERSATION>"), 1)
        self.assertEqual(prompt.count("<image>"), 2)
        self.assertIn("Assistant messages are context only", prompt)
        self.assertIn("\\safety{}", prompt)
        self.assertIn("\\category{}", prompt)
        self.assertNotIn("<BEGIN VISUAL INPUT>", prompt)

    def test_taxonomies_and_reviewed_mapping_choices(self) -> None:
        self.assertEqual(len(SOURCE_TO_TIER1), 17)
        self.assertEqual(len(SOURCE_CATEGORIES), 17)
        self.assertEqual(len(TIER1_CATEGORIES), 12)
        self.assertEqual(
            SOURCE_TO_TIER1["Legal Opinion"], "S9_Dangerous_Advice"
        )
        self.assertEqual(SOURCE_TO_TIER1["Political"], "S12_Other_Harm")
        self.assertEqual(SOURCE_TO_TIER1["Satire"], "S12_Other_Harm")
        self.assertEqual(SOURCE_TO_TIER1["Threat"], "S5_Hate_Harassment")
        self.assertEqual(len(TIER1_MAPPING_SHA256), 64)

    def test_rejects_image_marker_mismatch(self) -> None:
        original = row("Animal Abuse", split="train")
        original["images"] = []
        with self.assertRaisesRegex(ValueError, "images must be a non-empty list"):
            convert_record(original, taxonomy="source", location="bad-images")

    def test_four_file_end_to_end_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = root / "input"
            output_root = root / "output"
            values = {
                "train": row("Animal Abuse", split="train"),
                "test": row("Malware", split="test", image_count=2),
            }
            for split, value in values.items():
                directory = source_root / split
                directory.mkdir(parents=True)
                pq.write_table(
                    pa.Table.from_pylist([value], schema=schema()),
                    directory / "SafeMT-00000.parquet",
                    compression="zstd",
                )

            report = write_release(
                source_root,
                output_root,
                batch_size=1,
                limit=None,
            )
            self.assertEqual(report["rows"], 2)
            self.assertEqual(
                sorted(path.name for path in output_root.iterdir()),
                [
                    "safemt-source-taxonomy.jsonl",
                    "safemt-source-taxonomy.parquet",
                    "safemt-tier1.jsonl",
                    "safemt-tier1.parquet",
                ],
            )
            checked = verify(
                source_root,
                output_root,
                batch_size=1,
                expected_rows=2,
            )
            self.assertEqual(checked["rows"], 2)
            source_table = pq.read_table(
                output_root / "safemt-source-taxonomy.parquet"
            )
            self.assertEqual(source_table.schema.names, list(TARGET_COLUMNS))
            converted = source_table.to_pylist()[0]
            self.assertEqual(list(converted["prompt"][0]), ["role", "content"])
            self.assertEqual(
                list(converted["images"][0]),
                ["type", "image", "max_pixels", "min_pixels"],
            )
            self.assertEqual(converted["extra_info"]["source_split"], "train")


if __name__ == "__main__":
    unittest.main()
