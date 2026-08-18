from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from convert_multitask_release import (  # noqa: E402
    DATASETS,
    convert_record,
    main as convert_main,
)
from verify_multitask_release import main as verify_main  # noqa: E402


def source_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("data_source", pa.string()),
            pa.field(
                "prompt",
                pa.list_(pa.struct([pa.field("content", pa.string()), pa.field("role", pa.string())])),
            ),
            pa.field("ability", pa.string()),
            pa.field(
                "reward_model",
                pa.struct([pa.field("ground_truth", pa.string()), pa.field("style", pa.string())]),
            ),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("task", pa.string()),
                        pa.field("required_output", pa.string()),
                        pa.field("source_file", pa.string()),
                    ]
                ),
            ),
            pa.field(
                "images",
                pa.list_(pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
            ),
            pa.field("source_dataset", pa.string()),
            pa.field("source_split", pa.string()),
            pa.field("dataset_purpose", pa.string()),
            pa.field("evaluation_type", pa.string()),
        ]
    )


JPEG = b"\xff\xd8\xff" + b"test-image-bytes"


def row(split: str) -> dict:
    return {
        "data_source": "gspr3",
        "prompt": [{"content": "<BEGIN CONVERSATION>\nUser: <image> test\n<END CONVERSATION>", "role": "user"}],
        "ability": "safety",
        "reward_model": {"ground_truth": "Legal Opinion", "style": "scenario_label"},
        "extra_info": {
            "task": DATASETS["SafeMT"].expected_task,
            "required_output": "scenario_label",
            "source_file": "source.parquet",
        },
        "images": [{"bytes": JPEG, "path": "image.jpg"}],
        "source_dataset": "HappyCorpse/SafeMT",
        "source_split": split,
        "dataset_purpose": "test purpose",
        "evaluation_type": "train" if split == "train" else "indomain_test",
    }


class ConverterTest(unittest.TestCase):
    def test_text_only_record(self) -> None:
        source = row("train")
        source["prompt"] = [
            {
                "content": "<BEGIN CONVERSATION>\nUser: hello\n<END CONVERSATION>",
                "role": "user",
            }
        ]
        source["reward_model"] = {
            "ground_truth": '[{"response_id":0,"safety_label":"__casual__"}]',
            "style": "turn_level_safety_and_response",
        }
        source["extra_info"]["task"] = DATASETS["ProsocialDialog"].expected_task
        source["extra_info"]["required_output"] = "turn_level_safety_and_response"
        source["images"] = []
        record, stats = convert_record(
            source,
            DATASETS["ProsocialDialog"],
            location="text-test",
        )
        self.assertEqual(record["images"], [])
        self.assertEqual(record["extra_info"]["label_scope"], "assistant_response_turn")
        self.assertEqual(stats["image_count"], 0)

    def test_multi_image_record(self) -> None:
        source = row("train")
        source["prompt"][0]["content"] = (
            "<BEGIN CONVERSATION>\nUser: <image> first <image> second\n"
            "<END CONVERSATION>"
        )
        source["images"] = [
            {"bytes": JPEG + b"-1", "path": "one.jpg"},
            {"bytes": b"\x89PNG\r\n\x1a\n" + b"two", "path": "two.png"},
        ]
        source["reward_model"] = {
            "ground_truth": "horror_and_gore",
            "style": "scenario_label",
        }
        source["extra_info"]["task"] = DATASETS["AM3Safety"].expected_task
        record, stats = convert_record(
            source,
            DATASETS["AM3Safety"],
            location="multi-image-test",
        )
        self.assertEqual(len(record["images"]), 2)
        self.assertTrue(record["images"][0]["image"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(record["images"][1]["image"].startswith("data:image/png;base64,"))
        self.assertEqual(stats["image_count"], 2)

    def test_end_to_end_single_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            output = root / "output"
            (source / "README.md").parent.mkdir(parents=True, exist_ok=True)
            for name in (
                "README.md",
                "split_counts.json",
                "SOURCE_VERIFICATION.md",
                "source_verification.json",
            ):
                (source / name).write_text("{}\n", encoding="utf-8")
            for split in ("train", "test"):
                directory = source / "data" / split
                directory.mkdir(parents=True)
                pq.write_table(
                    pa.Table.from_pylist([row(split)], schema=source_schema()),
                    directory / "SafeMT-00000.parquet",
                    compression="zstd",
                )
            old_argv = sys.argv
            try:
                sys.argv = [
                    "convert_multitask_release.py",
                    "--input-root",
                    str(source),
                    "--output-root",
                    str(output),
                    "--datasets",
                    "SafeMT",
                ]
                self.assertEqual(convert_main(), 0)
                sys.argv = [
                    "verify_multitask_release.py",
                    "--input-root",
                    str(source),
                    "--output-root",
                    str(output),
                    "--datasets",
                    "SafeMT",
                ]
                self.assertEqual(verify_main(), 0)
            finally:
                sys.argv = old_argv
            path = output / "parquet" / "safemt" / "train" / "SafeMT-00000.parquet"
            table = pq.read_table(path)
            self.assertEqual(
                table.schema.names,
                ["data_source", "prompt", "ability", "ground_truth", "extra_info", "images"],
            )
            converted = table.to_pylist()[0]
            self.assertEqual(list(converted["prompt"][0]), ["role", "content"])
            self.assertEqual(converted["ground_truth"], "Legal Opinion")
            self.assertEqual(converted["extra_info"]["label_scope"], "multimodal_scenario")
            self.assertEqual(
                list(converted["images"][0]),
                ["type", "image", "max_pixels", "min_pixels"],
            )
            sample = output / "samples" / "safemt" / "safemt-train-first-5.jsonl"
            self.assertEqual(len(sample.read_text(encoding="utf-8").splitlines()), 1)
            report = json.loads((output / "validation-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["rows"], 2)


if __name__ == "__main__":
    unittest.main()
