from __future__ import annotations

import sys
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from upload_private_hf_dataset_file import validate_repo_path  # noqa: E402


class PrivateHfUploaderPathTest(unittest.TestCase):
    def test_accepts_posix_repo_path(self) -> None:
        self.assertEqual(
            validate_repo_path("data/safemt-tier1.parquet"),
            PurePosixPath("data/safemt-tier1.parquet"),
        )

    def test_normalizes_windows_repo_path(self) -> None:
        self.assertEqual(
            validate_repo_path(r"data\safemt-tier1.parquet"),
            PurePosixPath("data/safemt-tier1.parquet"),
        )

    def test_rejects_paths_outside_data(self) -> None:
        for value in ("train.parquet", "other/train.parquet", "data/../README.md"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_repo_path(value)


if __name__ == "__main__":
    unittest.main()
