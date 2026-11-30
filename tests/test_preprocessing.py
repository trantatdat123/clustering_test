import csv
import json
import tempfile
import unittest
from pathlib import Path

from clustering_test.preprocessing import (
    DEFAULT_COLUMNS,
    convert_folder_to_csv,
    convert_json_to_csv,
    iter_json_objects_from_file,
    stream_json_files_to_csv,
)


class TestPreprocessing(unittest.TestCase):
    def _write_sample_json(self, path: Path, records: list[dict]) -> None:
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    def test_streaming_default_id_content_only(self) -> None:
        records = [
            {"id": "1", "content": "Xin chào Việt Nam", "title": "T1", "extra": {"a": 1}},
            {"id": "2", "content": "Thuê phòng trọ", "title": "T2"},
            {"id": "1", "content": "Duplicate should be skipped", "title": "T3"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "sample.json"
            out = tmp_path / "sample.csv"
            self._write_sample_json(src, records)

            streamed = list(iter_json_objects_from_file(src, chunk_size=64))
            self.assertEqual(len(streamed), 3)

            rows, cols = convert_json_to_csv(src, out)
            self.assertEqual(rows, 2)
            self.assertEqual(cols, len(DEFAULT_COLUMNS))

            with out.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, ["id", "content"])
                parsed = list(reader)
            self.assertEqual(parsed[0], {"id": "1", "content": "Xin chào Việt Nam"})
            self.assertEqual(parsed[1], {"id": "2", "content": "Thuê phòng trọ"})

    def test_sqlite_dedup_across_multiple_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "in"
            in_dir.mkdir()
            self._write_sample_json(
                in_dir / "a.json",
                [{"id": "10", "content": "A"}, {"id": "20", "content": "B"}],
            )
            self._write_sample_json(
                in_dir / "b.json",
                [{"id": "20", "content": "B dup"}, {"id": "30", "content": "C"}],
            )
            out_csv = tmp_path / "merged.csv"
            rows, cols = stream_json_files_to_csv(
                [in_dir / "a.json", in_dir / "b.json"],
                out_csv,
                deduplicate=True,
                dedup_backend="sqlite",
            )
            self.assertEqual((rows, cols), (3, 2))

            per_file_dir = tmp_path / "per_file"
            results = convert_folder_to_csv(in_dir, per_file_dir, per_file=True)
            self.assertEqual(len(results), 2)
            self.assertTrue((per_file_dir / "a.csv").exists())
            self.assertTrue((per_file_dir / "b.csv").exists())


if __name__ == "__main__":
    unittest.main()
