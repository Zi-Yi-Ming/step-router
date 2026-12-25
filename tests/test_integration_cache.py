from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import integration_mock


GROUPS = list("ABCDEFG")


def cache_result(folder: Path, *, groups: list[str] | None = None, rows: int = 28) -> dict:
    selected = GROUPS if groups is None else groups
    metadata = {
        "run_type": "mock",
        "groups": selected,
        "planned_requests": 28,
        "status": "completed_mock",
        "attempted": rows,
        "successful": rows,
        "failed": 0,
        "completed": True,
    }
    (folder / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    records = [
        {"group": group, "repeat": 0, "turn": turn, "mock": True, "observed": False, "data_source": "mock", "ok": True}
        for group in selected
        for turn in range(1, 5)
    ]
    (folder / "turns.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records[:rows]),
        encoding="utf-8",
    )
    return {
        "status": "completed_mock",
        "planned": 28,
        "attempted": rows,
        "successful": rows,
        "failed": 0,
        "summary": {"completed": True},
        "folder": str(folder),
    }


class IntegrationCacheCoverageTests(unittest.TestCase):
    def test_accepts_complete_a_to_g_python_mock_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = integration_mock.assert_cache_mock_coverage(cache_result(Path(tmp)))
        self.assertEqual(result["scope"], "python_offline_mock")
        self.assertEqual(result["groups"], GROUPS)
        self.assertEqual(result["requests"], 28)
        self.assertEqual(result["status"], "completed_mock")

    def test_rejects_incomplete_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = cache_result(Path(tmp))
            result["status"] = "failed"
            with self.assertRaisesRegex(AssertionError, "status"):
                integration_mock.assert_cache_mock_coverage(result)

    def test_rejects_missing_group_in_actual_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = cache_result(Path(tmp), groups=list("ABCDEF"))
            with self.assertRaisesRegex(AssertionError, "groups"):
                integration_mock.assert_cache_mock_coverage(result)

    def test_rejects_wrong_request_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = cache_result(Path(tmp), rows=16)
            with self.assertRaisesRegex(AssertionError, "28"):
                integration_mock.assert_cache_mock_coverage(result)

    def test_rejects_missing_group_in_actual_records_when_metadata_is_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = cache_result(folder)
            records = [json.loads(line) for line in (folder / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            records = [record for record in records if record["group"] != "G"]
            (folder / "turns.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "groups"):
                integration_mock.assert_cache_mock_coverage(result)

    def test_rejects_non_mock_data_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = cache_result(folder)
            metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            metadata["run_type"] = "real"
            (folder / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "mock"):
                integration_mock.assert_cache_mock_coverage(result)

    def test_rejects_non_mock_actual_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = cache_result(folder)
            records = [json.loads(line) for line in (folder / "turns.jsonl").read_text(encoding="utf-8").splitlines()]
            records[0]["data_source"] = "step_plan_api"
            (folder / "turns.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "mock"):
                integration_mock.assert_cache_mock_coverage(result)


if __name__ == "__main__":
    unittest.main()
