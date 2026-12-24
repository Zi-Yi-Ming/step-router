import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from step_router.__main__ import main
from step_router.importer import load_rows


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "cache-experiment.jsonl"

    def write(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    @patch("step_router.client.call", side_effect=AssertionError)
    def test_pending(self, _):
        self.write([dict(status="skipped_missing_env")])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["report", str(self.path)]), 0)
        self.assertIn("PENDING", out.getvalue())

    def test_import_two_repeats(self):
        rows = [dict(group="C", model=m, status="ok",
                     usage={"prompt_tokens": 12, "prompt_tokens_details": {"cached_tokens": c}})
                for m, c in zip(["step5", "step5", "step37-flash", "step5"], [0, 8, 0, 8])]
        self.write(rows * 2)
        parsed, skipped = load_rows(self.path)
        self.assertFalse(skipped)
        self.assertEqual(sum(x["switched"] for x in parsed), 4)
        self.assertEqual(parsed[0]["cached"], 0)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["report", str(self.path), "--out", str(self.path.parent)]), 0)
        html, = self.path.parent.glob("*/report.html")
        self.assertIn("来源未核验", html.read_text(encoding="utf-8"))

    def test_import_stepthesis_v2_records(self):
        rows = [dict(
            group="C", model=model, request_model=native, turn=turn,
            status="ok", observed=True, data_source="step_plan_api",
            usage={"prompt_tokens": 100, "completion_tokens": 10,
                   "prompt_tokens_details": {"cached_tokens": cached}},
            total_latency_ms=12.5, ttft_ms=4.0,
        ) for turn, (model, native, cached) in enumerate(zip(
            ["step5", "step5", "step37-flash", "step5"],
            ["step-5", "step-5", "step-3.7-flash", "step-5"],
            [0, 80, 0, 80],
        ), start=1)]
        self.write(rows)
        parsed, skipped = load_rows(self.path)
        self.assertFalse(skipped)
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[-1]["cached"], 80)
        self.assertEqual(parsed[-1]["elapsed_ms"], 12.5)

    def test_mock_mixed_and_invalid_rows(self):
        row = dict(group="A", model="step-5", prompt_tokens=20)
        for rows in ([row], [dict(row, mode="mock")] * 4,
                     [dict(row, status="error")] * 4, [dict(status="not_run")] + [row] * 4):
            self.write(rows)
            with self.assertRaises(ValueError):
                load_rows(self.path)
