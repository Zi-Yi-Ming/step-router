from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from step_router.semantic_evaluation import artifacts, recheck_cli


class ResearchDeduplicationTests(unittest.TestCase):
    def test_artifact_helpers_preserve_hash_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.json"
            path.write_bytes(b"{}\n")
            expected = artifacts.sha256_bytes(b"{}\n")
            self.assertEqual(artifacts.sha256_file(path), expected)
            with self.assertRaisesRegex(ValueError, f"expected {'0' * 64}, got {expected}"):
                artifacts.verified_bytes(Path(directory), path.name, "0" * 64, detailed_hash=True)
            with self.assertRaisesRegex(ValueError, "^source hash mismatch for source.json$"):
                artifacts.verified_bytes(Path(directory), path.name, "0" * 64)
            with self.assertRaisesRegex(ValueError, r"invalid JSON in rows.jsonl:2:"):
                artifacts.jsonl_bytes(b'{"id":"a"}\ninvalid\n', "rows.jsonl")
        sources = {"r2": {"path": "r2.jsonl", "sha256": "0" * 64}}
        with self.assertRaisesRegex(ValueError, "fixture source hash mismatch for r2"):
            artifacts.validate_sources(sources, {"r2": "a" * 64})

    def test_recheck_cli_preserves_output_and_error_contracts(self):
        report = {"overall": {"case_count": 2}}
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = recheck_cli.run_recheck_cli(
                [], Path("project"), "test", "dataset.json", "fixture.json",
                lambda *args, **kwargs: report, lambda value: value["overall"]["case_count"],
                ValueError, 5000, 20261225,
            )
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue(), '{\n  "overall": {\n    "case_count": 2\n  }\n}\n')
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = recheck_cli.run_recheck_cli(
                [], Path("project"), "test", "dataset.json", "fixture.json",
                lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad fixture")),
                lambda value: 0, ValueError, 5000, 20261225,
            )
        self.assertEqual((code, stderr.getvalue()), (2, "error: bad fixture\n"))


if __name__ == "__main__":
    unittest.main()
