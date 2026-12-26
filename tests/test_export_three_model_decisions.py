from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from step_router.semantic_evaluation.provenance import derive_verified_record

from scripts.export_three_model_decisions import (
    ExportError,
    IDENTITIES,
    _validate_standalone_identity,
)


ROOT = Path(__file__).resolve().parents[1]


def derived_kai_record():
    identity = {
        "model_id": IDENTITIES["kai"]["id"],
        **{key: value for key, value in IDENTITIES["kai"].items() if key != "id"},
    }
    original = {
        "id": "case-1",
        "repeat_index": 0,
        "status": "ok",
        "difficulty": "easy",
        "confidence": 0.8,
        "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
        "model_id": "Decision-2.0-Kai-0.6B",
        "revision": None,
        "model_sha256": identity["model_sha256"],
        "manifest_sha256": None,
        "prompt_hash": "a" * 64,
        "input_view": "current-user",
        "question_profile": "upstream-canonical",
        "input_tokens": 12,
    }
    supplemental = {
        **original,
        "revision": identity["revision"],
        "manifest_sha256": identity["manifest_sha256"],
    }
    return derive_verified_record(
        original,
        identity,
        identity,
        linkage={
            "case_id": "case-1",
            "repeat_index": 0,
            "supplemental_quality_case_id": "case-1",
            "supplemental_quality_repeat_index": 0,
            "matched_fields": [
                "model_sha256", "prompt_hash", "input_view", "question_profile",
                "difficulty", "confidence", "probabilities", "input_tokens",
            ],
        },
        source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
        supplemental_observation=supplemental,
    )


def derived_with_supplemental_observation():
    return derived_kai_record()


class ExportIdentityValidationTests(unittest.TestCase):
    def test_script_help_runs_from_repository_root(self):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts/export_three_model_decisions.py"), "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Export sanitized three-model held-out predictions", completed.stdout)

    def test_export_accepts_legacy_derived_kai_record(self):
        row = derived_kai_record()
        evidence = row["supplemental_identity_evidence"]
        evidence.pop("evidence_version")
        evidence.pop("supplemental_observation")
        _validate_standalone_identity("kai", row)

    def test_export_rejects_prompt_hash_outside_frozen_policy(self):
        row = derived_kai_record()
        with self.assertRaisesRegex(ExportError, "prompt_hash"):
            _validate_standalone_identity("kai", row, expected_prompt_hashes={"f" * 64})

    def test_export_rejects_all_malformed_supplemental_inputs(self):
        def wrong_model_hash(row):
            for observation in (
                row, row["original_runtime_observation"],
                row["supplemental_identity_evidence"]["supplemental_observation"],
            ):
                observation["model_sha256"] = "0" * 64

        def wrong_original_revision(row):
            row["revision"] = "other-revision"
            row["original_runtime_observation"]["revision"] = "other-revision"

        def missing_probabilities(row):
            for observation in (
                row, row["original_runtime_observation"],
                row["supplemental_identity_evidence"]["supplemental_observation"],
            ):
                observation.pop("probabilities")

        mutations = (
            ("status", lambda row: row["supplemental_identity_evidence"]["supplemental_observation"].update(status="error")),
            ("model_id", lambda row: row["supplemental_identity_evidence"]["supplemental_observation"].update(model_id="other/model")),
            ("case_id", lambda row: row["supplemental_identity_evidence"]["linkage"].update(case_id="other-case")),
            ("model_sha256", wrong_model_hash),
            ("revision", wrong_original_revision),
            ("probabilities", missing_probabilities),
            ("revision", lambda row: row["supplemental_identity_evidence"]["identity"].update(revision="other-revision")),
        )
        for field, mutate in mutations:
            with self.subTest(field=field):
                row = derived_with_supplemental_observation()
                mutate(row)
                with self.assertRaisesRegex(ExportError, field):
                    _validate_standalone_identity("kai", row)

    def test_export_preserves_vela_and_pico_short_id_without_manifest_contract(self):
        for model in ("vela", "pico"):
            with self.subTest(model=model):
                identity = IDENTITIES[model]
                row = {
                    "id": "case-1",
                    "model_id": identity["id"].rsplit("/", 1)[-1],
                    "revision": identity["revision"],
                    "model_sha256": identity["model_sha256"],
                }
                _validate_standalone_identity(model, row)


if __name__ == "__main__":
    unittest.main()
