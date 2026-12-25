from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_kai_semantic_decisions as kai
from scripts.capture_native_semantic_routing import canonical_hash
from step_router.semantic_evaluation import EvaluationError, run_evaluation


MODEL_ID = "vllm-sr/Decision-2.0-Kai-0.6B"
MODEL_REVISION = "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764"
MODEL_SHA256 = "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983"
MANIFEST_SHA256 = "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e"
FLASH = "step-3.7-flash"
STEP = "step-5"


def case():
    return {
        "id": "case-1",
        "family_id": "family-1",
        "language": "en",
        "category": "coding",
        "messages": [{"role": "user", "content": "Synthetic integration case"}],
        "tools": [],
        "difficulty": "easy",
        "preferred_model": FLASH,
        "acceptable_models": [FLASH],
        "requires_history": False,
        "active_tool_loop": False,
        "label_confidence": "high",
        "rationale": "Synthetic integration fixture.",
        "source": "unit-test",
        "split": "test",
        "tags": [],
        "explicit_model": None,
    }


def write_inputs(root: Path) -> tuple[Path, Path, Path]:
    row = case()
    dataset_path = root / "cases.json"
    dataset_path.write_text(json.dumps({
        "schema_version": 1,
        "dataset_version": "frozen-identity-integration-v1",
        "source": "synthetic",
        "seed": 17,
        "cases": [row],
    }), encoding="utf-8")
    question = kai.complexity_question("upstream-canonical")
    policy = {
        "schema_version": 1,
        "policy_revision": "integration-v1",
        "selection_split": "development",
        "dataset": {
            "version": "frozen-identity-integration-v1",
            "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        },
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "model_sha256": MODEL_SHA256,
            "manifest_sha256": MANIFEST_SHA256,
        },
        "decision": {
            "question_profile": "upstream-canonical",
            "input_view": "current-user",
            "instructions": question["instructions"],
            "criteria": question["criteria"],
            "prompt_sha256": canonical_hash({"question": question}),
        },
        "strategies": {
            "R0": {"kind": "fixed", "model": STEP},
            "R1": {"kind": "fixed", "model": FLASH},
            "R2": {"kind": "native_rule_observation", "approximation": False},
            "R3": {
                "kind": "semantic_mapping",
                "mapping": {"easy": FLASH, "medium": STEP, "hard": STEP},
                "fallback": STEP,
            },
            "R4": {
                "kind": "offline_hybrid_composition",
                "mode": "protect_only",
                "confidence_threshold": 0.5,
                "threshold_used": False,
                "protected_fields": ["explicit_model", "requires_history", "active_tool_loop"],
            },
        },
    }
    policy_path = root / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    decisions_path = root / "decisions.jsonl"
    return dataset_path, policy_path, decisions_path


def runner_record(case_row):
    payload = {
        "model": MODEL_ID,
        "answers": {"complexity": {
            "type": "choice",
            "choice": "easy",
            "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
        }},
        "usage": {"input_tokens": 12},
        "meta": {
            "model_id": "Decision-2.0-Kai-0.6B",
            "revision": MODEL_REVISION,
            "model_sha256": MODEL_SHA256,
            "manifest_sha256": MANIFEST_SHA256,
        },
    }
    with patch.object(kai, "post_systemone", return_value=(200, payload, {})):
        record = kai.infer_one_http(
            case_row["id"], case_row, "http://mock.invalid", "current-user",
            question_profile="upstream-canonical",
        )
    record["repeat_index"] = 0
    kai.validate_identity(record, {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
    })
    return record


def write_decisions(path: Path, record) -> None:
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


class FrozenIdentityIntegrationTests(unittest.TestCase):
    def test_new_runner_output_passes_frozen_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            write_decisions(decisions, runner_record(case()))
            result = run_evaluation(
                dataset, root / "out", split="test", strategies=["R3"],
                decisions_path=decisions, policy_path=policy, dry_run=True,
            )
            self.assertEqual(result["policy"]["validation"], "verified")
            self.assertEqual(result["status_counts"]["R3"]["ok"], 1)

    def test_historical_record_without_nested_identity_remains_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            for field in (
                "expected_model_identity", "observed_model_identity", "identity_validation",
                "runtime_meta", "manifest_sha256",
            ):
                record.pop(field, None)
            write_decisions(decisions, record)
            result = run_evaluation(
                dataset, root / "out", split="test", strategies=["R3"],
                decisions_path=decisions, policy_path=policy, dry_run=True,
            )
            self.assertEqual(result["policy"]["validation"], "verified")

    def test_top_level_manifest_hash_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["manifest_sha256"] = "f" * 64
            write_decisions(decisions, record)
            with self.assertRaisesRegex(EvaluationError, "manifest_sha256"):
                run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )

    def test_observed_identity_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["observed_model_identity"]["model_sha256"] = "f" * 64
            write_decisions(decisions, record)
            with self.assertRaisesRegex(EvaluationError, "model_sha256"):
                run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )

    def test_runtime_meta_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["runtime_meta"]["revision"] = "other-revision"
            write_decisions(decisions, record)
            with self.assertRaisesRegex(EvaluationError, "revision"):
                run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )

    def test_expected_identity_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["expected_model_identity"]["model_id"] = "other/model"
            write_decisions(decisions, record)
            with self.assertRaisesRegex(EvaluationError, "model_id"):
                run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )

    def test_identity_validation_conflict_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["identity_validation"] = {
                "status": "conflict",
                "missing_fields": [],
                "conflicts": {"revision": {"expected": MODEL_REVISION, "observed": "other"}},
            }
            write_decisions(decisions, record)
            with self.assertRaisesRegex(EvaluationError, "identity"):
                run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )

    def test_model_id_sources_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["model_id_sources"] = {"payload": "other/model", "meta": MODEL_ID}
            write_decisions(decisions, record)
            with self.assertRaisesRegex(EvaluationError, "model_id_sources"):
                run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )

    def test_missing_nested_revision_does_not_conflict_with_verified_top_level(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, policy, decisions = write_inputs(root)
            record = runner_record(case())
            record["runtime_meta"]["revision"] = None
            record["observed_model_identity"]["revision"] = None
            write_decisions(decisions, record)
            result = run_evaluation(
                dataset, root / "out", split="test", strategies=["R3"],
                decisions_path=decisions, policy_path=policy, dry_run=True,
            )
            self.assertEqual(result["policy"]["validation"], "verified")


if __name__ == "__main__":
    unittest.main()
