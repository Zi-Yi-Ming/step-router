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


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "vllm-sr/Decision-2.0-Kai-0.6B"
MODEL_REVISION = "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764"
MODEL_SHA256 = "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983"
MANIFEST_SHA256 = "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e"
KAI_IDENTITY = {
    "id": MODEL_ID,
    "revision": MODEL_REVISION,
    "model_sha256": MODEL_SHA256,
    "manifest_sha256": MANIFEST_SHA256,
}
NO_MANIFEST_IDENTITIES = {
    "vela": {
        "id": "vllm-sr/Vela-2.0-0.3B",
        "revision": "a3209a50dc3ebd7e3b7520440d8fba666000f4c4",
        "model_sha256": "7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4",
    },
    "pico": {
        "id": "vllm-sr/vela3.1-pico-150m",
        "revision": "dad77ad7a83c884b3e608a58c13cf25beba00803",
        "model_sha256": "d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268",
    },
}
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


def write_inputs(root: Path, identity=None) -> tuple[Path, Path, Path]:
    identity = dict(KAI_IDENTITY if identity is None else identity)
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
        "model": identity,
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


def runner_record(case_row, identity=None, difficulty="easy"):
    identity = dict(KAI_IDENTITY if identity is None else identity)
    meta = {
        "model_id": identity["id"].rsplit("/", 1)[-1],
        "revision": identity["revision"],
        "model_sha256": identity["model_sha256"],
    }
    if "manifest_sha256" in identity:
        meta["manifest_sha256"] = identity["manifest_sha256"]
    payload = {
        "model": identity["id"],
        "answers": {"complexity": {
            "type": "choice",
            "choice": difficulty,
            "probabilities": {
                "easy": 0.8 if difficulty == "easy" else 0.1,
                "medium": 0.8 if difficulty == "medium" else 0.1,
                "hard": 0.8 if difficulty == "hard" else 0.1,
            },
        }},
        "usage": {"input_tokens": 12},
        "meta": meta,
    }
    with patch.object(kai, "post_systemone", return_value=(200, payload, {})):
        record = kai.infer_one_http(
            case_row["id"], case_row, "http://mock.invalid", "current-user",
            question_profile="upstream-canonical",
        )
    record["repeat_index"] = 0
    expected = {"model_id": identity["id"], **{key: value for key, value in identity.items() if key != "id"}}
    kai.validate_identity(record, expected)
    return record


def write_decisions(path: Path, record) -> None:
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


class FrozenIdentityIntegrationTests(unittest.TestCase):
    def test_vela_and_pico_runner_outputs_pass_frozen_policies_without_manifests(self):
        for profile, identity in NO_MANIFEST_IDENTITIES.items():
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                dataset, policy, decisions = write_inputs(root, identity)
                frozen_policy = json.loads(
                    (ROOT / f"config/semantic-routing-{profile}-policy.json").read_text(encoding="utf-8")
                )
                frozen_policy["dataset"].update({
                    "version": "frozen-identity-integration-v1",
                    "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                })
                policy.write_text(json.dumps(frozen_policy), encoding="utf-8")
                record = runner_record(case(), identity)
                self.assertIsNone(record["manifest_sha256"])
                self.assertNotIn("manifest_sha256", record["runtime_meta"])
                write_decisions(decisions, record)
                result = run_evaluation(
                    dataset, root / "out", split="test", strategies=["R3"],
                    decisions_path=decisions, policy_path=policy, dry_run=True,
                )
                self.assertEqual(result["policy"]["validation"], "verified")
                self.assertEqual(result["status_counts"]["R3"]["ok"], 1)

    def test_unchanged_kai_fixture_and_policy_accept_runner_records(self):
        fixture_dir = ROOT / "tests/fixtures/semantic_routing"
        cases = json.loads((fixture_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
        predictions = json.loads(
            (fixture_dir / "heldout_decisions.json").read_text(encoding="utf-8")
        )["records"]
        difficulties = {row["case_id"]: row["kai_predicted_difficulty"] for row in predictions}
        records = [
            runner_record(row, difficulty=difficulties[row["id"]])
            for row in cases if row["split"] == "test"
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            decisions = root / "kai-decisions.jsonl"
            decisions.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
            )
            result = run_evaluation(
                fixture_dir / "cases.json", root / "out", split="test", strategies=["R3"],
                decisions_path=decisions,
                policy_path=ROOT / "config/semantic-routing-policy.json", dry_run=True,
            )
            self.assertEqual(result["policy"]["validation"], "verified")
            self.assertEqual(result["status_counts"]["R3"]["ok"], 80)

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
