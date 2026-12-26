from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from step_router.semantic_evaluation.evaluator import EvaluationError, run_evaluation
from step_router.semantic_evaluation.provenance import (
    DERIVED_RECORD_KIND,
    derive_verified_record,
    validate_derived_record,
)


IDENTITY = {
    "model_id": "vllm-sr/Decision-2.0-Kai-0.6B",
    "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764",
    "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983",
    "manifest_sha256": "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e",
}
MATCH_FIELDS = (
    "model_sha256", "prompt_hash", "input_view", "question_profile",
    "difficulty", "confidence", "probabilities", "input_tokens",
)


def linkage(**overrides):
    value = {
        "case_id": "case-1",
        "repeat_index": 0,
        "supplemental_quality_case_id": "case-1",
        "supplemental_quality_repeat_index": 0,
        "matched_fields": list(MATCH_FIELDS),
    }
    value.update(overrides)
    return value


def original_record():
    return {
        "id": "case-1",
        "repeat_index": 0,
        "status": "ok",
        "difficulty": "easy",
        "confidence": 0.8,
        "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
        "model_id": "Decision-2.0-Kai-0.6B",
        "revision": None,
        "model_sha256": IDENTITY["model_sha256"],
        "manifest_sha256": None,
        "runtime_meta": {"model_id": "Decision-2.0-Kai-0.6B", "revision": None, "model_sha256": IDENTITY["model_sha256"]},
        "observed_model_identity": {"model_id": "Decision-2.0-Kai-0.6B", "revision": None, "model_sha256": IDENTITY["model_sha256"], "manifest_sha256": None},
        "identity_validation": {"status": "missing", "missing_fields": ["manifest_sha256", "revision"], "conflicts": {}},
        "prompt_hash": "a" * 64,
        "input_view": "current-user",
        "question_profile": "upstream-canonical",
        "input_tokens": 12,
        "class_order": ["easy", "medium", "hard"],
        "confidence_definition": "choice_margin_normalized",
        "latency_ms": 10.0,
        "server_forward_ms": 9.0,
    }


def supplemental_record(original=None):
    row = copy.deepcopy(original_record() if original is None else original)
    row.update({"revision": IDENTITY["revision"], "manifest_sha256": IDENTITY["manifest_sha256"]})
    return row


def derived_record(original=None, linkage_value=None):
    original = original_record() if original is None else original
    return derive_verified_record(
        original, IDENTITY, IDENTITY,
        linkage=linkage() if linkage_value is None else linkage_value,
        source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
        supplemental_observation=supplemental_record(original),
    )


class ProvenanceTests(unittest.TestCase):
    def test_identity_validation_distinguishes_missing_fields_from_conflicts(self):
        missing = dict(IDENTITY)
        missing.pop("revision")
        with self.assertRaisesRegex(ValueError, "missing_fields=.*revision"):
            derive_verified_record(original_record(), missing, IDENTITY)
        with self.assertRaisesRegex(ValueError, "conflicts=.*revision"):
            derive_verified_record(
                original_record(), {**IDENTITY, "revision": "other-revision"}, IDENTITY,
            )

    def test_version_two_evidence_requires_supplemental_observation(self):
        derived = derived_record()
        derived["supplemental_identity_evidence"].pop("supplemental_observation")
        with self.assertRaisesRegex(ValueError, "supplemental observation"):
            validate_derived_record(derived, IDENTITY)

    def test_rejects_required_linkage_fields_missing_from_evidence(self):
        derived = derived_record()
        derived["supplemental_identity_evidence"]["linkage"] = {}
        with self.assertRaisesRegex(ValueError, "linkage"):
            validate_derived_record(derived, IDENTITY)

    def test_rejects_missing_or_malformed_required_source_hashes(self):
        for hashes in (
            {"raw": "b" * 64, "identity_card": "c" * 64},
            {"raw": "b" * 64, "identity_card": "not-a-sha256", "supplemental": "d" * 64},
            {"raw": "b" * 64, "identity_card": "C" * 64, "supplemental": "d" * 64},
        ):
            with self.subTest(hashes=hashes):
                with self.assertRaisesRegex(ValueError, "source_hashes"):
                    derive_verified_record(original_record(), IDENTITY, IDENTITY, source_hashes=hashes)

    def test_legacy_derived_kai_record_without_embedded_supplement_remains_valid(self):
        legacy = derived_record()
        evidence = legacy["supplemental_identity_evidence"]
        evidence.pop("evidence_version")
        evidence.pop("supplemental_observation")
        self.assertEqual(validate_derived_record(legacy, IDENTITY)["status"], "matched")

    def test_rejects_linkage_case_id_disagreeing_with_original_record(self):
        derived = derived_record()
        derived["supplemental_identity_evidence"]["linkage"]["case_id"] = "other-case"
        with self.assertRaisesRegex(ValueError, "case_id"):
            validate_derived_record(derived, IDENTITY)

    def test_rejects_identity_card_revision_conflicting_with_derived_identity(self):
        derived = derived_record()
        derived["supplemental_identity_evidence"]["identity"]["revision"] = "other-revision"
        with self.assertRaisesRegex(ValueError, "revision"):
            validate_derived_record(derived, IDENTITY)

    def test_derived_record_preserves_original_runtime_fields_and_marks_sources(self):
        original = original_record()
        derived = derived_record(original)
        self.assertEqual(derived["record_kind"], DERIVED_RECORD_KIND)
        self.assertEqual(derived["original_runtime_observation"], original)
        for field in ("revision", "manifest_sha256", "runtime_meta", "observed_model_identity", "identity_validation"):
            self.assertEqual(derived[field], original[field])
        self.assertEqual(derived["supplemental_identity_evidence"]["identity"], IDENTITY)
        self.assertEqual(derived["supplemental_identity_evidence"]["source_hashes"]["identity_card"], "c" * 64)
        self.assertEqual(derived["supplemental_identity_evidence"]["supplemental_observation"], supplemental_record(original))
        self.assertEqual(derived["derived_verified_identity"], IDENTITY)
        self.assertEqual(derived["derived_identity_validation"]["status"], "matched")
        self.assertEqual(validate_derived_record(derived, IDENTITY)["status"], "matched")

    def test_derived_record_rejects_wrong_identity_and_missing_evidence(self):
        original = original_record()
        with self.assertRaisesRegex(ValueError, "identity"):
            derive_verified_record(original, {**IDENTITY, "revision": "wrong"}, IDENTITY)
        derived = derived_record(original)
        derived.pop("supplemental_identity_evidence")
        with self.assertRaisesRegex(ValueError, "supplemental"):
            validate_derived_record(derived, IDENTITY)

    def test_derived_validation_requires_complete_linkage_and_valid_source_hashes(self):
        valid_linkage = linkage()
        hashes = {"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64}
        for field in valid_linkage:
            with self.subTest(missing_linkage=field):
                derived = derived_record()
                derived["supplemental_identity_evidence"]["linkage"].pop(field)
                with self.assertRaisesRegex(ValueError, field):
                    validate_derived_record(derived, IDENTITY)
        for field in hashes:
            for value in (None, "not-a-sha256", "A" * 64):
                with self.subTest(source_hash=field, value=value):
                    derived = derived_record()
                    if value is None:
                        derived["supplemental_identity_evidence"]["source_hashes"].pop(field)
                    else:
                        derived["supplemental_identity_evidence"]["source_hashes"][field] = value
                    with self.assertRaisesRegex(ValueError, field):
                        validate_derived_record(derived, IDENTITY)

    def test_unmarked_record_cannot_use_derived_identity(self):
        record = original_record()
        record["derived_verified_identity"] = IDENTITY
        with self.assertRaisesRegex(ValueError, "record_kind"):
            validate_derived_record(record, IDENTITY)


class FrozenDerivedIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        case = {
            "id": "case-1", "family_id": "f1", "language": "en", "category": "coding",
            "messages": [{"role": "user", "content": "hello"}], "tools": [],
            "difficulty": "easy", "preferred_model": "step-3.7-flash",
            "acceptable_models": ["step-3.7-flash"], "requires_history": False,
            "active_tool_loop": False, "label_confidence": "high", "rationale": "test",
            "source": "unit-test", "split": "test", "tags": [], "explicit_model": None,
        }
        self.dataset = self.root / "cases.json"
        self.dataset.write_text(json.dumps({
            "schema_version": 1, "dataset_version": "test-v1", "source": "unit-test", "seed": 1, "cases": [case],
        }), encoding="utf-8")
        question = {
            "type": "choice", "instructions": "How difficult is this request to answer well?",
            "criteria": {
                "easy": "straightforward retrieval, rewriting or formatting",
                "medium": "several steps of reasoning or a moderate amount of code or analysis",
                "hard": "advanced multi-step reasoning or specialized expertise",
            },
        }
        import hashlib
        prompt_hash = hashlib.sha256(json.dumps({
            "state": "hello", "questions": {"complexity": question}, "options": {"return_meta": True},
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        policy = {
            "policy_revision": "test-policy", "selection_split": "development",
            "dataset": {"version": "test-v1", "sha256": hashlib.sha256(self.dataset.read_bytes()).hexdigest()},
            "model": {"id": IDENTITY["model_id"], **{key: value for key, value in IDENTITY.items() if key != "model_id"}},
            "decision": {
                "question_profile": "upstream-canonical", "input_view": "current-user",
                "instructions": question["instructions"], "criteria": question["criteria"],
                "class_order": ["easy", "medium", "hard"], "confidence_definition": "choice_margin_normalized",
                "prompt_sha256": hashlib.sha256(json.dumps({"question": question}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
            },
            "strategies": {"R3": {"mapping": {"easy": "step-3.7-flash", "medium": "step-5", "hard": "step-5"}}},
        }
        self.policy = self.root / "policy.json"
        self.policy.write_text(json.dumps(policy), encoding="utf-8")
        self.record = original_record()
        self.record["prompt_hash"] = prompt_hash

    def write_decisions(self, record):
        path = self.root / "decisions.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def test_frozen_evaluator_accepts_marked_derivative_without_rewriting_original(self):
        derived = derived_record(self.record)
        result = run_evaluation(
            self.dataset, self.root / "out", strategies=["R3"], decisions_path=self.write_decisions(derived),
            policy_path=self.policy, dry_run=True,
        )
        self.assertEqual(result["policy"]["validation"], "verified")
        self.assertEqual(result["status_counts"]["R3"]["ok"], 1)

    def test_frozen_evaluator_rejects_malformed_supplemental_evidence(self):
        def make_derived():
            return derived_record(self.record)

        def wrong_model_hash(derived):
            for observation in (
                derived, derived["original_runtime_observation"],
                derived["supplemental_identity_evidence"]["supplemental_observation"],
            ):
                observation["model_sha256"] = "0" * 64

        def wrong_original_revision(derived):
            derived["revision"] = "other-revision"
            derived["original_runtime_observation"]["revision"] = "other-revision"

        def missing_probabilities(derived):
            for observation in (
                derived, derived["original_runtime_observation"],
                derived["supplemental_identity_evidence"]["supplemental_observation"],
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
                derived = make_derived()
                mutate(derived)
                with self.assertRaisesRegex(EvaluationError, field):
                    run_evaluation(
                        self.dataset, self.root / "out", strategies=["R3"],
                        decisions_path=self.write_decisions(derived), policy_path=self.policy, dry_run=True,
                    )

    def test_frozen_evaluator_rejects_original_manifest_conflict(self):
        derived = derived_record(self.record)
        derived["manifest_sha256"] = "0" * 64
        derived["original_runtime_observation"]["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(EvaluationError, "manifest_sha256"):
            run_evaluation(
                self.dataset, self.root / "out", strategies=["R3"],
                decisions_path=self.write_decisions(derived), policy_path=self.policy, dry_run=True,
            )

    def test_frozen_evaluator_rejects_supplemental_manifest_conflict(self):
        derived = derived_record(self.record)
        derived["supplemental_identity_evidence"]["supplemental_observation"]["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(EvaluationError, "manifest_sha256"):
            run_evaluation(
                self.dataset, self.root / "out", strategies=["R3"],
                decisions_path=self.write_decisions(derived), policy_path=self.policy, dry_run=True,
            )

    def test_frozen_evaluator_rejects_missing_derived_and_evidence_manifest(self):
        derived = derived_record(self.record)
        derived["derived_verified_identity"].pop("manifest_sha256")
        derived["supplemental_identity_evidence"]["identity"].pop("manifest_sha256")
        with self.assertRaisesRegex(EvaluationError, "manifest_sha256"):
            run_evaluation(
                self.dataset, self.root / "out", strategies=["R3"],
                decisions_path=self.write_decisions(derived), policy_path=self.policy, dry_run=True,
            )

    def test_frozen_evaluator_rejects_supplemental_nested_manifest_conflict(self):
        derived = derived_record(self.record)
        supplemental = derived["supplemental_identity_evidence"]["supplemental_observation"]
        supplemental["observed_model_identity"]["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(EvaluationError, "manifest_sha256"):
            run_evaluation(
                self.dataset, self.root / "out", strategies=["R3"],
                decisions_path=self.write_decisions(derived), policy_path=self.policy, dry_run=True,
            )

    def test_frozen_evaluator_rejects_unmarked_missing_revision(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            run_evaluation(
                self.dataset, self.root / "out", strategies=["R3"], decisions_path=self.write_decisions(self.record),
                policy_path=self.policy, dry_run=True,
            )


if __name__ == "__main__":
    unittest.main()
