from __future__ import annotations

import copy
import unittest

from scripts import derive_verified_kai_records as derive


IDENTITY_CARD = {
    "id": "Decision-2.0-Kai-0.6B",
    "repo": "vllm-sr/Decision-2.0-Kai-0.6B",
    "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764",
    "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983",
    "manifest_sha256": "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e",
}
EXPECTED = {
    "model_id": IDENTITY_CARD["repo"],
    "revision": IDENTITY_CARD["revision"],
    "model_sha256": IDENTITY_CARD["model_sha256"],
    "manifest_sha256": IDENTITY_CARD["manifest_sha256"],
}


def record(case_id="case-1", repeat_index=0, **overrides):
    row = {
        "id": case_id,
        "repeat_index": repeat_index,
        "status": "ok",
        "difficulty": "easy",
        "confidence": 0.8,
        "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
        "model_id": "Decision-2.0-Kai-0.6B",
        "revision": None,
        "model_sha256": EXPECTED["model_sha256"],
        "manifest_sha256": None,
        "prompt_hash": "a" * 64,
        "input_view": "current-user",
        "question_profile": "upstream-canonical",
        "input_tokens": 12,
        "latency_ms": 10.0 + repeat_index,
    }
    row.update(overrides)
    return row


def supplemental_record(**overrides):
    return record(revision=EXPECTED["revision"], manifest_sha256=EXPECTED["manifest_sha256"], **overrides)


class DeriveVerifiedKaiRecordsTests(unittest.TestCase):
    def test_rejects_supplemental_error_status(self):
        with self.assertRaisesRegex(ValueError, "status"):
            derive.build_derived_records(
                [record()], IDENTITY_CARD, [supplemental_record(status="error")],
                source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
            )

    def test_rejects_supplemental_model_id_conflicting_with_fixed_identity(self):
        with self.assertRaisesRegex(ValueError, "model_id"):
            derive.build_derived_records(
                [record()], IDENTITY_CARD, [supplemental_record(model_id="other/model")],
                source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
            )

    def test_rejects_matching_but_incorrect_raw_and_supplemental_model_sha256(self):
        with self.assertRaisesRegex(ValueError, "model_sha256"):
            derive.build_derived_records(
                [record(model_sha256="0" * 64)], IDENTITY_CARD,
                [supplemental_record(model_sha256="0" * 64)],
                source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
            )

    def test_rejects_explicit_original_revision_conflict(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            derive.build_derived_records(
                [record(revision="other-revision")], IDENTITY_CARD, [supplemental_record()],
                source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
            )

    def test_rejects_probabilities_missing_from_both_observations(self):
        original = record()
        supplement = supplemental_record()
        original.pop("probabilities")
        supplement.pop("probabilities")
        with self.assertRaisesRegex(ValueError, "probabilities"):
            derive.build_derived_records(
                [original], IDENTITY_CARD, [supplement],
                source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
            )

    def test_rejects_malformed_source_hashes(self):
        for value in ("b" * 63, "B" * 64, 7):
            with self.subTest(value=value):
                hashes = {"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": value}
                with self.assertRaisesRegex(ValueError, "source_hashes"):
                    derive.build_derived_records(
                        [record()], IDENTITY_CARD, [supplemental_record()], source_hashes=hashes,
                    )

    def test_builds_marked_derivatives_and_enforces_repeat_zero_linkage(self):
        raw = [record(repeat_index=index) for index in range(3)]
        supplemental = [supplemental_record()]
        rows, metadata = derive.build_derived_records(
            raw,
            IDENTITY_CARD,
            supplemental,
            source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["record_kind"] == "derived_verified_record" for row in rows))
        self.assertTrue(all(row["revision"] is None and row["manifest_sha256"] is None for row in rows))
        self.assertEqual(rows[0]["derived_verified_identity"], EXPECTED)
        self.assertTrue(metadata["quality_predictions_match_original_repeat_zero"])
        self.assertTrue(metadata["original_performance_preserved"])
        self.assertEqual(metadata["source_hashes"]["supplemental"], "d" * 64)

    def test_nonzero_repeat_linkage_only_claims_cross_repeat_fields(self):
        rows, _ = derive.build_derived_records(
            [record(repeat_index=0), record(repeat_index=1)], IDENTITY_CARD,
            [supplemental_record()],
            source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
        )
        self.assertEqual(
            set(rows[1]["supplemental_identity_evidence"]["linkage"]["matched_fields"]),
            {"model_sha256", "prompt_hash", "input_view", "question_profile"},
        )

    def test_rejects_prompt_prediction_and_input_identity_mismatches(self):
        for field, value in (
            ("prompt_hash", "f" * 64),
            ("difficulty", "hard"),
            ("confidence", 0.1),
            ("probabilities", {"easy": 0.1, "medium": 0.2, "hard": 0.7}),
            ("input_view", "request-json"),
            ("question_profile", "custom"),
            ("input_tokens", 99),
        ):
            with self.subTest(field=field):
                supplemental = [supplemental_record(**{field: value})]
                with self.assertRaisesRegex(ValueError, field):
                    derive.build_derived_records(
                        [record()], IDENTITY_CARD, supplemental,
                        source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
                    )

    def test_rejects_duplicate_missing_and_cross_repeat_identity_pollution(self):
        hashes = {"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            derive.build_derived_records([record(), record()], IDENTITY_CARD, [supplemental_record()], source_hashes=hashes)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            derive.build_derived_records([record()], IDENTITY_CARD, [supplemental_record(), supplemental_record()], source_hashes=hashes)
        with self.assertRaisesRegex(ValueError, "missing"):
            derive.build_derived_records([record()], IDENTITY_CARD, [], source_hashes=hashes)
        with self.assertRaisesRegex(ValueError, "prompt_hash"):
            derive.build_derived_records(
                [record(repeat_index=0), record(repeat_index=1, prompt_hash="f" * 64)],
                IDENTITY_CARD, [supplemental_record()], source_hashes=hashes,
            )

    def test_rejects_required_fields_missing_from_both_observations(self):
        for field in (
            "status", "model_id", "model_sha256", "prompt_hash", "input_view", "question_profile",
            "difficulty", "confidence", "probabilities", "input_tokens",
        ):
            with self.subTest(field=field):
                raw = record()
                supplemental = supplemental_record()
                raw.pop(field)
                supplemental.pop(field)
                with self.assertRaisesRegex(ValueError, field):
                    derive.build_derived_records(
                        [raw], IDENTITY_CARD, [supplemental],
                        source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
                    )

    def test_rejects_wrong_identity_card(self):
        card = {**IDENTITY_CARD, "model_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "identity"):
            derive.build_derived_records(
                [record()], card, [supplemental_record()],
                source_hashes={"raw": "b" * 64, "identity_card": "c" * 64, "supplemental": "d" * 64},
            )


if __name__ == "__main__":
    unittest.main()
