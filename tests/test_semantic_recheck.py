from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from scripts import export_heldout_decisions as exporter
except ImportError:
    exporter = None
try:
    from step_router.semantic_evaluation import recheck
except ImportError:
    recheck = None


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/semantic_routing/heldout_decisions.json"
FLASH = "step-3.7-flash"
STEP = "step-5"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def tiny_cases():
    specs = [
        ("a", "f1", "easy", FLASH, [FLASH], None),
        ("b", "f1", "hard", STEP, [STEP], None),
        ("c", "f2", "medium", STEP, [STEP, FLASH], None),
        ("d", "f3", "hard", STEP, [STEP], STEP),
    ]
    return [
        {
            "id": case_id,
            "family_id": family,
            "language": "en",
            "category": "coding",
            "messages": [{"role": "user", "content": f"private prompt {case_id}"}],
            "tools": [],
            "difficulty": difficulty,
            "preferred_model": preferred,
            "acceptable_models": acceptable,
            "requires_history": False,
            "active_tool_loop": False,
            "label_confidence": "high",
            "rationale": "private rationale",
            "source": "unit-test",
            "split": "test",
            "tags": [],
            "explicit_model": explicit,
        }
        for case_id, family, difficulty, preferred, acceptable, explicit in specs
    ]


def make_export_inputs(root: Path):
    cases = tiny_cases()
    dataset = {
        "schema_version": 1,
        "dataset_version": "tiny-v1",
        "source": "unit-test",
        "seed": 17,
        "cases": cases,
    }
    write_json(root / "tests/fixtures/semantic_routing/cases.json", dataset)
    model = {"id": "tiny-model", "revision": "tiny-revision", "model_sha256": "1" * 64}
    policy = {
        "policy_revision": "tiny-policy",
        "dataset": {"version": "tiny-v1"},
        "model": model,
        "strategies": {
            "R3": {"mapping": {"easy": FLASH, "medium": STEP, "hard": STEP}},
            "R4": {
                "mode": "protect_only",
                "protected_fields": ["explicit_model", "requires_history", "active_tool_loop"],
            },
        },
    }
    write_json(root / "config/semantic-routing-policy.json", policy)
    r2_models = [FLASH, STEP, FLASH, STEP]
    r3_models = [FLASH, STEP, STEP, FLASH]
    r4_models = [FLASH, STEP, STEP, STEP]
    native_models = [FLASH, STEP, FLASH, STEP]
    difficulties = ["easy", "hard", "medium", "easy"]
    reasons = ["semantic_difficulty_mapping"] * 3 + ["protected_explicit_model"]
    write_jsonl(root / "results/semantic-evaluation-20261225-baseline/native/r2-test.jsonl", [
        {"id": case["id"], "status": "ok", "selected_model": model_name,
         "selected_decision": "private-decision", "repeat_index": 0, "prompt": "private"}
        for case, model_name in zip(cases, r2_models)
    ])
    predictions = []
    for strategy, models in (("R0", [STEP] * 4), ("R1", [FLASH] * 4),
                             ("R2", r2_models), ("R3", r3_models), ("R4", r4_models)):
        for index, (case, model_name) in enumerate(zip(cases, models)):
            predictions.append({
                "case": {"id": case["id"]}, "strategy": strategy, "status": "ok",
                "selected_model": model_name, "semantic_difficulty": difficulties[index],
                "decision": {"difficulty": difficulties[index], "prompt": "private"},
                "reason": reasons[index],
            })
    write_jsonl(root / "results/semantic-evaluation-20261225-final/predictions.jsonl", predictions)
    write_jsonl(root / "results/semantic-evaluation-20261225-final/semantic-native-test-run1/r2-native.jsonl", [
        {"id": case["id"], "status": "ok", "selected_model": model_name,
         "selected_decision": "native-private-decision", "repeat_index": 0, "headers": {"private": "x"}}
        for case, model_name in zip(cases, native_models)
    ])
    write_jsonl(root / "results/semantic-evaluation-20261225-final/kai-test/decisions.jsonl", [
        {"id": case["id"], "status": "ok", "difficulty": difficulty, "repeat_index": 0,
         "model_id": model["id"], "revision": model["revision"], "model_sha256": model["model_sha256"],
         "probabilities": {"private": "x"}, "prompt_hash": "private"}
        for case, difficulty in zip(cases, difficulties)
    ])
    paths = {
        "dataset": "tests/fixtures/semantic_routing/cases.json",
        "r2": "results/semantic-evaluation-20261225-baseline/native/r2-test.jsonl",
        "predictions": "results/semantic-evaluation-20261225-final/predictions.jsonl",
        "native": "results/semantic-evaluation-20261225-final/semantic-native-test-run1/r2-native.jsonl",
        "kai": "results/semantic-evaluation-20261225-final/kai-test/decisions.jsonl",
    }
    hashes = {name: sha256(root / path) for name, path in paths.items()}
    expected_policy = {
        "revision": "tiny-policy",
        "sha256": sha256(root / "config/semantic-routing-policy.json"),
        "model": model,
        "dataset_version": "tiny-v1",
    }
    return hashes, expected_policy


def export_tiny(root: Path):
    hashes, policy = make_export_inputs(root)
    output = root / "tests/fixtures/semantic_routing/heldout_decisions.json"
    exporter.export_fixture(root, output, expected_hashes=hashes, expected_policy=policy)
    return output, hashes, policy


def report_for_tiny(root: Path):
    fixture, hashes, policy = export_tiny(root)
    return recheck.build_report(
        root / "tests/fixtures/semantic_routing/cases.json",
        fixture,
        resamples=9,
        expected_fixture_sha256=sha256(fixture),
        expected_sources=hashes,
        expected_policy=policy,
        expected_case_count=4,
    )


class SemanticRecheckTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(exporter, "exporter is not implemented")
        self.assertIsNotNone(recheck, "recheck is not implemented")

    def test_deterministic_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, _, _ = export_tiny(root)
            first = output.read_bytes()
            export_tiny(root)
            self.assertEqual(output.read_bytes(), first)
            self.assertNotIn(b"\r\n", first)
            self.assertEqual(len(json.loads(first)["records"]), 4)

    def test_fixture_forbidden_field_absence(self):
        self.assertTrue(FIXTURE.exists(), "heldout fixture has not been generated")
        value = json.loads(FIXTURE.read_text(encoding="utf-8"))
        forbidden = {
            "messages", "prompt", "prompts", "labels", "label", "acceptable_models",
            "preferred_model", "response", "responses", "reasoning", "rationale",
            "headers", "api_key", "authorization", "probabilities", "raw_logs",
        }

        def visit(node):
            if isinstance(node, dict):
                for key, child in node.items():
                    self.assertNotIn(key.lower(), forbidden)
                    visit(child)
            elif isinstance(node, list):
                for child in node:
                    visit(child)
            elif isinstance(node, str):
                self.assertNotIn(":\\", node)
                self.assertNotIn(":/", node)

        visit(value)
        self.assertEqual(value["record_kind"], "predictions_not_ground_truth")
        self.assertEqual(len(value["records"]), 80)

    def test_export_rejects_hash_missing_duplicate_unknown_and_inconsistent_routes(self):
        def duplicate(root):
            path = root / "results/semantic-evaluation-20261225-baseline/native/r2-test.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            write_jsonl(path, rows + [rows[0]])

        def missing(root):
            path = root / "results/semantic-evaluation-20261225-final/kai-test/decisions.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            write_jsonl(path, rows[:-1])

        def unknown(root):
            path = root / "results/semantic-evaluation-20261225-final/semantic-native-test-run1/r2-native.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            rows[0]["id"] = "unknown"
            write_jsonl(path, rows)

        def inconsistent(root):
            path = root / "results/semantic-evaluation-20261225-final/predictions.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            next(row for row in rows if row["strategy"] == "R3")["selected_model"] = STEP
            write_jsonl(path, rows)

        for mutation in (duplicate, missing, unknown, inconsistent):
            with self.subTest(mutation=mutation.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                hashes, policy = make_export_inputs(root)
                mutation(root)
                hashes = {
                    "dataset": "tests/fixtures/semantic_routing/cases.json",
                    "r2": "results/semantic-evaluation-20261225-baseline/native/r2-test.jsonl",
                    "predictions": "results/semantic-evaluation-20261225-final/predictions.jsonl",
                    "native": "results/semantic-evaluation-20261225-final/semantic-native-test-run1/r2-native.jsonl",
                    "kai": "results/semantic-evaluation-20261225-final/kai-test/decisions.jsonl",
                }
                hashes = {name: sha256(root / path) for name, path in hashes.items()}
                with self.assertRaises(exporter.ExportError):
                    exporter.export_fixture(
                        root, root / "out.json", expected_hashes=hashes, expected_policy=policy,
                    )

    def test_export_rejects_source_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hashes, policy = make_export_inputs(root)
            hashes["r2"] = "0" * 64
            with self.assertRaises(exporter.ExportError):
                exporter.export_fixture(root, root / "out.json", expected_hashes=hashes, expected_policy=policy)

    def test_overall_and_automatic_only_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            report = report_for_tiny(Path(directory))
        overall = report["overall"]["strategies"]
        automatic = report["automatic_only"]["strategies"]
        self.assertEqual(report["overall"]["case_count"], 4)
        self.assertEqual(report["automatic_only"]["case_count"], 3)
        self.assertEqual(overall["R0"]["preferred_agreement"]["numerator"], 3)
        self.assertEqual(overall["R0"]["acceptable_rate"]["numerator"], 3)
        self.assertEqual(overall["R1"]["unsafe_downgrade_rate"]["numerator"], 2)
        self.assertEqual(overall["R2"]["flash_rate"]["numerator"], 2)
        self.assertEqual(overall["R3"]["over_routing_rate"]["numerator"], 0)
        self.assertEqual(overall["R4"]["preferred_agreement"]["numerator"], 4)
        self.assertEqual(overall["Native"]["both_acceptable_selection"]["flash"]["numerator"], 1)
        self.assertEqual(automatic["R0"]["preferred_agreement"]["denominator"], 3)
        self.assertEqual(automatic["R4"]["acceptable_rate"]["numerator"], 3)

    def test_confusion_matrix_and_macro_f1(self):
        with tempfile.TemporaryDirectory() as directory:
            difficulty = report_for_tiny(Path(directory))["r3_difficulty"]
        self.assertEqual(difficulty["confusion_matrix"]["easy"], {"easy": 1, "medium": 0, "hard": 0})
        self.assertEqual(difficulty["confusion_matrix"]["hard"], {"easy": 1, "medium": 0, "hard": 1})
        self.assertEqual(difficulty["predicted_distribution"], {"easy": 2, "medium": 1, "hard": 1})
        self.assertEqual(difficulty["accuracy"], 0.75)
        self.assertAlmostEqual(difficulty["macro_f1"], 7 / 9)
        self.assertEqual(difficulty["per_class"]["easy"]["support"], 1)

    def test_bootstrap_shared_indices_and_family_multiplicity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, hashes, policy = export_tiny(root)
            with mock.patch.object(
                recheck.bootstrap, "bootstrap_metric", wraps=recheck.bootstrap.bootstrap_metric,
            ) as wrapped:
                report = recheck.build_report(
                    root / "tests/fixtures/semantic_routing/cases.json", fixture, resamples=7,
                    expected_fixture_sha256=sha256(fixture), expected_sources=hashes,
                    expected_policy=policy, expected_case_count=4,
                )
            self.assertGreater(wrapped.call_count, 1)
            sequences = [call.kwargs["weights_sequence"] for call in wrapped.call_args_list]
            midpoint = wrapped.call_count // 2
            self.assertTrue(all(sequence is sequences[0] for sequence in sequences[:midpoint]))
            self.assertTrue(all(sequence is sequences[midpoint] for sequence in sequences[midpoint:]))
            self.assertEqual(len(sequences[0]), 7)
            self.assertIn("step5_rate", report["family_bootstrap"]["overall"]["metadata"]["metrics"])
            self.assertTrue(
                report["family_bootstrap"]["overall"]["metadata"][
                    "shared_resampling_indices_across_strategies_and_metrics"
                ]
            )
            first_key = next(iter(report["family_bootstrap"]["overall"]["results"]))
            self.assertEqual(report["family_bootstrap"]["overall"]["results"][first_key]["family_count"], 3)
            weighted = recheck.bootstrap.weighted_rate(
                tiny_cases(),
                {(strategy, case["id"]): {"selected_model": model, "status": "ok"}
                 for strategy, models in {
                     "R2": [FLASH, STEP, FLASH, STEP], "R3": [FLASH, STEP, STEP, FLASH],
                 }.items() for case, model in zip(tiny_cases(), models)},
                "R2", "preferred_agreement", recheck.bootstrap.Counter({"f1": 2, "f2": 1, "f3": 0}),
            )
            self.assertEqual(weighted, 4 / 5)

    def test_lambda_tie_at_five(self):
        cases = []
        by = {}
        for index in range(30):
            acceptable = [FLASH] if index < 26 else [STEP]
            case = {"id": str(index), "family_id": f"f{index}", "difficulty": "easy",
                    "preferred_model": acceptable[0], "acceptable_models": acceptable}
            cases.append(case)
            by[("R2", str(index))] = {"selected_model": STEP}
            by[("Native", str(index))] = {
                "selected_model": STEP if index < 6 else FLASH,
            }
            for strategy in ("R0", "R1", "R3", "R4"):
                by[(strategy, str(index))] = {
                    "selected_model": STEP if index < 26 else FLASH,
                }
        result = recheck.compute_lambda_sensitivity(cases, by)
        at_five = next(row for row in result["results"] if row["lambda"] == 5)
        self.assertEqual(at_five["losses"]["R2"], 26)
        self.assertEqual(at_five["losses"]["Native"], 26)
        self.assertEqual(at_five["best_strategies"], ["Native", "R2"])
        self.assertEqual(at_five["ranks"]["R0"], 3)
        self.assertEqual(at_five["ranks"]["R1"], 3)
        self.assertEqual(result["counts"]["R2"]["loss_formula"], "26")

    def test_r3_native_agreement(self):
        with tempfile.TemporaryDirectory() as directory:
            report = report_for_tiny(Path(directory))
        self.assertEqual(report["r3_native_agreement"]["overall"]["exact_agreement"], 2)
        self.assertEqual(report["r3_native_agreement"]["automatic_only"]["exact_agreement"], 2)
        self.assertIn("not classification accuracy", report["r3_native_agreement"]["interpretation"])

    def test_recheck_rejects_fixture_dataset_source_and_policy_hash_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, hashes, policy = export_tiny(root)
            dataset_path = root / "tests/fixtures/semantic_routing/cases.json"
            kwargs = {
                "resamples": 2, "expected_fixture_sha256": sha256(fixture),
                "expected_sources": hashes, "expected_policy": policy, "expected_case_count": 4,
            }
            with self.assertRaises(recheck.RecheckError):
                recheck.build_report(dataset_path, fixture, **{**kwargs, "expected_fixture_sha256": "0" * 64})
            value = json.loads(fixture.read_text(encoding="utf-8"))
            value["sources"]["r2"]["sha256"] = "0" * 64
            write_json(fixture, value)
            kwargs["expected_fixture_sha256"] = sha256(fixture)
            with self.assertRaises(recheck.RecheckError):
                recheck.build_report(dataset_path, fixture, **kwargs)
            value = json.loads(fixture.read_text(encoding="utf-8"))
            value["sources"]["r2"]["sha256"] = hashes["r2"]
            value["policy"]["revision"] = "tampered"
            write_json(fixture, value)
            kwargs["expected_fixture_sha256"] = sha256(fixture)
            with self.assertRaises(recheck.RecheckError):
                recheck.build_report(dataset_path, fixture, **kwargs)
            value = json.loads(fixture.read_text(encoding="utf-8"))
            value["policy"]["revision"] = policy["revision"]
            write_json(fixture, value)
            kwargs["expected_fixture_sha256"] = sha256(fixture)
            dataset_path.write_text(dataset_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(recheck.RecheckError):
                recheck.build_report(dataset_path, fixture, **kwargs)

    def test_clean_directory_operation_with_only_fixtures_and_code(self):
        self.assertTrue(FIXTURE.exists(), "heldout fixture has not been generated")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_dir = root / "tests/fixtures/semantic_routing"
            fixture_dir.mkdir(parents=True)
            shutil.copy2(ROOT / "tests/fixtures/semantic_routing/cases.json", fixture_dir / "cases.json")
            shutil.copy2(FIXTURE, fixture_dir / "heldout_decisions.json")
            shutil.copytree(
                ROOT / "step_router/semantic_evaluation",
                root / "step_router/semantic_evaluation",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/bootstrap_semantic_metrics.py", root / "scripts/bootstrap_semantic_metrics.py")
            shutil.copy2(ROOT / "scripts/recheck_semantic_evaluation.py", root / "scripts/recheck_semantic_evaluation.py")
            completed = subprocess.run(
                [sys.executable, str(root / "scripts/recheck_semantic_evaluation.py"), "--resamples", "7"],
                cwd=root, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual(report["overall"]["case_count"], 80)
            self.assertEqual(report["automatic_only"]["case_count"], 76)
            self.assertFalse((root / "results").exists())


if __name__ == "__main__":
    unittest.main()
