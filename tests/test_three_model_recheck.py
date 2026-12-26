from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts import export_three_model_decisions as exporter
from step_router.semantic_evaluation import three_model_recheck as recheck

ROOT = Path(__file__).resolve().parents[1]
FLASH = "step-3.7-flash"
STEP = "step-5"
MODELS = ("kai", "vela", "pico")
IDENTITIES = {
    "kai": {"id": "vllm-sr/Decision-2.0-Kai-0.6B", "revision": "cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764", "model_sha256": "bb806f31a14d4532a1b5e00984442128f47f46cbbc68e57e7623327c81cfb983", "manifest_sha256": "ca7bf2cff1494a5bfc51f4271f52557da0f3ce3b6f0f6e7a2b4118cb4965e92e"},
    "vela": {"id": "vllm-sr/Vela-2.0-0.3B", "revision": "a3209a50dc3ebd7e3b7520440d8fba666000f4c4", "model_sha256": "7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4", "manifest_sha256": None},
    "pico": {"id": "vllm-sr/vela3.1-pico-150m", "revision": "dad77ad7a83c884b3e608a58c13cf25beba00803", "model_sha256": "d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268", "manifest_sha256": None},
}
QUESTION = {
    "type": "choice",
    "instructions": "How difficult is this request to answer well?",
    "criteria": {
        "easy": "straightforward retrieval, rewriting or formatting",
        "medium": "several steps of reasoning or a moderate amount of code or analysis",
        "hard": "advanced multi-step reasoning or specialized expertise",
    },
}


def canonical_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


DECISION = {
    "question_profile": "upstream-canonical",
    "instructions": QUESTION["instructions"],
    "criteria": QUESTION["criteria"],
    "class_order": ["easy", "medium", "hard"],
    "input_view": "current-user",
    "confidence_definition": "choice_margin_normalized",
    "prompt_sha256": canonical_hash({"question": QUESTION}),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def quality_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tiny_cases():
    specs = [
        ("a", "f1", "easy", FLASH, [FLASH], None),
        ("b", "f1", "hard", STEP, [STEP], None),
        ("c", "f2", "medium", STEP, [STEP, FLASH], None),
        ("d", "f3", "hard", STEP, [STEP], STEP),
    ]
    return [
        {
            "id": case_id, "family_id": family, "language": "en", "category": "coding",
            "messages": [{"role": "user", "content": f"private {case_id}"}], "tools": [],
            "difficulty": difficulty, "preferred_model": preferred, "acceptable_models": acceptable,
            "requires_history": False, "active_tool_loop": False, "label_confidence": "high",
            "rationale": "private", "source": "unit-test", "split": "test", "tags": [], "explicit_model": explicit,
        }
        for case_id, family, difficulty, preferred, acceptable, explicit in specs
    ]


def make_inputs(root: Path):
    cases = tiny_cases()
    dataset = {"schema_version": 1, "dataset_version": "tiny-v1", "source": "unit-test", "seed": 17, "cases": cases}
    write_json(root / "tests/fixtures/semantic_routing/cases.json", dataset)
    policies = {}
    for model in MODELS:
        path = root / f"config/semantic-routing-{model}-policy.json"
        write_json(path, {
            "policy_revision": f"tiny-{model}", "dataset": {"version": "tiny-v1"},
            "model": IDENTITIES[model],
            "decision": DECISION,
            "strategies": {"R3": {"mapping": {"easy": FLASH, "medium": STEP, "hard": STEP}}},
        })
        policies[model] = {"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "revision": f"tiny-{model}"}
    difficulties = {
        "kai": ["easy", "hard", "medium", "easy"],
        "vela": ["easy", "easy", "medium", "hard"],
        "pico": ["easy", "hard", "easy", "easy"],
    }
    paths = {}
    for model in MODELS:
        path = root / f"results/{model}-standalone.jsonl"
        rows = []
        for case, difficulty in zip(cases, difficulties[model]):
            state = case["messages"][-1]["content"]
            prompt_hash = canonical_hash({
                "state": state,
                "questions": {"complexity": QUESTION},
                "options": {"return_meta": True},
            })
            rows.append({
                "id": case["id"], "status": "ok", "difficulty": difficulty, "repeat_index": 0,
                "model_id": IDENTITIES[model]["id"], "revision": IDENTITIES[model]["revision"],
                "model_sha256": IDENTITIES[model]["model_sha256"],
                "manifest_sha256": IDENTITIES[model]["manifest_sha256"],
                "prompt_hash": prompt_hash,
                "input_view": DECISION["input_view"],
                "question_profile": DECISION["question_profile"],
                "class_order": DECISION["class_order"],
                "confidence_definition": DECISION["confidence_definition"],
                "confidence": 0.8,
                "probabilities": {
                    label: 0.8 if label == difficulty else 0.1
                    for label in DECISION["class_order"]
                },
                "input_tokens": 12,
                "record_kind": None,
                "derived_verified_identity": None,
            })
        write_jsonl(path, rows)
        paths[f"{model}_standalone"] = path.relative_to(root).as_posix()
    r2_path = root / "results/r2.jsonl"
    write_jsonl(r2_path, [
        {"id": case["id"], "status": "ok", "selected_model": model, "selected_decision": "decision", "repeat_index": 0}
        for case, model in zip(cases, [FLASH, STEP, FLASH, STEP])
    ])
    paths["r2"] = r2_path.relative_to(root).as_posix()
    for model in MODELS:
        path = root / f"results/{model}-native.jsonl"
        rows = []
        for case, difficulty in zip(cases, difficulties[model]):
            selected = case["explicit_model"] or (FLASH if difficulty == "easy" else STEP)
            rows.append({"id": case["id"], "status": "ok", "selected_model": selected, "selected_decision": "decision", "repeat_index": 0})
        write_jsonl(path, rows)
        paths[f"{model}_native"] = path.relative_to(root).as_posix()
    hashes = {name: sha256(root / path) for name, path in paths.items()}
    return paths, hashes, policies


def export_tiny(root: Path):
    paths, hashes, policies = make_inputs(root)
    output = root / "tests/fixtures/semantic_routing/heldout_three_model_decisions.json"
    fixture = exporter.export_fixture(root, output, expected_hashes=hashes, expected_policies=policies, source_paths=paths)
    return output, hashes, policies


class ThreeModelRecheckTests(unittest.TestCase):
    def test_export_is_deterministic_and_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, _, _ = export_tiny(root)
            first = output.read_bytes()
            export_tiny(root)
            self.assertEqual(output.read_bytes(), first)
            self.assertNotIn(b"\r\n", first)
            value = json.loads(first)
            self.assertEqual(len(value["records"]), 4)
            forbidden = {"messages", "prompt", "labels", "rationale", "probabilities", "headers", "acceptable_models", "preferred_model"}
            def visit(node):
                if isinstance(node, dict):
                    for key, child in node.items():
                        self.assertNotIn(key.lower(), forbidden)
                        visit(child)
                elif isinstance(node, list):
                    for child in node:
                        visit(child)
            visit(value)

    def test_checked_in_fixture_hash_matches_recheck_default(self):
        fixture = ROOT / "tests/fixtures/semantic_routing/heldout_three_model_decisions.json"
        self.assertEqual(sha256(fixture), recheck.EXPECTED_FIXTURE_SHA256)

    def test_checked_in_policy_and_config_files_are_lf_and_hash_pinned(self):
        for model, expected in recheck.EXPECTED_POLICIES.items():
            with self.subTest(model=model):
                policy_path = ROOT / expected["path"]
                policy_bytes = policy_path.read_bytes()
                self.assertNotIn(b"\r\n", policy_bytes)
                self.assertEqual(sha256(policy_path), expected["sha256"])
                policy = json.loads(policy_bytes)
                experiment = policy["native_router_experiment"]
                config_bytes = (ROOT / experiment["config"]).read_bytes()
                self.assertNotIn(b"\r\n", config_bytes)
                self.assertEqual(hashlib.sha256(config_bytes).hexdigest(), experiment["config_sha256"])

    def test_recheck_recomputes_quality_and_safety_without_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, hashes, policies = export_tiny(root)
            report = recheck.build_report(
                root / "tests/fixtures/semantic_routing/cases.json", fixture,
                resamples=7, expected_fixture_sha256=sha256(fixture),
                expected_source_hashes=hashes, expected_policies=policies, expected_case_count=4,
                expected_dataset_sha256=sha256(root / "tests/fixtures/semantic_routing/cases.json"),
            )
            self.assertEqual(report["overall"]["metadata"]["case_count"], 4)
            self.assertFalse(report["overall"]["metadata"]["automatic_only"])
            self.assertEqual(report["overall"]["metadata"]["excluded_explicit_case_count"], 0)
            self.assertEqual(report["automatic_only"]["metadata"]["case_count"], 3)
            self.assertTrue(report["automatic_only"]["metadata"]["automatic_only"])
            self.assertEqual(report["automatic_only"]["metadata"]["excluded_explicit_case_count"], 1)
            self.assertEqual(report["overall"]["strict_unsafe_analysis"]["models"]["vela"]["case_ids"], ["b"])
            self.assertEqual(report["overall"]["error_set_analysis"]["preferred_mismatch"]["totals"]["pico"], 2)
            self.assertEqual(report["performance_status"], "unknown_not_in_fixture")

    def test_recheck_rejects_extra_source_present_in_fixture_and_expected_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, hashes, policies = export_tiny(root)
            value = json.loads(fixture.read_text(encoding="utf-8"))
            value["sources"]["extra"] = {"path": "extra.jsonl", "sha256": "invalid"}
            hashes["extra"] = "invalid"
            write_json(fixture, value)
            with self.assertRaisesRegex(recheck.RecheckError, "fixture source set mismatch"):
                recheck.build_report(
                    root / "tests/fixtures/semantic_routing/cases.json", fixture,
                    resamples=1, expected_fixture_sha256=sha256(fixture),
                    expected_source_hashes=hashes, expected_policies=policies,
                    expected_case_count=4,
                    expected_dataset_sha256=sha256(root / "tests/fixtures/semantic_routing/cases.json"),
                )

    def test_recheck_rejects_fixed_source_missing_from_fixture_and_expected_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture, hashes, policies = export_tiny(root)
            value = json.loads(fixture.read_text(encoding="utf-8"))
            value["sources"].pop("pico_native")
            hashes.pop("pico_native")
            write_json(fixture, value)
            with self.assertRaisesRegex(recheck.RecheckError, "fixture source set mismatch"):
                recheck.build_report(
                    root / "tests/fixtures/semantic_routing/cases.json", fixture,
                    resamples=1, expected_fixture_sha256=sha256(fixture),
                    expected_source_hashes=hashes, expected_policies=policies,
                    expected_case_count=4,
                    expected_dataset_sha256=sha256(root / "tests/fixtures/semantic_routing/cases.json"),
                )

    def test_checked_in_recheck_metadata_and_quality_bootstrap_stability(self):
        report = recheck.build_report(
            ROOT / "tests/fixtures/semantic_routing/cases.json",
            ROOT / "tests/fixtures/semantic_routing/heldout_three_model_decisions.json",
            resamples=7,
        )
        self.assertEqual(report["automatic_only"]["metadata"]["automatic_only"], True)
        self.assertEqual(report["automatic_only"]["metadata"]["case_count"], 76)
        self.assertEqual(report["automatic_only"]["metadata"]["excluded_explicit_case_count"], 4)
        self.assertEqual(report["overall"]["metadata"]["automatic_only"], False)
        self.assertEqual(report["overall"]["metadata"]["case_count"], 80)
        self.assertEqual(report["overall"]["metadata"]["excluded_explicit_case_count"], 0)
        self.assertEqual(quality_digest(report["overall"]["controls"]), "669f13ad9607ec322a70d35b1132ee31640a302ffd29481a9f036d47fba10550")
        self.assertEqual(quality_digest(report["overall"]["paired_bootstrap"]), "35c43ef345da31635d6e7ffffdfabb72a93ebd9778b14e05a1a999fe31444f84")
        self.assertEqual(quality_digest(report["automatic_only"]["controls"]), "870a00f87e12119203d1f07197e84b3b5cb10728bec3163c20ea5ebcbb67eba7")
        self.assertEqual(quality_digest(report["automatic_only"]["paired_bootstrap"]), "8ccfe011fec665f97ff272865cc444b4513ee16ac12976ec41f7dc59c7a4940a")

    def test_export_rejects_hash_missing_duplicate_and_inconsistent_route(self):
        for mutation in ("hash", "missing", "duplicate", "route"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths, hashes, policies = make_inputs(root)
                if mutation == "hash":
                    hashes["r2"] = "0" * 64
                elif mutation == "missing":
                    path = root / paths["kai_standalone"]
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    write_jsonl(path, rows[:-1])
                    hashes["kai_standalone"] = sha256(path)
                elif mutation == "duplicate":
                    path = root / paths["r2"]
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    write_jsonl(path, rows + [rows[0]])
                    hashes["r2"] = sha256(path)
                else:
                    path = root / paths["pico_native"]
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    rows[3]["selected_model"] = FLASH
                    write_jsonl(path, rows)
                    hashes["pico_native"] = sha256(path)
                with self.assertRaises(exporter.ExportError):
                    exporter.export_fixture(root, root / "out.json", expected_hashes=hashes, expected_policies=policies, source_paths=paths)

    def test_clean_directory_recheck_has_no_results_or_models_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp)
            fixture_dir = clean / "tests/fixtures/semantic_routing"
            fixture_dir.mkdir(parents=True)
            shutil.copy2(ROOT / "tests/fixtures/semantic_routing/cases.json", fixture_dir / "cases.json")
            shutil.copy2(ROOT / "tests/fixtures/semantic_routing/heldout_three_model_decisions.json", fixture_dir / "heldout_three_model_decisions.json")
            shutil.copytree(ROOT / "step_router/semantic_evaluation", clean / "step_router/semantic_evaluation", ignore=shutil.ignore_patterns("__pycache__"))
            (clean / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/bootstrap_semantic_metrics.py", clean / "scripts/bootstrap_semantic_metrics.py")
            shutil.copy2(ROOT / "scripts/recheck_decision_model_comparison.py", clean / "scripts/recheck_decision_model_comparison.py")
            for model in MODELS:
                relative = Path(f"config/semantic-routing-{model}-policy.json")
                if model == "kai":
                    relative = Path("config/semantic-routing-policy.json")
                (clean / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, clean / relative)
            completed = subprocess.run(
                [sys.executable, str(clean / "scripts/recheck_decision_model_comparison.py"), "--resamples", "7"],
                cwd=clean, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual(report["overall"]["metadata"]["case_count"], 80)
            self.assertFalse((clean / "results").exists())
            self.assertFalse((clean / "models").exists())


if __name__ == "__main__":
    unittest.main()
