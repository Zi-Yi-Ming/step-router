from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_kai_semantic_decisions as runner


VELA_MODEL_ID = "vllm-sr/Vela-2.0-0.3B"
VELA_REVISION = "a3209a50dc3ebd7e3b7520440d8fba666000f4c4"
VELA_MODEL_SHA256 = "7e786f91413961d76a8b85318f70fea1509124fe33709a8c12d6badf8d2ccda4"
VELA_NATIVE_FILES = [
    "calibration.json",
    "config.json",
    "model.safetensors",
    "tokenizer.json",
]

PICO_MODEL_ID = "vllm-sr/vela3.1-pico-150m"
PICO_REVISION = "dad77ad7a83c884b3e608a58c13cf25beba00803"
PICO_MODEL_SHA256 = "d3421c0e7d3510bb438179369402a6e1c6ada6bdab7aa217e630e4dee380c268"
PICO_NATIVE_FILES = [
    "config.json",
    "model.safetensors",
    "router_questions.json",
    "tokenizer.json",
    "vela3_config.json",
]


class VelaProfileContractTests(unittest.TestCase):
    def test_profiles_expose_pinned_identity_and_native_file_contract(self):
        self.assertEqual(set(runner.MODEL_PROFILES), {"kai", "vela", "pico"})
        kai = runner.MODEL_PROFILES["kai"]
        self.assertEqual(kai["model_id"], runner.MODEL_ID)
        self.assertEqual(kai["revision"], runner.MODEL_REVISION)
        self.assertEqual(kai["model_sha256"], runner.EXPECTED_MODEL_SHA256)
        self.assertEqual(kai["manifest_sha256"], runner.EXPECTED_MANIFEST_SHA256)
        self.assertIs(kai["supports_direct"], True)
        self.assertTrue(kai["family"])
        self.assertTrue(kai["native_files"])

        vela = runner.MODEL_PROFILES["vela"]
        self.assertEqual(vela["model_id"], VELA_MODEL_ID)
        self.assertEqual(vela["revision"], VELA_REVISION)
        self.assertEqual(vela["model_sha256"], VELA_MODEL_SHA256)
        self.assertIsNone(vela.get("manifest_sha256"))
        self.assertEqual(vela["native_files"], VELA_NATIVE_FILES)
        self.assertEqual(vela["family"], "vela2")
        self.assertEqual(vela["parameters"], 309114371)
        self.assertEqual(vela["device"], "cpu")
        self.assertEqual(vela["dtype"], "float32")
        self.assertIs(vela["supports_direct"], False)

    def test_cli_defaults_to_kai_and_selects_pinned_vela_identity(self):
        case = {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []}
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.json"
            dataset.write_text("{}", encoding="utf-8")
            for extra, expected in (
                ([], (runner.MODEL_ID, runner.MODEL_REVISION, "kai")),
                (["--model-profile", "vela"], (VELA_MODEL_ID, VELA_REVISION, "vela")),
            ):
                with self.subTest(extra=extra), patch.object(runner, "load_cases", return_value=[case]):
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        code = runner.main([
                            "--dataset", str(dataset),
                            "--output-dir", str(Path(tmp) / "out"),
                            "--dry-run",
                            *extra,
                        ])
                    self.assertEqual(code, 0)
                    plan = json.loads(output.getvalue())
                    self.assertEqual((plan["model_id"], plan["revision"], plan["model_profile"]), expected)

    def test_repeat_index_requires_exactly_one_performance_repeat(self):
        args = SimpleNamespace(
            runtime="srun",
            model_profile="vela",
            performance_repeats=2,
            warmup=0,
            repeat_index=1,
        )
        with self.assertRaisesRegex(ValueError, "repeat_index.*performance_repeats"):
            runner.validate_run_options(args)

    def test_repeat_index_parser_rejects_negative_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.json"
            dataset.write_text("{}", encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as raised:
                runner.main([
                    "--dataset", str(dataset),
                    "--output-dir", str(Path(tmp) / "out"),
                    "--repeat-index", "-1",
                    "--dry-run",
                ])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--repeat-index", errors.getvalue())
            self.assertIn("greater than or equal to zero", errors.getvalue())

    def test_vela_direct_mode_is_rejected_before_model_work(self):
        args = SimpleNamespace(
            runtime="direct",
            model_profile="vela",
            performance_repeats=1,
            warmup=0,
            repeat_index=None,
        )
        with self.assertRaisesRegex(ValueError, "Vela.*srun"):
            runner.validate_run_options(args)

    def test_vela_served_card_requires_pinned_hash_revision_and_readiness(self):
        card = {
            "id": VELA_MODEL_ID,
            "revision": VELA_REVISION,
            "model_sha256": VELA_MODEL_SHA256,
            "ready": True,
        }
        with patch.object(runner, "get_json", return_value={"data": [card]}):
            self.assertEqual(runner.served_model_card("http://mock.invalid", "vela"), card)
        for cards in (
            [],
            [{**card, "model_sha256": "f" * 64}],
            [{**card, "revision": "wrong-revision"}],
            [{key: value for key, value in card.items() if key != "revision"}],
            [{**card, "ready": False}],
            [card, card],
        ):
            with self.subTest(cards=cards), patch.object(runner, "get_json", return_value={"data": cards}):
                with self.assertRaises(ValueError):
                    runner.served_model_card("http://mock.invalid", "vela")


class PicoProfileContractTests(unittest.TestCase):
    def test_pico_profile_exposes_pinned_identity_and_native_file_contract(self):
        self.assertIn("pico", runner.MODEL_PROFILES)
        pico = runner.MODEL_PROFILES["pico"]
        self.assertEqual(pico["model_id"], PICO_MODEL_ID)
        self.assertEqual(pico["revision"], PICO_REVISION)
        self.assertEqual(pico["model_sha256"], PICO_MODEL_SHA256)
        self.assertIsNone(pico.get("manifest_sha256"))
        self.assertEqual(pico["native_files"], PICO_NATIVE_FILES)
        self.assertEqual(pico["family"], "vela3_pico")
        self.assertEqual(pico["parameters"], 153207299)
        self.assertEqual(pico["device"], "cpu")
        self.assertEqual(pico["dtype"], "float32")
        self.assertEqual(pico["question_types"], ["choice", "noul", "span"])
        self.assertIs(pico["supports_direct"], False)
        self.assertEqual(runner.identity_for_profile(pico), {
            "model_id": PICO_MODEL_ID,
            "revision": PICO_REVISION,
            "model_sha256": PICO_MODEL_SHA256,
        })

    def test_cli_selects_pinned_pico_identity(self):
        case = {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []}
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.json"
            dataset.write_text("{}", encoding="utf-8")
            output = io.StringIO()
            with patch.object(runner, "load_cases", return_value=[case]), contextlib.redirect_stdout(output):
                try:
                    code = runner.main([
                        "--dataset", str(dataset),
                        "--output-dir", str(Path(tmp) / "out"),
                        "--model-profile", "pico",
                        "--dry-run",
                    ])
                except SystemExit as exc:
                    self.fail(f"Pico model profile was rejected by the CLI: {exc.code}")
            self.assertEqual(code, 0)
            plan = json.loads(output.getvalue())
            self.assertEqual((plan["model_id"], plan["revision"], plan["model_profile"]), (
                PICO_MODEL_ID, PICO_REVISION, "pico",
            ))

    def test_pico_repeat_index_requires_exactly_one_performance_repeat(self):
        args = SimpleNamespace(
            runtime="srun",
            model_profile="pico",
            performance_repeats=2,
            warmup=0,
            repeat_index=1,
        )
        with self.assertRaisesRegex(ValueError, "repeat_index.*performance_repeats"):
            runner.validate_run_options(args)

    def test_pico_direct_mode_is_rejected_before_model_work(self):
        args = SimpleNamespace(
            runtime="direct",
            model_profile="pico",
            performance_repeats=1,
            warmup=0,
            repeat_index=None,
        )
        with self.assertRaisesRegex(ValueError, "Pico.*srun"):
            runner.validate_run_options(args)

    def test_pico_served_card_requires_pinned_hash_revision_and_readiness(self):
        card = {
            "id": PICO_MODEL_ID,
            "revision": PICO_REVISION,
            "model_sha256": PICO_MODEL_SHA256,
            "ready": True,
        }
        with patch.object(runner, "get_json", return_value={"data": [card]}):
            try:
                observed = runner.served_model_card("http://mock.invalid", "pico")
            except ValueError as exc:
                self.fail(f"valid Pico served card was rejected: {exc}")
            self.assertEqual(observed, card)
        for cards in (
            [],
            [{**card, "model_sha256": "f" * 64}],
            [{**card, "revision": "wrong-revision"}],
            [{key: value for key, value in card.items() if key != "revision"}],
            [{**card, "ready": False}],
            [card, card],
        ):
            with self.subTest(cards=cards), patch.object(runner, "get_json", return_value={"data": cards}):
                with self.assertRaises(ValueError):
                    runner.served_model_card("http://mock.invalid", "pico")


class VelaSrunRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.dataset = self.folder / "cases.json"
        self.dataset.write_text("{}", encoding="utf-8")
        self.cases = [
            {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []},
        ]

    def args(self):
        return SimpleNamespace(
            runtime="srun",
            model_profile="vela",
            dataset=self.dataset,
            split="all",
            output_dir=self.folder / "out",
            base_url="http://mock.invalid",
            runtime_container=None,
            repo_id=VELA_MODEL_ID,
            revision=VELA_REVISION,
            device="cpu",
            threads=8,
            input_view="current-user",
            question_profile="upstream-canonical",
            warmup=0,
            performance_repeats=1,
            repeat_index=2,
            seed=1,
            model_load_ms=1.0,
        )

    def card(self):
        return {
            "id": VELA_MODEL_ID,
            "revision": VELA_REVISION,
            "model_sha256": VELA_MODEL_SHA256,
            "ready": True,
            "parameters": 309114371,
            "device": "cpu",
            "dtype": "float32",
        }

    def record(self, **identity):
        observed = {
            "model_id": VELA_MODEL_ID,
            "revision": VELA_REVISION,
            "model_sha256": VELA_MODEL_SHA256,
            **identity,
        }
        return {
            "id": "case-1",
            "status": "ok",
            "difficulty": "easy",
            "confidence": 0.8,
            "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
            "latency_ms": 10.0,
            "input_tokens": 1,
            "model_id": observed["model_id"],
            "revision": observed["revision"],
            "model_sha256": observed["model_sha256"],
            "manifest_sha256": None,
            "runtime_meta": observed,
        }

    def run_srun(self, record=None):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(runner, "load_cases", return_value=self.cases))
            stack.enter_context(patch.object(runner, "get_json", return_value={"data": [self.card()]}))
            stack.enter_context(patch.object(runner, "infer_one_http", return_value=record or self.record()))
            stack.enter_context(patch.object(runner, "hardware_metadata", return_value={}))
            stack.enter_context(patch.object(runner, "docker_stats", return_value=None))
            stack.enter_context(patch.object(runner, "container_peak_memory", return_value=None))
            stack.enter_context(patch.object(runner, "runtime_versions", return_value={}))
            stack.enter_context(patch.object(runner, "git_sha", return_value="test-git"))
            return runner.run_srun(self.args(), "vela-test")

    def test_vela_srun_uses_profile_identity_repeat_index_and_metadata_filename(self):
        metadata = self.run_srun()
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["model_profile"], "vela")
        self.assertEqual(metadata["repeat_index"], 2)
        self.assertEqual(metadata["expected_model_identity"], {
            "model_id": VELA_MODEL_ID,
            "revision": VELA_REVISION,
            "model_sha256": VELA_MODEL_SHA256,
        })
        self.assertEqual(metadata["identity_validation"]["status"], "matched")
        self.assertEqual(metadata["identity_validation"]["missing_fields"], [])
        self.assertEqual(metadata["native_files"], VELA_NATIVE_FILES)
        self.assertTrue((self.folder / "out" / "vela-run.json").is_file())
        self.assertFalse((self.folder / "out" / "kai-run.json").exists())
        decision = json.loads((self.folder / "out" / "decisions.jsonl").read_text(encoding="utf-8"))
        latency = json.loads((self.folder / "out" / "latency-samples.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(decision["repeat_index"], 2)
        self.assertEqual(latency["repeat_index"], 2)
        self.assertEqual(decision["identity_validation"]["status"], "matched")
        self.assertEqual(decision["identity_validation"]["missing_fields"], [])

    def test_vela_srun_preserves_and_rejects_inference_identity_conflicts(self):
        metadata = self.run_srun(self.record(revision="wrong-revision"))
        self.assertEqual(metadata["status"], "completed_with_failures")
        self.assertEqual(metadata["failed_attempts"], 1)
        decision = json.loads((self.folder / "out" / "decisions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(decision["status"], "identity_mismatch")
        self.assertEqual(decision["revision"], "wrong-revision")
        self.assertEqual(decision["observed_model_identity"]["revision"], "wrong-revision")
        self.assertEqual(decision["identity_validation"]["conflicts"]["revision"], {
            "expected": VELA_REVISION,
            "observed": "wrong-revision",
        })


class PicoSrunRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.dataset = self.folder / "cases.json"
        self.dataset.write_text("{}", encoding="utf-8")
        self.cases = [
            {"id": "case-1", "messages": [{"role": "user", "content": "hello"}], "tools": []},
        ]

    def args(self):
        return SimpleNamespace(
            runtime="srun",
            model_profile="pico",
            dataset=self.dataset,
            split="all",
            output_dir=self.folder / "out",
            base_url="http://mock.invalid",
            runtime_container=None,
            repo_id=PICO_MODEL_ID,
            revision=PICO_REVISION,
            device="cpu",
            threads=8,
            input_view="current-user",
            question_profile="upstream-canonical",
            warmup=0,
            performance_repeats=1,
            repeat_index=2,
            seed=1,
            model_load_ms=1.0,
        )

    def card(self):
        return {
            "id": PICO_MODEL_ID,
            "revision": PICO_REVISION,
            "model_sha256": PICO_MODEL_SHA256,
            "ready": True,
            "parameters": 153207299,
            "device": "cpu",
            "dtype": "float32",
        }

    def record(self, **identity):
        observed = {
            "model_id": PICO_MODEL_ID,
            "revision": PICO_REVISION,
            "model_sha256": PICO_MODEL_SHA256,
            **identity,
        }
        return {
            "id": "case-1",
            "status": "ok",
            "difficulty": "easy",
            "confidence": 0.8,
            "probabilities": {"easy": 0.8, "medium": 0.1, "hard": 0.1},
            "latency_ms": 10.0,
            "input_tokens": 1,
            "model_id": observed["model_id"],
            "revision": observed["revision"],
            "model_sha256": observed["model_sha256"],
            "manifest_sha256": None,
            "runtime_meta": observed,
        }

    def run_srun(self, record=None):
        self.assertIn("pico", runner.MODEL_PROFILES)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(runner, "load_cases", return_value=self.cases))
            stack.enter_context(patch.object(runner, "get_json", return_value={"data": [self.card()]}))
            stack.enter_context(patch.object(runner, "infer_one_http", return_value=record or self.record()))
            stack.enter_context(patch.object(runner, "hardware_metadata", return_value={}))
            stack.enter_context(patch.object(runner, "docker_stats", return_value=None))
            stack.enter_context(patch.object(runner, "container_peak_memory", return_value=None))
            stack.enter_context(patch.object(runner, "runtime_versions", return_value={}))
            stack.enter_context(patch.object(runner, "git_sha", return_value="test-git"))
            return runner.run_srun(self.args(), "pico-test")

    def test_pico_srun_uses_profile_identity_repeat_index_and_metadata_filename(self):
        metadata = self.run_srun()
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["model_profile"], "pico")
        self.assertEqual(metadata["model_family"], "vela3_pico")
        self.assertEqual(metadata["parameter_count"], 153207299)
        self.assertEqual(metadata["repeat_index"], 2)
        self.assertEqual(metadata["expected_model_identity"], {
            "model_id": PICO_MODEL_ID,
            "revision": PICO_REVISION,
            "model_sha256": PICO_MODEL_SHA256,
        })
        self.assertNotIn("manifest_sha256", metadata["expected_model_identity"])
        self.assertEqual(metadata["identity_validation"]["status"], "matched")
        self.assertEqual(metadata["identity_validation"]["missing_fields"], [])
        self.assertEqual(metadata["native_files"], PICO_NATIVE_FILES)
        self.assertTrue((self.folder / "out" / "pico-run.json").is_file())
        self.assertFalse((self.folder / "out" / "kai-run.json").exists())
        self.assertFalse((self.folder / "out" / "vela-run.json").exists())
        decision = json.loads((self.folder / "out" / "decisions.jsonl").read_text(encoding="utf-8"))
        latency = json.loads((self.folder / "out" / "latency-samples.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(decision["repeat_index"], 2)
        self.assertEqual(latency["repeat_index"], 2)
        self.assertEqual(decision["identity_validation"]["status"], "matched")
        self.assertEqual(decision["identity_validation"]["missing_fields"], [])

    def test_pico_srun_preserves_and_rejects_inference_identity_conflicts(self):
        metadata = self.run_srun(self.record(revision="wrong-revision"))
        self.assertEqual(metadata["status"], "completed_with_failures")
        self.assertEqual(metadata["failed_attempts"], 1)
        decision = json.loads((self.folder / "out" / "decisions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(decision["status"], "identity_mismatch")
        self.assertEqual(decision["revision"], "wrong-revision")
        self.assertEqual(decision["observed_model_identity"]["revision"], "wrong-revision")
        self.assertEqual(decision["identity_validation"]["conflicts"]["revision"], {
            "expected": PICO_REVISION,
            "observed": "wrong-revision",
        })


if __name__ == "__main__":
    unittest.main()
