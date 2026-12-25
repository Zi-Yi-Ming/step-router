from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step_router.router import (
    build_docker_command,
    cleanup_owned_container,
    render_config,
    start_router,
    validate_rendered_backends,
)


MOCK_BASE_URL = "http://127.0.0.1:18081/step_plan/v1"
OTHER_MOCK_BASE_URL = "http://127.0.0.1:18082/step_plan/v1"
MOCK_ENV = {
    "STEP_PLAN_BASE_URL": MOCK_BASE_URL,
    "STEP_PLAN_PROTOCOL": "http",
    "STEP_PLAN_API_KEY": "validation-only",
    "STEP5_MODEL_ID": "mock-step-5",
    "STEP37_FLASH_MODEL_ID": "mock-flash",
}


class RouterTests(unittest.TestCase):
    def test_render_dual_model_config_without_key_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "router.runtime.yaml"
            render_config(Path("config/router.yaml"), output, {"STEP_PLAN_API_KEY": "secret-key"})
            text = output.read_text(encoding="utf-8")
        self.assertIn("https://api.stepfun.com/step_plan/v1", text)
        self.assertIn('provider_model_id: "step-5"', text)
        self.assertIn('provider_model_id: "step-3.7-flash"', text)
        self.assertNotIn("secret-key", text)

    def test_render_validation_failure_does_not_publish_runtime_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "router.yaml"
            output = Path(tmp) / "router.runtime.yaml"
            template.write_text(
                Path("config/router.yaml").read_text(encoding="utf-8").replace(
                    'endpoint: "__STEP_PLAN_BASE_URL__"',
                    'endpoint: "https://unexpected.example/v1"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unexpected backend endpoints"):
                render_config(template, output, {"STEP_PLAN_API_KEY": "secret-key"})
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".yaml.tmp").exists())

    def test_docker_command_injects_key_by_name(self):
        command = build_docker_command(Path("config/router.runtime.yaml"))
        self.assertIn("STEP_PLAN_API_KEY", command)
        self.assertNotIn("secret-key", " ".join(command))
        self.assertIn("/app/config/router.runtime.yaml", command)
        self.assertIn("127.0.0.1:8899:8899", command)

    def test_docker_command_supports_unique_port_and_owner_label(self):
        command = build_docker_command(
            Path("config/router.runtime.yaml"), container_name="step-router-test-123",
            host_port=19099, labels={"step_router.integration": "run-123"},
        )
        self.assertIn("step-router-test-123", command)
        self.assertIn("127.0.0.1:19099:8899", command)
        self.assertIn("step_router.integration=run-123", command)

    def test_cleanup_does_not_touch_container_with_different_owner(self):
        inspect = subprocess.CompletedProcess([], 0, stdout="other-run\n", stderr="")
        with patch("step_router.router._docker", return_value=inspect) as docker:
            cleanup_owned_container("user-container", "step_router.integration", "run-123")
        self.assertEqual(docker.call_count, 1)

    def test_cleanup_removes_owned_container(self):
        results = [
            subprocess.CompletedProcess([], 0, stdout="run-123\n", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
        ]
        with patch("step_router.router._docker", side_effect=results) as docker:
            cleanup_owned_container("owned-container", "step_router.integration", "run-123")
        self.assertEqual(docker.call_count, 3)

    def test_cleanup_reports_container_stop_failure(self):
        results = [
            subprocess.CompletedProcess([], 0, stdout="run-123\n"),
            subprocess.CompletedProcess([], 1, stdout="", stderr="stop failed"),
        ]
        with patch("step_router.router._docker", side_effect=results) as docker:
            self.assertFalse(cleanup_owned_container("owned-container", "step_router.integration", "run-123"))
        self.assertEqual(docker.call_count, 2)

    def test_start_router_uses_isolated_config_dir(self):
        env = {"STEP_PLAN_API_KEY": "secret-key"}
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            rendered = config_dir / "router.runtime.yaml"
            with patch("step_router.router.render_config", return_value=rendered) as render, patch(
                "step_router.router._docker",
                side_effect=[subprocess.CompletedProcess([], 1, stdout="", stderr=""), subprocess.CompletedProcess([], 0, stdout="container-id", stderr="")],
            ):
                code = start_router(env, "isolated-container", config_dir=config_dir)
            self.assertEqual(code, 0)
            self.assertEqual(render.call_args.args[1], rendered)
            self.assertFalse((Path("config") / "router.runtime.yaml").exists())

    def test_paid_api_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                render_config(Path("config/router.yaml"), Path(tmp) / "runtime.yaml", {
                    "STEP_PLAN_BASE_URL": "https://api.stepfun.com/v1",
                    "STEP_PLAN_API_KEY": "secret-key",
                })


class BackendYamlValidationTests(unittest.TestCase):
    def assert_invalid(self, text: str, message: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "router.runtime.yaml"
            config.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                validate_rendered_backends(config, MOCK_BASE_URL)

    def test_accepts_inline_backend_refs_in_every_model(self):
        text = (
            "providers:\n  models:\n"
            f"    - {{name: one, backend_refs: [{{endpoint: '{MOCK_BASE_URL}'}}]}}\n"
            "    - name: two\n      backend_refs:\n"
            f"        - {{name: two, endpoint: '{MOCK_BASE_URL}'}}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "router.runtime.yaml"
            config.write_text(text, encoding="utf-8")
            validate_rendered_backends(config, MOCK_BASE_URL)

    def test_rejects_missing_endpoint_in_inline_backend_ref(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
            "    - name: hidden\n      backend_refs: [{name: hidden}]\n",
            "endpoint",
        )

    def test_rejects_invalid_inline_endpoint_values(self):
        for value in ("null", "42", "[]", "{}", "''", "not-a-url", "'http://127.0.0.1:bad/step_plan/v1'"):
            with self.subTest(value=value):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
                    f"    - name: hidden\n      backend_refs: [{{endpoint: {value}}}]\n",
                    "endpoint",
                )

    def test_rejects_inconsistent_inline_endpoint_in_later_model(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
            f"    - name: hidden\n      backend_refs: [{{endpoint: '{OTHER_MOCK_BASE_URL}'}}]\n",
            "unexpected backend endpoints",
        )

    def test_rejects_inconsistent_inline_endpoint_in_later_backend_ref(self):
        self.assert_invalid(
            "providers:\n  models:\n    - name: one\n      backend_refs:\n"
            f"        - endpoint: {MOCK_BASE_URL}\n"
            f"        - {{endpoint: '{OTHER_MOCK_BASE_URL}'}}\n",
            "unexpected backend endpoints",
        )

    def test_rejects_abnormal_backend_ref_structures(self):
        for refs in ("{endpoint: %s}" % MOCK_BASE_URL, "[]", "null", "[null]", "[42]"):
            with self.subTest(refs=refs):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    f"    - name: visible\n      backend_refs:\n        - endpoint: {MOCK_BASE_URL}\n"
                    f"    - name: hidden\n      backend_refs: {refs}\n",
                    "backend_refs",
                )

    def test_rejects_abnormal_provider_model_containers(self):
        for providers in ("[]", "{models: {}}", "{models: [null]}"):
            with self.subTest(providers=providers):
                self.assert_invalid(
                    f"providers: {providers}\nmetadata:\n  endpoint: {MOCK_BASE_URL}\n",
                    "providers|models",
                )

    def test_rejects_duplicate_yaml_keys(self):
        self.assert_invalid(
            "providers:\n  models:\n    - name: one\n      backend_refs:\n"
            f"        - endpoint: {OTHER_MOCK_BASE_URL}\n          endpoint: {MOCK_BASE_URL}\n",
            "duplicate",
        )

    def test_inline_validation_failure_preserves_existing_runtime_file(self):
        template_text = Path("config/router.yaml").read_text(encoding="utf-8")
        backend_ref = (
            '        - name: step-plan-step37-flash\n'
            '          provider: openai-compatible\n'
            '          endpoint: "__STEP_PLAN_BASE_URL__"\n'
            '          protocol: "__STEP_PLAN_PROTOCOL__"\n'
            '          weight: 100\n'
            '          auth:\n'
            '            api_key_env: STEP_PLAN_API_KEY\n'
        )
        first, remaining = template_text.split(backend_ref, 1)
        inline_ref = (
            f'        - {{name: step-plan-step37-flash, provider: openai-compatible, '
            f'endpoint: "{OTHER_MOCK_BASE_URL}", protocol: http, weight: 100, '
            'auth: {api_key_env: STEP_PLAN_API_KEY}}\n'
        )
        template_text = first + inline_ref + remaining
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "router.yaml"
            output = Path(tmp) / "router.runtime.yaml"
            template.write_text(template_text, encoding="utf-8")
            output.write_text("existing runtime config\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected backend endpoints"):
                render_config(template, output, MOCK_ENV)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing runtime config\n")
            self.assertFalse(output.with_suffix(".yaml.tmp").exists())


class ModelIdentityYamlValidationTests(unittest.TestCase):
    def assert_invalid(self, providers: str, entrypoints: str, message: str) -> None:
        text = (
            f"{providers}\n{entrypoints}\n"
            f"metadata:\n  endpoint: {MOCK_BASE_URL}\n"
            "auth:\n  api_key_env: STEP_PLAN_API_KEY\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "router.yaml"
            output = Path(tmp) / "router.runtime.yaml"
            template.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                render_config(template, output, MOCK_ENV)
            self.assertFalse(output.exists())

    def test_rejects_duplicate_inline_provider_model_ids(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            '    - {name: one, provider_model_id: "same-model"}\n'
            '    - {name: two, provider_model_id: "same-model"}\n',
            "entrypoints: []\n",
            "distinct provider_model_id",
        )

    def test_rejects_inline_provider_id_matching_flow_entrypoint_names(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            '    - {name: one, provider_model_id: "step-router"}\n',
            "entrypoints: [{model_names: [step-router]}]\n",
            "must not match entrypoint",
        )

    def test_rejects_provider_id_matching_block_entrypoint_names(self):
        self.assert_invalid(
            "providers:\n  models:\n"
            '    - name: one\n      provider_model_id: "step-router"\n',
            "entrypoints:\n  - model_names:\n      - step-router\n",
            "must not match entrypoint",
        )

    def test_rejects_missing_or_non_string_provider_model_ids(self):
        for field in ("", "provider_model_id: null", "provider_model_id: [step-router]"):
            with self.subTest(field=field):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    f"    - name: one\n      {field}\n",
                    "entrypoints: []\n",
                    "provider_model_id",
                )

    def test_rejects_missing_or_non_list_entrypoint_model_names(self):
        for field in ("recipe: default", "model_names: step-router", "model_names: []", "model_names: [step-router, 42]"):
            with self.subTest(field=field):
                self.assert_invalid(
                    "providers:\n  models:\n"
                    '    - name: one\n      provider_model_id: "step-router"\n',
                    f"entrypoints:\n  - {field}\n",
                    "model_names",
                )


if __name__ == "__main__":
    unittest.main()
