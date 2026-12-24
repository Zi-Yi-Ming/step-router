from __future__ import annotations

import unittest

from step_router.identity import validate_identity


class IdentityTests(unittest.TestCase):
    def test_direct_custom_model_id_is_verified(self):
        result = validate_identity(
            target="direct", logical_model="step5", requested_model="custom-step-5",
            native_model="custom-step-5", router_model="stepthesis/step5",
            selected_model=None, selected_decision=None, response_model="custom-step-5",
            response_path=None, expected_selected_model=None, expected_decision=None,
        )
        self.assertEqual(result["status"], "verified")

    def test_router_accepts_native_alias_or_selected_alias(self):
        for reported in ("custom-step-5", "stepthesis/step5", "step5"):
            result = validate_identity(
                target="router", logical_model="step5", requested_model="stepthesis/step5",
                native_model="custom-step-5", router_model="stepthesis/step5",
                selected_model="step5", selected_decision="step5-static",
                response_model=reported, response_path="upstream",
                expected_selected_model="step5", expected_decision="step5-static",
            )
            self.assertEqual(result["status"], "verified")

    def test_router_rejects_wrong_selection_or_response(self):
        base = dict(
            target="router", logical_model="step5", requested_model="stepthesis/step5",
            native_model="custom-step-5", router_model="stepthesis/step5",
            selected_model="step5", selected_decision="step5-static",
            response_model="custom-step-5", response_path="upstream",
            expected_selected_model="step5", expected_decision="step5-static",
        )
        for patch in ({"selected_model": "step37-flash"}, {"response_model": "step-3.7-flash"}, {"response_path": "cache"}):
            result = validate_identity(**{**base, **patch})
            self.assertEqual(result["status"], "mismatch")

    def test_missing_identity_is_unverifiable(self):
        result = validate_identity(
            target="router", logical_model="step5", requested_model="stepthesis/step5",
            native_model="custom-step-5", router_model="stepthesis/step5",
            selected_model=None, selected_decision=None, response_model=None,
            response_path=None, expected_selected_model="step5", expected_decision="step5-static",
        )
        self.assertEqual(result["status"], "unverifiable")


if __name__ == "__main__":
    unittest.main()
