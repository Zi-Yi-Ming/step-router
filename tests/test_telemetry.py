from __future__ import annotations

import unittest

from step_router.telemetry import extract_usage_metrics, flatten_usage_keys


class TelemetryTests(unittest.TestCase):
    def test_cached_and_reasoning_tokens(self):
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 30,
            "total_tokens": 130,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens_details": {"reasoning_tokens": 12},
        }
        metrics = extract_usage_metrics(usage)
        self.assertEqual(metrics["cached_tokens"], 40)
        self.assertEqual(metrics["reasoning_tokens"], 12)
        self.assertEqual(metrics["uncached_tokens"], 60)
        self.assertIn("prompt_tokens_details.cached_tokens", flatten_usage_keys(usage))

    def test_missing_fields_stay_none(self):
        metrics = extract_usage_metrics({"prompt_tokens": 100})
        self.assertIsNone(metrics["cached_tokens"])
        self.assertIsNone(metrics["reasoning_tokens"])
        self.assertIsNone(metrics["uncached_tokens"])

    def test_invalid_cached_tokens_are_rejected(self):
        for value in (-1, 101, False):
            metrics = extract_usage_metrics({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": value}})
            self.assertIsNone(metrics["cached_tokens"])


if __name__ == "__main__":
    unittest.main()
