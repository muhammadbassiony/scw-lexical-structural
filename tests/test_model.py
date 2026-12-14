import os
import time
import unittest
from unittest.mock import patch

from scw.model import ModelSettings, run_concurrently


class ExtraBodyTests(unittest.TestCase):
    def test_extra_body(self) -> None:
        reasoning_off = {"reasoning": {"effort": "none"}}
        cases = [
            # name, provider setting, OpenRouter fields sent
            ("unpinned: OpenRouter routes each call", None, reasoning_off),
            ("pinned: that provider only, with every parameter supported", "deepinfra",
             reasoning_off | {"provider": {"order": ["deepinfra"], "allow_fallbacks": False,
                                           "require_parameters": True}}),
        ]
        for name, provider, expected in cases:
            with self.subTest(name):
                settings = ModelSettings(name="m", tokenizer="t", temperature=0, seed=42, system_prompt="s",
                                         provider=provider)
                self.assertEqual(settings.extra_body(), expected)

    def test_old_run_settings_load(self) -> None:
        """run.json files written before the provider setting existed must still resume and rescore."""
        old = '{"name": "m", "tokenizer": "t", "temperature": 0, "seed": 42, "system_prompt": "s"}'
        settings = ModelSettings.model_validate_json(old)
        self.assertEqual(settings.seed, 42)
        self.assertIsNone(settings.provider)
        self.assertNotIn("service_tier", settings.extra_body())

    def test_study_settings_round_trip(self) -> None:
        env = {"MODEL_NAME": "gemma", "MODEL_TOKENIZER": "t", "PROVIDER": "primeintellect", "SERVICE_TIER": "flex"}
        with patch.dict(os.environ, env, clear=True):
            saved = ModelSettings.from_env().model_dump_json()
        settings = ModelSettings.model_validate_json(saved)
        self.assertIsNone(settings.seed)
        self.assertEqual(settings.temperature, 0)
        self.assertEqual(settings.extra_body(), {
            "reasoning": {"effort": "none"}, "service_tier": "flex",
            "provider": {"order": ["primeintellect"], "allow_fallbacks": False, "require_parameters": True},
        })


class RunConcurrentlyTests(unittest.TestCase):
    def test_every_item_once(self) -> None:
        cases = [
            # name, items, workers
            ("nothing to do", [], 4),
            ("fewer items than workers", [1, 2], 4),
            ("more items than workers", list(range(20)), 3),
        ]
        for name, items, workers in cases:
            with self.subTest(name):
                self.assertEqual(sorted(run_concurrently(lambda item: item * 10, items, workers)),
                                 [item * 10 for item in items])

    def test_leaving_early_cancels_queued_calls(self) -> None:
        """What Ctrl+C relies on: calls not yet started are dropped, not made after the run stopped."""
        started = []

        def slow(item: int) -> int:
            started.append(item)
            time.sleep(0.05)
            return item

        results = run_concurrently(slow, list(range(10)), workers=1)
        next(results)
        results.close()
        self.assertLessEqual(len(started), 2)  # the first call, and at most the one running when we left


if __name__ == "__main__":
    unittest.main()
