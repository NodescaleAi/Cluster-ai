import unittest

from cluster_ai.schedule import cosine_warmup_learning_rate


class CosineWarmupScheduleTests(unittest.TestCase):
    def test_warmup_is_linear_and_decay_is_bounded(self):
        rates = [
            cosine_warmup_learning_rate(
                step, total_steps=10, base_learning_rate=1.0,
                warmup_steps=2, min_lr_ratio=0.1,
            )
            for step in range(10)
        ]
        self.assertEqual(rates[0], 0.5)
        self.assertEqual(rates[1], 1.0)
        self.assertAlmostEqual(rates[2], 1.0)
        self.assertTrue(all(0.1 <= rate <= 1.0 for rate in rates))
        self.assertLess(rates[-1], rates[2])
        self.assertAlmostEqual(
            cosine_warmup_learning_rate(
                10, total_steps=10, base_learning_rate=1.0,
                warmup_steps=2, min_lr_ratio=0.1,
            ),
            0.1,
        )

    def test_no_warmup_starts_at_base_rate(self):
        self.assertEqual(
            cosine_warmup_learning_rate(
                0, total_steps=5, base_learning_rate=0.01,
            ),
            0.01,
        )

    def test_invalid_steps_and_settings_are_rejected(self):
        invalid = [
            ({"step": -1}, "step"),
            ({"step": 1.5}, "step"),
            ({"total_steps": 0}, "total_steps"),
            ({"warmup_steps": -1}, "warmup_steps"),
            ({"warmup_steps": 6, "total_steps": 5}, "warmup_steps"),
            ({"base_learning_rate": 0}, "base_learning_rate"),
            ({"min_lr_ratio": 0}, "min_lr_ratio"),
            ({"min_lr_ratio": 1.1}, "min_lr_ratio"),
            ({"base_learning_rate": float("nan")}, "base_learning_rate"),
        ]
        for changes, field in invalid:
            settings = {
                "step": 0, "total_steps": 5, "base_learning_rate": 0.01,
                "warmup_steps": 0, "min_lr_ratio": 0.1,
            }
            settings.update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, field):
                cosine_warmup_learning_rate(**settings)


if __name__ == "__main__":
    unittest.main()
