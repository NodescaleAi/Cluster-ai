import unittest

from cluster_ai.early_stopping import EarlyStopping


class EarlyStoppingTests(unittest.TestCase):
    def test_improvement_resets_patience(self):
        stopper = EarlyStopping(patience=2, min_delta=0.1)
        self.assertFalse(stopper.update(1.0))
        self.assertFalse(stopper.update(0.95))
        self.assertEqual(stopper.bad_evaluations, 1)
        self.assertFalse(stopper.update(0.8))
        self.assertEqual(stopper.bad_evaluations, 0)

    def test_stops_after_exact_patience(self):
        stopper = EarlyStopping(patience=2)
        self.assertFalse(stopper.update(1.0))
        self.assertFalse(stopper.update(1.0))
        self.assertTrue(stopper.update(1.0))
        self.assertTrue(stopper.stopped)
        self.assertTrue(stopper.update(0.5))

    def test_rejects_invalid_configuration_and_metrics(self):
        for patience in (0, -1, True, 1.5):
            with self.subTest(patience=patience):
                with self.assertRaises(ValueError):
                    EarlyStopping(patience)
        for delta in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(delta=delta):
                with self.assertRaises(ValueError):
                    EarlyStopping(2, delta)
        stopper = EarlyStopping(2)
        for metric in (float("nan"), float("inf"), True, "1.0"):
            with self.subTest(metric=metric):
                with self.assertRaises(ValueError):
                    stopper.update(metric)


if __name__ == "__main__":
    unittest.main()
