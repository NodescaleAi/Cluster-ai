import unittest

import torch

from train import make_eval_batches


class FixedEvaluationBatchTests(unittest.TestCase):
    def test_same_seed_produces_identical_validation_windows(self):
        source = torch.arange(100)
        first = make_eval_batches(source, 8, 3, 4, seed=123, device=torch.device("cpu"))
        second = make_eval_batches(source, 8, 3, 4, seed=123, device=torch.device("cpu"))
        for (x1, y1), (x2, y2) in zip(first, second):
            self.assertTrue(torch.equal(x1, x2))
            self.assertTrue(torch.equal(y1, y2))

    def test_different_seed_changes_validation_windows(self):
        source = torch.arange(100)
        first = make_eval_batches(source, 8, 3, 4, seed=123, device=torch.device("cpu"))
        second = make_eval_batches(source, 8, 3, 4, seed=124, device=torch.device("cpu"))
        self.assertFalse(torch.equal(first[0][0], second[0][0]))

    def test_rejects_invalid_validation_source(self):
        with self.assertRaises(ValueError):
            make_eval_batches(torch.arange(8), 8, 2, 2, 1, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
