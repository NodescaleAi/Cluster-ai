import unittest

import torch

from cluster_ai.training import clip_gradients


class GradientClippingTests(unittest.TestCase):
    def test_clips_global_gradient_norm(self):
        parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        parameter.grad = torch.tensor([3.0, 4.0])
        original_norm = clip_gradients([parameter], 1.0)
        self.assertAlmostEqual(original_norm, 5.0, places=5)
        self.assertLessEqual(float(parameter.grad.norm()), 1.00001)

    def test_leaves_gradients_unchanged_below_limit(self):
        parameter = torch.nn.Parameter(torch.tensor([0.3, 0.4]))
        original = torch.tensor([0.3, 0.4])
        parameter.grad = original.clone()
        original_norm = clip_gradients([parameter], 1.0)
        self.assertAlmostEqual(original_norm, 0.5, places=5)
        self.assertTrue(torch.equal(parameter.grad, original))

    def test_rejects_invalid_limits(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        parameter.grad = torch.ones_like(parameter)
        for value in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                clip_gradients([parameter], value)

    def test_rejects_missing_gradients(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        with self.assertRaisesRegex(ValueError, "no parameter"):
            clip_gradients([parameter], 1.0)

    def test_rejects_non_finite_gradients(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        parameter.grad = torch.tensor([float("nan")])
        with self.assertRaises(FloatingPointError):
            clip_gradients([parameter], 1.0)


if __name__ == "__main__":
    unittest.main()
