import math
import unittest

import torch
from torch import nn

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.model_diagnostics import count_parameters, initialization_report


class ModelDiagnosticsTests(unittest.TestCase):
    def test_parameter_count_matches_torch_module_counts(self):
        model = ClusterLanguageModel(
            vocab_size=64, block_size=8, n_embd=16, n_head=4, n_layer=2, dropout=0.0
        )
        report = initialization_report(model)
        self.assertEqual(count_parameters(model), sum(p.numel() for p in model.parameters()))
        self.assertEqual(report["parameter_count"], count_parameters(model))
        self.assertEqual(
            report["trainable_parameter_count"],
            count_parameters(model, trainable_only=True),
        )

    def test_report_contains_finite_per_tensor_statistics(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
        report = initialization_report(model)
        self.assertTrue(report["all_parameters_finite"])
        self.assertEqual(len(report["parameter_tensors"]), len(list(model.parameters())))
        for item in report["parameter_tensors"]:
            self.assertTrue(item["finite"])
            self.assertEqual(item["numel"], math.prod(item["shape"]))
            self.assertTrue(torch.isfinite(torch.tensor([
                item["mean"], item["std"], item["min"], item["max"]
            ])).all())

    def test_non_finite_parameters_are_reported(self):
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        report = initialization_report(model)
        self.assertFalse(report["all_parameters_finite"])
        self.assertFalse(next(item for item in report["parameter_tensors"] if item["name"] == "weight")["finite"])

    def test_rejects_non_module_inputs(self):
        with self.assertRaises(TypeError):
            count_parameters(object())
        with self.assertRaises(TypeError):
            initialization_report(object())


if __name__ == "__main__":
    unittest.main()
