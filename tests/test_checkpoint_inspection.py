import tempfile
import unittest
from pathlib import Path

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from inspect_checkpoint import inspect_checkpoint


class CheckpointInspectionTests(unittest.TestCase):
    def test_loads_checkpoint_and_generates_project_language_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            config = {
                "vocab_size": 256,
                "block_size": 32,
                "n_embd": 16,
                "n_head": 4,
                "n_layer": 1,
                "dropout": 0.0,
            }
            model = ClusterLanguageModel(**config)
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_config": config,
                "tokenizer": ByteTokenizer().to_dict(),
                "validation_loss": 2.5,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "step": 9,
                "optimizer_steps_completed": 10,
            }
            torch.save(checkpoint, path)
            report = inspect_checkpoint(path, max_new_tokens=4)
            self.assertEqual(report["optimizer_steps_completed"], 10)
            self.assertEqual(report["parameter_count"], checkpoint["parameter_count"])
            self.assertEqual(set(report["samples"]), {"en", "hi", "hinglish"})
            self.assertTrue(report["samples_are_diagnostic_only"])

    def test_rejects_non_finite_validation_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            config = {"vocab_size": 256, "block_size": 8, "n_embd": 8, "n_head": 2, "n_layer": 1, "dropout": 0.0}
            model = ClusterLanguageModel(**config)
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": config,
                "tokenizer": ByteTokenizer().to_dict(),
                "validation_loss": float("nan"),
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }, path)
            with self.assertRaises(ValueError):
                inspect_checkpoint(path)

    def test_rejects_negative_sample_length(self):
        with self.assertRaises(ValueError):
            inspect_checkpoint(Path("not-used.pt"), max_new_tokens=-1)


if __name__ == "__main__":
    unittest.main()
