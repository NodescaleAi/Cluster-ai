import tempfile
import unittest
from pathlib import Path

import torch

from cluster_ai.checkpointing import (
    atomic_torch_save,
    checkpoint_metadata,
    load_checkpoint,
    validate_checkpoint_payload,
)


class CheckpointLifecycleTests(unittest.TestCase):
    def payload(self):
        config = {"vocab_size": 256, "block_size": 8, "n_embd": 8, "n_head": 2, "n_layer": 1, "dropout": 0.0}
        tokenizer = {"type": "utf8_byte", "vocab_size": 256}
        return {
            "model_state_dict": {"weight": torch.ones(2)},
            "model_config": config,
            "tokenizer": tokenizer,
            "parameter_count": 2,
            "checkpoint_metadata": checkpoint_metadata(config, tokenizer),
        }

    def test_atomic_round_trip_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            atomic_torch_save(self.payload(), path)
            loaded = load_checkpoint(path)
            self.assertEqual(loaded["checkpoint_metadata"]["schema_version"], 1)

    def test_refuses_overwrite_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            atomic_torch_save(self.payload(), path)
            with self.assertRaises(FileExistsError):
                atomic_torch_save(self.payload(), path)

    def test_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            atomic_torch_save(self.payload(), path)
            replacement = self.payload()
            replacement["parameter_count"] = 3
            atomic_torch_save(replacement, path, overwrite=True)
            self.assertEqual(load_checkpoint(path)["parameter_count"], 3)

    def test_rejects_tampered_model_config(self):
        payload = self.payload()
        payload["model_config"]["block_size"] = 16
        with self.assertRaisesRegex(ValueError, "model_config_sha256"):
            validate_checkpoint_payload(payload)

    def test_accepts_legacy_payload_without_metadata(self):
        payload = self.payload()
        payload.pop("checkpoint_metadata")
        self.assertIs(validate_checkpoint_payload(payload), payload)


if __name__ == "__main__":
    unittest.main()
