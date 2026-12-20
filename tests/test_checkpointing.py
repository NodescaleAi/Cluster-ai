import tempfile
import unittest
from pathlib import Path

import torch

from cluster_ai.checkpointing import (
    atomic_torch_save,
    capture_rng_state,
    checkpoint_metadata,
    restore_rng_state,
    stable_json_sha256,
    validate_resume_payload,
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

    def test_resume_payload_requires_exact_run_identity(self):
        config = {"vocab_size": 256, "block_size": 8}
        tokenizer = {"type": "utf8_byte", "vocab_size": 256}
        training = {"seed": 42, "max_steps": 10}
        corpus_hash = "a" * 64
        payload = {
            "resume_schema_version": 1,
            "resume_metadata": {
                "model_config_sha256": stable_json_sha256(config),
                "tokenizer_sha256": stable_json_sha256(tokenizer),
                "training_config_sha256": stable_json_sha256(training),
                "corpus_sha256": corpus_hash,
            },
            "model_state_dict": {},
            "optimizer_state_dict": {},
            "next_step": 4,
            "rng_state": capture_rng_state(),
        }
        validate_resume_payload(
            payload, model_config=config, tokenizer_config=tokenizer,
            training_config=training, corpus_sha256=corpus_hash,
        )
        with self.assertRaisesRegex(ValueError, "corpus_sha256"):
            validate_resume_payload(
                payload, model_config=config, tokenizer_config=tokenizer,
                training_config=training, corpus_sha256="b" * 64,
            )

    def test_rejects_invalid_resume_step(self):
        model_config = {"vocab_size": 256}
        tokenizer_config = {"type": "utf8_byte"}
        training_config = {"max_steps": 2}
        payload = {
            "resume_schema_version": 1,
            "resume_metadata": {
                "model_config_sha256": stable_json_sha256(model_config),
                "tokenizer_sha256": stable_json_sha256(tokenizer_config),
                "training_config_sha256": stable_json_sha256(training_config),
                "corpus_sha256": "x",
            },
            "model_state_dict": {}, "optimizer_state_dict": {},
            "next_step": -1, "rng_state": {},
        }
        with self.assertRaisesRegex(ValueError, "next_step"):
            validate_resume_payload(
                payload, model_config=model_config, tokenizer_config=tokenizer_config,
                training_config=training_config, corpus_sha256="x",
            )

    def test_rng_state_round_trip(self):
        import random
        random.seed(123)
        torch.manual_seed(123)
        state = capture_rng_state()
        expected_python = random.random()
        expected_torch = torch.rand(1)
        restore_rng_state(state)
        self.assertEqual(random.random(), expected_python)
        self.assertTrue(torch.equal(torch.rand(1), expected_torch))

    def test_accepts_legacy_payload_without_metadata(self):
        payload = self.payload()
        payload.pop("checkpoint_metadata")
        self.assertIs(validate_checkpoint_payload(payload), payload)


if __name__ == "__main__":
    unittest.main()
