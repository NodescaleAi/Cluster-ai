import tempfile
import unittest
from pathlib import Path

import torch

from cluster_ai.checkpointing import (
    atomic_torch_save,
    _rename_noreplace,
    capture_rng_state,
    checkpoint_metadata,
    restore_rng_state,
    stable_json_sha256,
    validate_resume_payload,
    load_checkpoint,
    validate_checkpoint_payload,
    resolve_checkpoint,
)


class UnsafeCheckpointPayload:
    pass


class CheckpointLifecycleTests(unittest.TestCase):
    def test_best_final_and_latest_checkpoint_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in ("cluster_ai_best.pt", "cluster_ai.pt"):
                (root / filename).write_bytes(b"checkpoint")
            self.assertEqual(resolve_checkpoint(root, "best").name, "cluster_ai_best.pt")
            self.assertEqual(resolve_checkpoint(root, "final").name, "cluster_ai.pt")
            self.assertEqual(resolve_checkpoint(root, "latest").name, "cluster_ai.pt")

    def test_untrusted_checkpoint_pickle_is_rejected_by_safe_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "untrusted.pt"
            torch.save(UnsafeCheckpointPayload(), path)
            with self.assertRaisesRegex(ValueError, "safely decoded"):
                load_checkpoint(path)

    def test_checkpoint_selection_rejects_unknown_and_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "best, final, or latest"):
                resolve_checkpoint(directory, "unknown")
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint(directory, "best")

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

    def test_atomic_no_replace_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "checkpoint.tmp"
            destination = Path(directory) / "model.pt"
            source.write_bytes(b"new checkpoint")
            destination.write_bytes(b"existing checkpoint")

            with self.assertRaises(FileExistsError):
                _rename_noreplace(source, destination)

            self.assertEqual(destination.read_bytes(), b"existing checkpoint")
            self.assertEqual(source.read_bytes(), b"new checkpoint")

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

    def test_resume_compatibility_matrix_rejects_each_changed_identity(self):
        model_config = {"vocab_size": 256, "block_size": 8}
        tokenizer = {"type": "utf8_byte", "vocab_size": 256}
        training = {"seed": 42, "max_steps": 10}
        corpus_hash = "a" * 64
        payload = {
            "resume_schema_version": 1,
            "resume_metadata": {
                "model_config_sha256": stable_json_sha256(model_config),
                "tokenizer_sha256": stable_json_sha256(tokenizer),
                "training_config_sha256": stable_json_sha256(training),
                "corpus_sha256": corpus_hash,
            },
            "model_state_dict": {},
            "optimizer_state_dict": {},
            "next_step": 4,
            "rng_state": capture_rng_state(),
        }
        incompatible = (
            ("model_config", {"vocab_size": 256, "block_size": 16}, tokenizer, training, corpus_hash, "model_config_sha256"),
            ("tokenizer", model_config, {"type": "utf8_byte", "vocab_size": 128}, training, corpus_hash, "tokenizer_sha256"),
            ("training_config", model_config, tokenizer, {"seed": 42, "max_steps": 11}, corpus_hash, "training_config_sha256"),
            ("corpus", model_config, tokenizer, training, "b" * 64, "corpus_sha256"),
        )
        for label, changed_model, changed_tokenizer, changed_training, changed_corpus, message in incompatible:
            with self.subTest(identity=label):
                with self.assertRaisesRegex(ValueError, message):
                    validate_resume_payload(
                        payload,
                        model_config=changed_model,
                        tokenizer_config=changed_tokenizer,
                        training_config=changed_training,
                        corpus_sha256=changed_corpus,
                    )

    def test_failed_atomic_checkpoint_write_preserves_previous_checkpoint(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            original = self.payload()
            atomic_torch_save(original, path)
            original_bytes = path.read_bytes()
            replacement = self.payload()
            replacement["parameter_count"] = 99
            with patch("cluster_ai.checkpointing.torch.save", side_effect=OSError("simulated disk failure")):
                with self.assertRaisesRegex(OSError, "simulated disk failure"):
                    atomic_torch_save(replacement, path, overwrite=True)
            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(load_checkpoint(path)["parameter_count"], 2)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_failed_atomic_manifest_replace_keeps_previous_manifest(self):
        import json
        from unittest.mock import patch
        from cluster_ai.checkpointing import atomic_json_save

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            atomic_json_save({"status": "running", "step": 3}, path)
            original = path.read_text(encoding="utf-8")
            with patch("cluster_ai.checkpointing.os.replace", side_effect=OSError("simulated replace failure")):
                with self.assertRaisesRegex(OSError, "simulated replace failure"):
                    atomic_json_save({"status": "completed", "step": 10}, path)
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["step"], 3)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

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


    def test_model_serialization_preserves_architecture_and_outputs(self):
        from cluster_ai.model import ClusterLanguageModel

        config = {
            "vocab_size": 64, "block_size": 8, "n_embd": 16,
            "n_head": 4, "n_layer": 2, "dropout": 0.0,
        }
        torch.manual_seed(1234)
        original = ClusterLanguageModel(**config).eval()
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            expected, _ = original(tokens)

        tokenizer = {"type": "utf8_byte", "vocab_size": 256}
        payload = {
            "model_state_dict": original.state_dict(),
            "model_config": config,
            "tokenizer": tokenizer,
            "parameter_count": sum(p.numel() for p in original.parameters()),
            "checkpoint_metadata": checkpoint_metadata(config, tokenizer),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roundtrip.pt"
            atomic_torch_save(payload, path)
            loaded = load_checkpoint(path)
        restored = ClusterLanguageModel(**loaded["model_config"]).eval()
        restored.load_state_dict(loaded["model_state_dict"], strict=True)
        with torch.no_grad():
            actual, _ = restored(tokens)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(
            sum(p.numel() for p in restored.parameters()),
            loaded["parameter_count"],
        )


if __name__ == "__main__":
    unittest.main()
