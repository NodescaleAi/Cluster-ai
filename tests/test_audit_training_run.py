import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from audit_training_run import audit_training_run
from cluster_ai.checkpointing import stable_json_sha256


class TrainingRunAuditTests(unittest.TestCase):
    def test_valid_completed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text("original training corpus", encoding="utf-8")
            metrics = root / "metrics.csv"
            with metrics.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["step", "train_loss", "validation_loss", "learning_rate"])
                writer.writeheader()
                writer.writerow({"step": 0, "train_loss": 1.2, "validation_loss": 1.3, "learning_rate": 0.001})
                writer.writerow({"step": 9, "train_loss": 0.8, "validation_loss": 0.9, "learning_rate": 0.0001})
            files = {}
            for label in ("best_checkpoint", "final_checkpoint"):
                path = root / (label + ".pt")
                path.write_bytes(label.encode())
                files[label] = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            manifest = {
                "schema_version": 1, "status": "completed", "completed_steps": 10, "max_steps": 10,
                "corpus_path": str(corpus), "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                "metrics_file": "metrics.csv", "training_config": {}, "training_config_sha256": stable_json_sha256({}),
                "model_config_sha256": "x", "tokenizer_sha256": "x", "files": files,
            }
            manifest_path = root / "training_run.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            report = audit_training_run(manifest_path)
            self.assertEqual(report["integrity_check"], "passed")
            self.assertEqual(report["metrics_rows"], 2)


    def test_rejects_modified_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text("stable corpus", encoding="utf-8")
            metrics = root / "metrics.csv"
            metrics.write_text("step,train_loss,validation_loss,learning_rate\n0,1.0,1.1,0.001\n", encoding="utf-8")
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"original checkpoint")
            manifest = {
                "schema_version": 1, "status": "running", "completed_steps": 1, "max_steps": 2,
                "corpus_path": str(corpus), "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                "metrics_file": "metrics.csv", "training_config": {},
                "training_config_sha256": stable_json_sha256({}),
                "model_config_sha256": "x", "tokenizer_sha256": "x",
                "files": {"best_checkpoint": {
                    "path": checkpoint.name,
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }},
            }
            manifest_path = root / "training_run.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            checkpoint.write_bytes(b"tampered checkpoint")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                audit_training_run(manifest_path)

    def test_rejects_non_finite_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text("corpus", encoding="utf-8")
            (root / "metrics.csv").write_text(
                "step,train_loss,validation_loss,learning_rate\n0,nan,1.0,0.001\n",
                encoding="utf-8",
            )
            manifest = {
                "schema_version": 1, "status": "running", "completed_steps": 1, "max_steps": 2,
                "corpus_path": str(corpus), "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                "metrics_file": "metrics.csv", "training_config": {},
                "training_config_sha256": stable_json_sha256({}),
                "model_config_sha256": "x", "tokenizer_sha256": "x", "files": {},
            }
            path = root / "training_run.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                audit_training_run(path)

    def test_rejects_artifact_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text("corpus", encoding="utf-8")
            (root / "metrics.csv").write_text(
                "step,train_loss,validation_loss,learning_rate\n",
                encoding="utf-8",
            )
            manifest = {
                "schema_version": 1, "status": "running", "completed_steps": 0, "max_steps": 2,
                "corpus_path": str(corpus), "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
                "metrics_file": "metrics.csv", "training_config": {},
                "training_config_sha256": stable_json_sha256({}),
                "model_config_sha256": "x", "tokenizer_sha256": "x",
                "files": {"escape": {"path": "../outside.bin", "sha256": "0" * 64}},
            }
            path = root / "training_run.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                audit_training_run(path)

    def test_rejects_modified_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            corpus.write_text("changed", encoding="utf-8")
            manifest = {
                "schema_version": 1, "status": "running", "completed_steps": 0, "max_steps": 10,
                "corpus_path": str(corpus), "corpus_sha256": "0" * 64,
                "metrics_file": "metrics.csv", "training_config": {}, "training_config_sha256": stable_json_sha256({}),
                "model_config_sha256": "x", "tokenizer_sha256": "x", "files": {},
            }
            (root / "metrics.csv").write_text("step,train_loss,validation_loss,learning_rate\n", encoding="utf-8")
            path = root / "training_run.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corpus"):
                audit_training_run(path)


if __name__ == "__main__":
    unittest.main()
