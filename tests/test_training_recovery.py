"""End-to-end recovery checks using synthetic text only (never native training data)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TrainingRecoveryIntegrationTests(unittest.TestCase):
    def test_tiny_synthetic_run_resume_and_manifest_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            corpus = work / "synthetic.txt"
            # Repeated neutral text is test input only; it is not added to project data.
            corpus.write_text(("synthetic recovery test text. " * 80), encoding="utf-8")
            output = work / "run"
            config = {
                "seed": 17,
                "data_path": str(corpus),
                "output_dir": str(output),
                "train_split": 0.8,
                "batch_size": 2,
                "block_size": 8,
                "max_steps": 2,
                "eval_interval": 1,
                "eval_batches": 1,
                "warmup_steps": 0,
                "min_lr_ratio": 0.1,
                "learning_rate": 0.001,
                "weight_decay": 0.0,
                "grad_clip": 1.0,
                "n_embd": 8,
                "n_head": 2,
                "n_layer": 1,
                "dropout": 0.0,
            }
            config_path = work / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            def run(*args):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "train.py"), "--config", str(config_path), *args],
                    cwd=ROOT, text=True, capture_output=True,
                )
                if result.returncode:
                    self.fail("Training command failed.\\nSTDOUT:\\n" + result.stdout + "\\nSTDERR:\\n" + result.stderr)
                return result

            first = run()
            self.assertIn("Training finished", first.stdout)
            resume_checkpoint = output / "cluster_ai_resume.pt"
            self.assertTrue(resume_checkpoint.is_file())

            resumed = run("--resume", str(resume_checkpoint))
            self.assertIn("Training finished", resumed.stdout)

            audit_path = work / "audit.json"
            audited = subprocess.run(
                [
                    sys.executable, str(ROOT / "audit_training_run.py"),
                    "--manifest", str(output / "training_run.json"),
                    "--output", str(audit_path),
                ],
                cwd=ROOT, text=True, capture_output=True, check=True,
            )
            report = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(report["integrity_check"], "passed")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["completed_steps"], 2)
            self.assertEqual(report["max_steps"], 2)
            manifest = json.loads((output / "training_run.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["resume_count"], 1)
            self.assertEqual(manifest["status"], "completed")


if __name__ == "__main__":
    unittest.main()
