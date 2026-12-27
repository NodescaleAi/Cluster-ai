import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from cluster_ai.training import clip_gradients
from train_sft import batch_from_windows, encode_record, ensure_disjoint_splits, evaluate, load_records, make_windows, run_training, validate_sft_config


def approved_record(index):
    return {
        "metadata": {
            "dataset_id": "cluster-native-v1",
            "example_id": f"sft-test-{index:03d}",
            "source": "Original seed conversation authored specifically for the Cluster AI project",
            "author": "SFT unit test fixture",
            "license": "CC0-1.0",
            "permission_basis": "created_by_contributor",
            "review_status": "approved",
            "language": "en",
            "topic_tags": ["unit_testing"],
            "topic_tag_status": "human_reviewed",
            "review_checklist": {
                "topic_tags": True, "correctness": True, "privacy": True,
                "safety": True, "language_quality": True, "rights": True,
            },
            "review_audit": {
                "reviewer_alias": "unit_test_reviewer",
                "reviewed_at_utc": "2026-12-21T00:00:00Z",
                "decision": "approve",
                "decision_reason": "Synthetic test fixture with no external data.",
            },
        },
        "messages": [
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


class SFTTrainingTests(unittest.TestCase):

    def test_sft_loader_rejects_pending_rights_even_when_record_says_approved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pending.jsonl"
            record = approved_record(99)
            record["metadata"]["license"] = "Rights decision pending"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not approved and rights-cleared"):
                load_records(path)

    def test_sft_loader_accepts_native_record_with_complete_review_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "approved.jsonl"
            path.write_text(json.dumps(approved_record(100)) + "\n", encoding="utf-8")
            self.assertEqual(len(load_records(path)), 1)

    def test_sft_config_accepts_valid_settings(self):
        config = {
            "batch_size": 4, "max_steps": 20, "eval_interval": 5,
            "learning_rate": 1e-4, "weight_decay": 0.01, "grad_clip": 1.0,
        }
        self.assertIs(validate_sft_config(config), config)

    def test_sft_config_rejects_invalid_values(self):
        base = {
            "batch_size": 4, "max_steps": 20, "eval_interval": 5,
            "learning_rate": 1e-4, "weight_decay": 0.01, "grad_clip": 1.0,
        }
        for field, value in (
            ("batch_size", 0), ("max_steps", True), ("eval_interval", -1),
            ("learning_rate", float("nan")), ("learning_rate", 0),
            ("weight_decay", -0.1), ("grad_clip", float("inf")),
        ):
            candidate = dict(base)
            candidate[field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    validate_sft_config(candidate)

    def test_sft_config_validates_optional_early_stopping(self):
        base = {
            "batch_size": 4, "max_steps": 20, "eval_interval": 5,
            "learning_rate": 1e-4, "weight_decay": 0.01, "grad_clip": 1.0,
        }
        valid = dict(base, early_stopping_patience=3, early_stopping_min_delta=0.01)
        self.assertIs(validate_sft_config(valid), valid)
        for extra in (
            {"early_stopping_patience": 0},
            {"early_stopping_patience": True},
            {"early_stopping_min_delta": 0.1},
            {"early_stopping_patience": 2, "early_stopping_min_delta": -0.1},
        ):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    validate_sft_config(dict(base, **extra))

    def test_sft_config_requires_object(self):
        with self.assertRaisesRegex(ValueError, "JSON object"):
            validate_sft_config([])

    def test_rejects_same_conversation_in_train_and_validation(self):
        record = approved_record(1)
        with self.assertRaisesRegex(ValueError, "conversation-level leakage"):
            ensure_disjoint_splits([record], [dict(record)])

    def test_allows_disjoint_conversations(self):
        ensure_disjoint_splits([approved_record(1)], [approved_record(2)])

    def test_only_assistant_content_and_end_marker_are_targets(self):
        record = approved_record(1)
        tokenizer = ByteTokenizer()
        tokens, mask = encode_record(record, tokenizer)
        decoded = tokenizer.decode(tokens)
        user_start = decoded.index("Question 1?")
        assistant_start = decoded.index("Answer 1.")
        end_start = decoded.index("### End:")
        self.assertFalse(any(mask[user_start:user_start + len("Question 1?")]))
        self.assertTrue(all(mask[assistant_start:assistant_start + len("Answer 1.")]))
        self.assertTrue(all(mask[end_start:end_start + len("### End:")]))
        self.assertFalse(any(mask[:user_start]))

    def test_windows_have_targets_and_do_not_exceed_block_size(self):
        windows = make_windows([approved_record(2)], ByteTokenizer(), 16)
        self.assertTrue(windows)
        for x, labels, _ in windows:
            self.assertEqual(len(x), 16)
            self.assertEqual(len(labels), 16)
            self.assertTrue(any(value != -100 for value in labels))

    def test_overlapping_windows_preserve_prompt_context_for_reply_chunks(self):
        record = approved_record(21)
        record["messages"][0]["content"] = "What is the answer?"
        record["messages"][1]["content"] = "This is a deliberately longer answer " * 5
        tokenizer = ByteTokenizer()
        tokens, target_mask = encode_record(record, tokenizer)
        windows = make_windows([record], tokenizer, 64)
        self.assertTrue(windows)

        # Overlap must not duplicate or drop supervised assistant target bytes.
        supervised_count = sum(
            sum(label != -100 for label in labels)
            for _, labels, _ in windows
        )
        self.assertEqual(supervised_count, sum(target_mask[1:]))

        # At least one reply-training window must still contain the original
        # user prompt and assistant role prefix in its conditioning context.
        conditioned_replies = [
            tokenizer.decode([token for token in x if token != 0])
            for x, labels, _ in windows
            if any(label != -100 for label in labels)
        ]
        self.assertTrue(any("What is the answer?" in value and "### Assistant:" in value
                            for value in conditioned_replies))

    def test_batch_builder_rejects_empty_invalid_and_malformed_windows(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            batch_from_windows([], [0], "cpu")
        windows = [([1, 2], [2, -100], 0)]
        with self.assertRaisesRegex(ValueError, "non-empty"):
            batch_from_windows(windows, [], "cpu")
        with self.assertRaisesRegex(ValueError, "outside"):
            batch_from_windows(windows, [1], "cpu")
        with self.assertRaisesRegex(ValueError, "same non-zero length"):
            batch_from_windows([([1, 2], [2], 0)], [0], "cpu")
        with self.assertRaisesRegex(ValueError, "no assistant target"):
            batch_from_windows([([1, 2], [-100, -100], 0)], [0], "cpu")

    def test_batch_builder_returns_long_tensors_with_valid_shapes(self):
        x, y = batch_from_windows([
            ([1, 2, 3], [-100, 2, 3], 0),
            ([4, 5, 6], [5, -100, 6], 1),
        ], [0, 1], "cpu")
        self.assertEqual(tuple(x.shape), (2, 3))
        self.assertEqual(tuple(y.shape), (2, 3))
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)

    def test_validation_preserves_model_mode_and_parameters(self):
        model_config = {
            "vocab_size": 256, "block_size": 16, "n_embd": 8,
            "n_head": 2, "n_layer": 1, "dropout": 0.2,
        }
        model = ClusterLanguageModel(**model_config)
        windows = make_windows([approved_record(8)], ByteTokenizer(), 16)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        model.train()
        loss, target_count = evaluate(model, windows, 2, torch.device("cpu"))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater(target_count, 0)
        self.assertTrue(model.training)
        for current, original in zip(model.parameters(), before):
            self.assertTrue(torch.equal(current, original))
        model.eval()
        evaluate(model, windows, 2, torch.device("cpu"))
        self.assertFalse(model.training)

    def test_validation_restores_mode_after_error(self):
        model = ClusterLanguageModel(
            vocab_size=256, block_size=16, n_embd=8, n_head=2, n_layer=1,
        )
        model.train()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            evaluate(model, [], 0, torch.device("cpu"))
        self.assertTrue(model.training)

    def test_failed_sft_run_does_not_replace_published_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_config = {
                "vocab_size": 256, "block_size": 64, "n_embd": 8,
                "n_head": 2, "n_layer": 1, "dropout": 0.0,
            }
            model = ClusterLanguageModel(**model_config)
            base_path = root / "base.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "tokenizer": ByteTokenizer().to_dict(),
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            }, base_path)
            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            train_path.write_text("".join(json.dumps(approved_record(i)) + "\n" for i in range(4)), encoding="utf-8")
            validation_path.write_text("".join(json.dumps(approved_record(i + 10)) + "\n" for i in range(2)), encoding="utf-8")
            config_path = root / "sft.json"
            config_path.write_text(json.dumps({
                "batch_size": 2, "max_steps": 1, "learning_rate": 0.0001,
                "weight_decay": 0.0, "grad_clip": 1.0, "eval_interval": 1,
            }), encoding="utf-8")
            output = root / "output"
            output.mkdir()
            published_metrics = output / "sft_metrics.csv"
            published_metrics.write_text("previous successful run\n", encoding="utf-8")
            args = Namespace(
                config=config_path, init_checkpoint=base_path, train=train_path,
                validation=validation_path, output_dir=output, max_steps=None,
                seed=9, cpu=True,
            )
            with patch("train_sft.evaluate", side_effect=RuntimeError("synthetic validation failure")):
                with self.assertRaisesRegex(RuntimeError, "synthetic validation failure"):
                    run_training(args)
            self.assertEqual(published_metrics.read_text(encoding="utf-8"), "previous successful run\n")
            self.assertTrue((output / "sft_metrics.csv.tmp").is_file())

    def test_runs_tiny_cpu_sft_and_saves_updated_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_config = {
                "vocab_size": 256, "block_size": 64, "n_embd": 8,
                "n_head": 2, "n_layer": 1, "dropout": 0.0,
            }
            model = ClusterLanguageModel(**model_config)
            base_path = root / "base.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "tokenizer": ByteTokenizer().to_dict(),
                "validation_loss": 5.0,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "optimizer_steps_completed": 12,
            }, base_path)

            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            train_path.write_text("".join(json.dumps(approved_record(i)) + "\n" for i in range(4)), encoding="utf-8")
            validation_path.write_text("".join(json.dumps(approved_record(i + 10)) + "\n" for i in range(2)), encoding="utf-8")
            config_path = root / "sft.json"
            config_path.write_text(json.dumps({
                "batch_size": 2, "max_steps": 2, "learning_rate": 0.0001,
                "weight_decay": 0.0, "grad_clip": 1.0, "eval_interval": 1,
            }), encoding="utf-8")
            output = root / "output"
            args = Namespace(
                config=config_path, init_checkpoint=base_path, train=train_path,
                validation=validation_path, output_dir=output, max_steps=None,
                seed=9, cpu=True,
            )
            with patch("train_sft.clip_gradients", wraps=clip_gradients) as clipping:
                report = run_training(args)
            self.assertEqual(clipping.call_count, 2)
            self.assertTrue(all(call.args[1] == 1.0 for call in clipping.call_args_list))
            self.assertEqual(report["optimizer_steps_completed"], 2)
            self.assertEqual(report["run_state"], "completed")
            self.assertEqual(report["run_state_history"], [
                "created", "training", "validating", "training",
                "validating", "training", "completed",
            ])
            self.assertTrue((output / "cluster_ai_sft.pt").is_file())
            self.assertTrue((output / "cluster_ai_sft_best.pt").is_file())
            self.assertTrue((output / "sft_metrics.csv").is_file())
            saved = torch.load(output / "cluster_ai_sft.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["sft"]["stage"], "assistant_token_masked_supervised_finetuning")
            self.assertEqual(saved["sft"]["optimizer_steps_completed"], 2)
            self.assertTrue(torch.isfinite(torch.tensor(saved["sft"]["best_validation_loss"])))


if __name__ == "__main__":
    unittest.main()
