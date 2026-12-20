import unittest

from cluster_ai.training_config import validate_training_config


BASE = {
    "seed": 42, "data_path": "data.txt", "output_dir": "out",
    "train_split": 0.9, "batch_size": 4, "block_size": 32,
    "max_steps": 100, "eval_interval": 10, "eval_batches": 2,
    "learning_rate": 0.0003, "weight_decay": 0.1, "grad_clip": 1.0,
    "n_embd": 32, "n_head": 4, "n_layer": 2, "dropout": 0.1,
    "warmup_steps": 10, "min_lr_ratio": 0.1,
}


class TrainingConfigValidationTests(unittest.TestCase):
    def test_accepts_small_and_native_style_configs(self):
        self.assertEqual(validate_training_config(dict(BASE)), BASE)

    def test_rejects_missing_fields(self):
        config = dict(BASE)
        del config["learning_rate"]
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            validate_training_config(config)

    def test_rejects_invalid_train_split(self):
        for split in (0, 1, -0.1, 1.1):
            config = dict(BASE, train_split=split)
            with self.subTest(split=split), self.assertRaises(ValueError):
                validate_training_config(config)

    def test_rejects_non_finite_and_boolean_numbers(self):
        for value in (float("nan"), float("inf"), True):
            config = dict(BASE, learning_rate=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_training_config(config)

    def test_rejects_incompatible_attention_dimensions(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_training_config(dict(BASE, n_embd=30, n_head=4))

    def test_rejects_invalid_dropout_and_lr(self):
        for changes in ({"dropout": 1.0}, {"learning_rate": 0}, {"grad_clip": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_training_config(dict(BASE, **changes))

    def test_rejects_boolean_integer(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            validate_training_config(dict(BASE, batch_size=True))


if __name__ == "__main__":
    unittest.main()
