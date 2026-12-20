import unittest

from cluster_ai.training_state import TrainingState


class TrainingStateTests(unittest.TestCase):
    def test_valid_training_validation_completion_path(self):
        state = TrainingState()
        self.assertEqual(state.transition("training"), "training")
        self.assertEqual(state.transition("validating"), "validating")
        self.assertEqual(state.transition("training"), "training")
        self.assertEqual(state.transition("completed"), "completed")
        self.assertEqual(
            state.history,
            ["created", "training", "validating", "training", "completed"],
        )

    def test_rejects_illegal_transitions(self):
        state = TrainingState()
        for target in ("validating", "completed", "unknown"):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    state.transition(target)
        state.transition("training")
        state.transition("completed")
        with self.assertRaisesRegex(ValueError, "Illegal"):
            state.transition("training")

    def test_failed_run_is_terminal(self):
        state = TrainingState()
        state.transition("training")
        state.transition("failed")
        with self.assertRaisesRegex(ValueError, "Illegal"):
            state.transition("completed")


if __name__ == "__main__":
    unittest.main()
