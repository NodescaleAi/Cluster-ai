import unittest

import torch

from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from scripts.audit_teacher_candidates import audit_candidates
from scripts.generate_teacher_conversations import (
    build_teacher_prompt, make_candidate, parse_teacher_content,
)
from train_preference import (
    completion_log_probability, dpo_loss, validate_preference_record,
)
from validate_conversation_dataset import validate_record


class TeacherCandidateTests(unittest.TestCase):
    def test_teacher_prompt_covers_requested_domain_and_language(self):
        prompt = build_teacher_prompt("programming", "hinglish")
        self.assertIn("programming", prompt)
        self.assertIn("hinglish", prompt)

    def test_parse_teacher_conversation(self):
        raw = '{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},{"role":"user","content":"Why?"},{"role":"assistant","content":"Because."}]}'
        messages = parse_teacher_content(raw)
        self.assertEqual(len(messages), 4)
        self.assertEqual(messages[-1]["role"], "assistant")

    def test_generated_candidate_is_valid_but_not_training_approved(self):
        messages = [
            {"role": "user", "content": "Explain a loop."},
            {"role": "assistant", "content": "A loop repeats instructions."},
            {"role": "user", "content": "Give an example."},
            {"role": "assistant", "content": "A for loop can visit each item."},
        ]
        record = make_candidate(1, "programming", "en", messages, "local-teacher", "http://localhost:8000/v1/chat/completions")
        errors, _ = validate_record(record, require_approved=False)
        self.assertEqual(errors, [])
        self.assertEqual(record["metadata"]["review_status"], "pending_human_review")
        self.assertIn("Pending", record["metadata"]["license"])

    def test_candidate_audit_reports_domain_and_language_without_approving(self):
        import json
        import tempfile
        from pathlib import Path

        rows = []
        for index, (domain, language) in enumerate(
            [("everyday_conversation", "en"), ("mathematics", "hi"),
             ("programming", "hinglish")], 1
        ):
            messages = [
                {"role": "user", "content": f"Question {index}?"},
                {"role": "assistant", "content": f"Answer {index}."},
                {"role": "user", "content": "Can you explain?"},
                {"role": "assistant", "content": "Here is a short explanation."},
            ]
            rows.append(make_candidate(index, domain, language, messages, "teacher", "http://localhost"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            report = audit_candidates(path)
        self.assertTrue(report["passed"])
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report["total_records"], 3)


class PreferenceTrainingTests(unittest.TestCase):
    def test_preference_record_requires_approved_metadata(self):
        record = {
            "metadata": {
                "dataset_id": "prefs-v1", "example_id": "p-1",
                "source": "Original reviewed preference pair",
                "license": "Project internal training authorization",
                "permission_basis": "created_by_contributor",
                "review_status": "approved",
            },
            "prompt": "Explain addition.", "chosen": "Addition combines quantities.",
            "rejected": "I cannot answer.",
        }
        self.assertEqual(validate_preference_record(record, 1), record)
        record["metadata"]["review_status"] = "pending_human_review"
        with self.assertRaisesRegex(ValueError, "not approved"):
            validate_preference_record(record, 1)

    def test_dpo_loss_is_finite_and_differentiable(self):
        chosen = torch.tensor([-1.0], requires_grad=True)
        rejected = torch.tensor([-3.0], requires_grad=True)
        ref_chosen = torch.tensor([-1.5])
        ref_rejected = torch.tensor([-1.5])
        loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(chosen.grad)
        self.assertIsNotNone(rejected.grad)

    def test_completion_log_probability_uses_answer_tokens(self):
        tokenizer = ByteTokenizer()
        model = ClusterLanguageModel(
            vocab_size=tokenizer.vocab_size, block_size=32,
            n_embd=16, n_head=2, n_layer=1, dropout=0.0,
        )
        value = completion_log_probability(
            model, tokenizer, "Question: ", "Answer.", 32, torch.device("cpu")
        )
        self.assertEqual(value.ndim, 0)
        self.assertTrue(torch.isfinite(value))


if __name__ == "__main__":
    unittest.main()
