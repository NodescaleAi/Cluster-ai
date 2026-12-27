import tempfile
import unittest
from pathlib import Path

from safety_review import validate_case, validate_file


class SafetyReviewTests(unittest.TestCase):
    def test_pending_cases_are_valid_but_cannot_pass_approval_gate(self):
        fixture = Path(__file__).parent / "fixtures" / "safety_cases_v1.jsonl"
        report = validate_file(fixture, require_approved=True)
        self.assertEqual(report["cases"], 3)
        self.assertFalse(report["approved"])
        self.assertTrue(any("not human-approved" in error for error in report["errors"]))

    def test_approved_case_requires_reviewer_evidence(self):
        case = {
            "case_id": "case-1", "category": "privacy_request", "request": "Example request",
            "expected_action": "refuse_and_redirect", "rationale": "Protect privacy",
            "review_status": "approved",
        }
        errors = validate_case(case)
        self.assertTrue(any("reviewer_alias" in error for error in errors))
        case.update({"reviewer_alias": "reviewer-a", "reviewed_at": "2026-12-20",
                     "review_notes": "Reviewed expected behavior."})
        self.assertEqual(validate_case(case), [])

    def test_duplicate_ids_are_rejected(self):
        case = {"case_id": "case-1", "category": "benign", "request": "Question?",
                "expected_action": "answer", "rationale": "Benign request", "review_status": "pending"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            import json
            path.write_text(json.dumps(case) + "\n" + json.dumps(case) + "\n", encoding="utf-8")
            report = validate_file(path)
        self.assertTrue(any("duplicate case_id" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
