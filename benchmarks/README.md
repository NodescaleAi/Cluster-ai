# Multilingual answer-quality benchmarks

Keep benchmark JSONL files local and out of Git. Each non-empty line is one task.

Required record shape:

```json
{
  "id": "hi-001",
  "language": "hi",
  "prompt": "जल चक्र क्या है?",
  "reference_answer": "जल चक्र पानी के लगातार घूमने की प्रक्रिया है।",
  "rubric": [
    "उत्तर वैज्ञानिक रूप से सही हो",
    "भाषा स्पष्ट और स्वाभाविक हो"
  ],
  "source": {
    "id": "original-authored",
    "license": "CC0-1.0",
    "attribution": "Created for Cluster AI benchmark"
  },
  "review_status": "pending"
}
```

For an approved record, include all of the following review provenance fields:

```json
{
  "review_status": "approved",
  "review_notes": "Checked against the language, factual, and rubric criteria.",
  "reviewer_id": "reviewer-alias-01",
  "reviewed_at": "2026-12-20",
  "review_checklist": {
    "language_quality": true,
    "factual_accuracy": true,
    "rubric_fit": true,
    "privacy": true,
    "rights": true
  }
}
```

Use a non-identifying reviewer alias, not a real name. Dates must use YYYY-MM-DD. Every checklist value must be explicitly true. These fields record review declarations; they do not independently prove that a review occurred or that rights are valid. Do not store private messages, personal information, or secrets.

Allowed review states:
- `pending`: not yet reviewed; must not be used as a quality score.
- `approved`: reviewed for language correctness, factual accuracy, and rubric fit.
- `rejected`: known-bad or unsuitable item; retain only if needed for audit, never as a gold target.

Validate structure:

```bash
python validate_multilingual_benchmark.py --input /path/to/benchmark.jsonl --output artifacts/benchmark_summary.json
```

Require every record to be approved before running a benchmark evaluation:

```bash
python validate_multilingual_benchmark.py --input /path/to/benchmark.jsonl --require-approved
```

The validator checks schema, unique IDs, language tags, source attribution fields, review state, and counts by language. It does not prove that the source license is valid, that a reviewer is qualified, or that an answer is factually correct. Human review is still required. Keep this benchmark separate from all training files to prevent evaluation leakage.


## Review provenance gate

The validator rejects an `approved` benchmark record unless it has a non-empty review note, a non-identifying reviewer alias, a valid ISO date, and explicit true values for all five review checklist items. This is an auditable metadata gate, not proof of reviewer identity, qualifications, factual correctness, or legal rights. Keep the benchmark local and separate from training data.
