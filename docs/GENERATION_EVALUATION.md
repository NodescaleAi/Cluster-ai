# Checkpoint-backed generation evaluation

Use `evaluate_generation.py` to collect responses from a real Cluster AI checkpoint against a **human-reviewed, approved** multilingual benchmark.

## Prepare the benchmark

Create a JSONL file with one record per prompt. Follow the schema in `validate_multilingual_benchmark.py`. Every record must have:
- a unique `id`, a language tag, and a non-empty prompt;
- a reference answer and a non-empty rubric;
- source attribution and license information;
- `review_status: "approved"` plus the required reviewer notes, non-identifying reviewer alias, date, and complete review checklist.

Pending or rejected records are not accepted. Do not mark a record approved unless its content, source rights, language quality, factual accuracy, privacy, and rubric have actually been reviewed.

## Run

```bash
python evaluate_generation.py \
  --checkpoint artifacts/cluster_ai.pt \
  --benchmark benchmarks/approved_prompts.jsonl \
  --output artifacts/generation_evaluation.json \
  --cpu
```

Remove `--cpu` to allow CUDA when available. The report records the checkpoint and benchmark SHA-256 hashes, generation settings, language tags, reference answers, generated responses, and token repetition diagnostics.

## Interpret the report

This is an **inference capture and human-review handoff**, not an automatic answer-quality score. Repetition diagnostics are descriptive only. Review each generated response against its rubric for correctness, relevance, clarity, language fluency, and safety. Record reviewer decisions separately; do not treat a generated response or a successful script exit as proof of model capability.

No training is started by this command. A checkpoint must already exist.
