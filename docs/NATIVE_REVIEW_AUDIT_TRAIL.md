# Native dataset review audit trail

The review-sheet workflow now records an auditable decision for every example.

## Export

```bash
python review_native_dataset.py export \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_review_sheet.csv
```

Complete one row per example. Every row requires:
- `decision`: `approve` or `reject`;
- `reviewer_alias`: a non-identifying reviewer label (do not enter a legal name, email, or other personal identifier);
- `reviewed_at_utc`: ISO-8601 timestamp with UTC timezone, such as `2026-12-21T10:00:00Z`;
- `decision_reason`: concise reason for the decision.

Approval additionally requires affirmative checks for topic tags, correctness, privacy, safety, language quality, and rights. A rights checkbox is a reviewer declaration, not independent legal verification. Do not approve a record unless the source, authorship, permission, and applicable training rights have actually been established.

## Apply to a separate output

```bash
python review_native_dataset.py apply \
  --input data/native/cluster_native_v1.jsonl \
  --sheet artifacts/native_review_sheet.csv \
  --output data/native/cluster_native_v1.reviewed.jsonl
```

The source JSONL is read-only; decisions are written to a new JSONL file. Each record receives a `metadata.review_audit` object with reviewer alias, UTC timestamp, decision, and reason. The tool requires exactly one decision for every source example and refuses incomplete review sheets.

## Limits

This workflow records what the reviewer declares; it does not prove who completed the review, prove legal rights, or automatically assess factuality, safety, privacy, or language quality. Keep supporting rights evidence separately and do not place sensitive personal information in reviewer notes. Training remains blocked until the reviewed dataset passes the native dataset audit and rights are genuinely resolved.
