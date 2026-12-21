# Cluster AI native datasets

## v1 reviewed seed set
- 30 original seed conversations: 15 English, 10 Hindi, 5 Hinglish.
- The v1 set has project-owner accepted preliminary screening metadata for internal training only. This is not independent legal or factual verification.
- Do not redistribute the v1 records or claim broad language capability from this small set.

## v2 candidate expansion
- `cluster_native_v2_candidates.jsonl`: 51 new original AI-generated draft conversations (25 English, 15 Hindi, 11 Hinglish).
- Topics include AI fundamentals, software engineering, data science, math/science, communication, and digital safety.
- Every v2 record is explicitly marked `pending_human_review`. The author field says AI-generated draft; it is not human-authored.
- No training, redistribution, or public-release permission is asserted for v2. Project-owner rights decision and item-by-item review are required.
- v2 is a candidate expansion, not a training-ready dataset. Do not bulk-approve it or merge it into the training corpus before review.

## Review workflow
Export a review sheet for the v2 candidate file:

```bash
python review_native_dataset.py export \
  --input data/native/cluster_native_v2_candidates.jsonl \
  --output artifacts/native_v2_review_sheet.csv
```

Complete one row per example. Approval requires explicit checks for topic tags, correctness, privacy, safety, language quality, and rights, plus a non-identifying reviewer alias, UTC timestamp, and reason. A rights checkbox records a reviewer declaration; it is not independent legal verification.

Apply decisions to a separate output file:

```bash
python review_native_dataset.py apply \
  --input data/native/cluster_native_v2_candidates.jsonl \
  --sheet artifacts/native_v2_review_sheet.csv \
  --output artifacts/cluster_native_v2_reviewed.jsonl
```

Run the native audit and training preflight against that reviewed output. The audit must pass and every record must have a genuinely resolved rights basis before training.

## Dataset quality rules
- Keep validation and test examples separate from training examples.
- Remove exact and near duplicates.
- Preserve provenance and language labels; never infer that a language is fluent merely from its label.
- Do not add copied third-party text without a verified license that permits the intended training use.
- A clean structural audit is not proof of factual accuracy, privacy, safety, consent, or legal rights.
