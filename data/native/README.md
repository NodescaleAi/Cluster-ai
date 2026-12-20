# Cluster Native Dataset v1

This folder contains the first 30 original seed conversations authored specifically for the Cluster AI project. The records cover basic AI, data, software engineering, evaluation, and assistant behavior in English, Hindi, and Hinglish.

## Current state

- 30 records: 15 English, 10 Hindi, and 5 Hinglish.
- Every record is marked `pending_human_review`.
- Every record currently declares: `All rights reserved; redistribution license pending project-owner decision`.
- No record is approved for training.
- The metadata audit reports unresolved rights decisions separately from structural validation.

## Review and rights gate

A project maintainer must inspect every record and make an explicit rights/licensing decision before approval. Do not bulk-change review status. An approved record with a license field containing unresolved markers such as `pending`, `undecided`, or `decision required` fails the native dataset audit.

Export a review sheet:

```bash
python review_native_dataset.py export \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_review_sheet.csv
```

The review sheet requires checks for topic tags, correctness, privacy, safety, language quality, and rights. The rights declaration in a CSV is still a human assertion; it is not legal verification. Resolve the license/rights metadata first and retain supporting evidence outside the public dataset where appropriate.

After decisions are made, apply the completed sheet to a **new** JSONL file, not over the source:

```bash
python review_native_dataset.py apply \
  --input data/native/cluster_native_v1.jsonl \
  --sheet artifacts/native_review_sheet.csv \
  --output artifacts/cluster_native_v1_reviewed.jsonl
```

Run the audit and training preflight against that reviewed file before preparing any corpus. The strict validator and native training preflight must reject pending or unapproved records.

## Important limits

- This is a small bootstrap set, not a large pretraining corpus.
- The examples are original seed content, not copied from OpenAssistant, MOT, or another third-party dataset.
- Three language labels do not imply language proficiency.
- Do not use this set to claim broad factual knowledge or multilingual capability.
- Expand with many more original, reviewed examples and keep validation examples separate before serious training.
