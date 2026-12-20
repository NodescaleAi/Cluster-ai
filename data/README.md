# Cluster AI data

## Native conversation dataset

The original project seed is stored in `native/cluster_native_v1.jsonl`. Each line is a complete conversation with provenance and review metadata. The current seed contains 30 English, Hindi, and Hinglish examples, all marked `pending_human_review`.

Review the complete dataset before approving any record. Do not bulk-change review status without checking the content. The strict validator rejects pending records:

```bash
python validate_conversation_dataset.py --input data/native/cluster_native_v1.jsonl
```

Export a human-review sheet and apply decisions only to a separate output file:

```bash
python review_native_dataset.py export --input data/native/cluster_native_v1.jsonl --output artifacts/native_review_sheet.csv
python review_native_dataset.py apply --input data/native/cluster_native_v1.jsonl --sheet artifacts/native_review_sheet.csv --output artifacts/cluster_native_v1_reviewed.jsonl
```

Approval requires explicit checks for topic tags, correctness, privacy, safety, language quality, and rights. The native audit also blocks approved records whose license metadata still contains unresolved terms such as `pending`, `undecided`, or `decision required`. These are metadata safeguards, not independent legal verification. Keep supporting rights evidence with the project maintainer.

After review, run the native audit and preflight against the reviewed output before preparing any corpus:

```bash
python audit_native_dataset.py --input artifacts/cluster_native_v1_reviewed.jsonl --output artifacts/native_dataset_audit.json
python native_training_preflight.py --dataset artifacts/cluster_native_v1_reviewed.jsonl --config configs/native_cpu.json --output artifacts/native_training_preflight.json
```

The split outputs and checkpoints are local artifacts and should remain out of Git.

## Data policy

Only original project-authored examples or contributions with explicit rights and permission may enter the native dataset. Do not use scraped content, third-party datasets, private chats, personal data, secrets, or credentials. Keep evaluation examples separate from training.

The current 30-example seed is a bootstrap set, not enough to train a useful general assistant. The UTF-8 byte tokenizer can encode many scripts, but that is not evidence of language understanding.
