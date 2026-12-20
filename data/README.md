# Cluster AI data

## Native conversation dataset

The original project seed is stored in `native/cluster_native_v1.jsonl`. Each line is a complete conversation with provenance and review metadata. The current seed contains 30 English, Hindi, and Hinglish examples, all marked `pending_human_review`.

Review the complete dataset before approving any record. Do not bulk-change review status without checking the content. The strict validator rejects pending records:

```bash
python validate_conversation_dataset.py --input data/native/cluster_native_v1.jsonl
```

After review, update only the records that have actually been approved, then split whole conversations:

```bash
python prepare_sft_data.py --input data/native/cluster_native_v1.jsonl --output-dir data/sft
```

The split outputs and checkpoints are local artifacts and should remain out of Git.

## Data policy

Only original project-authored examples or contributions with explicit rights and permission may enter the native dataset. Do not use scraped content, third-party datasets, private chats, personal data, secrets, or credentials. Keep evaluation examples separate from training.

The current 30-example seed is a bootstrap set, not enough to train a useful general assistant. The UTF-8 byte tokenizer can encode many scripts, but that is not evidence of language understanding.
