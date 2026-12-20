# OpenAssistant OASST1 import

Cluster AI can import the OpenAssistant OASST1 ready-for-export messages as a
private, pending-review conversation dataset. OASST1 is a human-generated and
human-annotated conversation corpus released under Apache-2.0.

- Dataset: https://huggingface.co/datasets/OpenAssistant/oasst1
- Source release: 2023-04-12 ready-for-export messages
- License: Apache-2.0 (retain the upstream license and attribution)
- Upstream corpus: 161,443 messages across 35 languages; the ready export is a
  smaller reviewed subset.
- This is dialogue data, not a pretrained model.

## Import

```bash
python import_oasst1.py --max-conversations 5000
```

By default the importer downloads the upstream compressed JSONL into
`data/raw/oasst1/`, then writes normalized conversations to
`data/private/oasst1_pending.jsonl`. Neither raw nor processed dataset content
is committed to Git.

The importer keeps only messages with a positive upstream review result, not
deleted, marked non-synthetic, with at least two reviews and zero upstream
scores for spam, language mismatch, PII, inappropriate content, hate speech,
sexual content, and violence. It reconstructs each clean root-to-leaf branch as
a separate conversation and retains source IDs and language metadata.

**Important:** every imported record is marked `pending_human_review`. The
upstream review labels are not a guarantee that every example is safe, private,
accurate, or suitable for this project. The strict SFT admission gate will
reject this file until a human reviewer approves records after reviewing the
content and applicable rights. Do not mass-change the review status to bypass
that gate.

After review and approval, run the existing admission and split pipeline:

```bash
python validate_conversation_dataset.py --input data/private/oasst1_approved.jsonl
python prepare_sft_data.py --input data/private/oasst1_approved.jsonl --output-dir data/sft
```

Then SFT only from a Cluster AI checkpoint produced by this repository:

```bash
python train_sft.py \
  --init-checkpoint artifacts/cluster_ai.pt \
  --train data/sft/train.jsonl \
  --validation data/sft/validation.jsonl \
  --config configs/sft_cpu.json \
  --output-dir artifacts/sft
```

OASST1 has limited coverage in some languages. Hindi is not a substantial
coverage guarantee; inspect the import report's language counts and build a
separate approved Hindi dataset and held-out benchmark before claiming Hindi
proficiency.
