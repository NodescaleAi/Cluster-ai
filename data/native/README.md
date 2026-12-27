# Cluster AI native datasets

## v1 reviewed seed set
- 30 original seed conversations: 15 English, 10 Hindi, 5 Hinglish.
- The v1 set has project-owner accepted preliminary screening metadata for internal training only. This is not independent legal or factual verification.
- Do not redistribute the v1 records or claim broad language capability from this small set.
- The owner authorization is limited to internal Cluster AI training. Generate the local training copy with `prepare_owner_authorized_training.py`; it does not grant dataset or model-weight public release.

## v2 candidate expansion
- `cluster_native_v2_candidates.jsonl`: 51 new original AI-generated draft conversations (25 English, 15 Hindi, 11 Hinglish).
- Topics include AI fundamentals, software engineering, data science, math/science, communication, and digital safety.
- Every v2 record is explicitly marked `pending_human_review`. The author field says AI-generated draft; it is not human-authored.
- No training, redistribution, or public-release permission is asserted for v2. Project-owner rights decision and item-by-item review are required.
- v2 is a candidate expansion, not a training-ready dataset. Do not bulk-approve it or merge it into the training corpus before review.

## v3 multi-turn dialogue candidates
- `cluster_native_v3_dialogue_candidates.jsonl`: 30 original AI-generated multi-turn dialogue drafts (10 English, 10 Hindi, 10 Hinglish).
- Each record contains three user turns and three assistant turns, covering learning, debugging, data quality, software design, evaluation, privacy, and responsible AI.
- All v3 records remain `pending_human_review`; AI-generated drafts are not human-authored, and no training or redistribution permission is asserted.

## Dataset inventory
- v1 seed set: 30 records.
- v2 single-turn candidate set: 51 records.
- v3 multi-turn candidate set: 30 records.
- Total present: 111 records across three separately audited files. Only a dataset that independently passes the strict review and rights gates can be used for training.

## Review workflow
Export a review sheet for the v2 candidate file:

```bash
python review_native_dataset.py export \
  --input data/native/cluster_native_v2_candidates.jsonl \
  --output artifacts/native_v2_review_sheet.csv
```

Complete one row per example. Approval requires explicit checks for topic tags, correctness, privacy, safety, language quality, and rights, plus a non-identifying reviewer alias, UTC timestamp, and reason. For AI-generated candidates, approval additionally requires `rights_independently_verified=yes`, a documented non-AI rights basis, an evidence reference, permitted-use scope, a rights reviewer alias, and a UTC review timestamp. The reviewer should be a responsible adult and consult qualified legal guidance where needed. Do not treat AI generation alone as proof of ownership or permission. The tool records a human declaration; it cannot verify the evidence or determine legal rights.

Apply decisions to a separate output file:

```bash
python review_native_dataset.py apply \
  --input data/native/cluster_native_v2_candidates.jsonl \
  --sheet artifacts/native_v2_review_sheet.csv \
  --output artifacts/cluster_native_v2_reviewed.jsonl
```

Run the native audit and training preflight against that reviewed output. The audit requires a structured rights-review declaration for approved AI-generated candidates. This is an evidence-tracking gate, not a legal opinion or independent verification. If no clear, documented basis exists for the intended training use, reject or keep the record pending; do not invent a license or mark it cleared.

## Cross-dataset quality audit
Run the cross-dataset identity and duplicate audit before preparing a training corpus:

```bash
python audit_native_corpus.py \\
  --inputs data/native/cluster_native_v1.jsonl data/native/cluster_native_v2_candidates.jsonl data/native/cluster_native_v3_dialogue_candidates.jsonl \\
  --output artifacts/native_corpus_quality_audit.json
```

Exact normalized conversation duplicates and repeated example IDs fail the audit. Near-duplicate pairs are reported for human review and do not automatically fail; the lexical similarity score can miss paraphrases or flag legitimate shared terminology. CI runs this audit across all three source files and uploads its report with the review packs.

Export and review v3 independently as well; never reuse the v2 sheet for v3. Each dataset must have one completed decision per example, and unresolved rights metadata still blocks training even if a reviewer marks the checklist complete.

## Dataset quality rules
- Keep validation and test examples separate from training examples.
- Remove exact and near duplicates.
- Preserve provenance and language labels; never infer that a language is fluent merely from its label.
- Do not add copied third-party text without a verified license that permits the intended training use.
- A clean structural audit is not proof of factual accuracy, privacy, safety, consent, or legal rights.

## Preliminary editorial screening (2026-12-21)

The assistant performed a preliminary read-through of all 51 v2 and 30 v3 candidate records. They are educational, software, AI, science, communication, and digital-safety examples; no obvious personal secrets or dangerous procedural content were identified in this pass. This is not human approval, fact-check certification, or rights clearance. A wording issue in v2 record `cnv2-036` was corrected: HTTPS encrypts a connection but does not prove that a website is authentic or trustworthy. Human reviewers must still verify factual claims, language quality, privacy, safety, and topic labels record by record.

## Rights gate for AI-generated drafts

AI-generated origin is provenance, not a standalone permission basis. A record may only pass the technical rights gate after a human reviewer records a separate, documented basis that actually covers the intended use, such as an applicable license or written permission. The rights evidence reference should point to the relevant terms or permission record, and the permitted scope must explicitly cover the proposed training use. A filled field is still a human declaration; the repository tooling cannot interpret contracts, confirm the reviewer’s authority, or independently establish copyright status. Do not publish or redistribute candidate data based on this internal-training review.
