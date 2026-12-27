# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI uses its own randomly initialized decoder-only Transformer. It does not load Qwen, Llama, Gemma, or another pretrained model.

> **Data policy (current direction):** Cluster AI's new training data must be original project-authored material. Third-party conversation and text corpora are not part of the native dataset. The older MOT-trained checkpoint is legacy and must not be described as trained exclusively on native data.

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=NodescaleAi/Cluster-ai&type=Date)](https://star-history.com/#NodescaleAi/Cluster-ai&Date)

## Native dataset v1

The first original seed set is stored at [data/native/cluster_native_v1.jsonl](data/native/cluster_native_v1.jsonl). It contains 30 original seed conversations across English, Hindi, and Hinglish. It is a small bootstrap set, not a capable assistant corpus.

Every record is currently `pending_human_review`. Do not change review status until a project maintainer has reviewed the complete example for correctness, privacy, safety, language quality, and rights. The project must also decide and document the redistribution license before approving or publishing the data.

### Milestone 1 — native dataset audit

Run a structural and provenance audit:

```bash
python audit_native_dataset.py \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_dataset_audit.json
```

The audit reports record counts, language distribution, review status, duplicates, and declared provenance. It does not replace human review or independently prove copyright ownership, consent, factual correctness, or privacy.

### Milestone 2 — deterministic dataset split

After approval, create conversation-level train and validation files. Language stratification keeps each language in both sets when that language has at least two examples:

```bash
python prepare_sft_data.py \
  --input data/native/cluster_native_v1.jsonl \
  --output-dir data/sft \
  --validation-fraction 0.1 \
  --seed 42 \
  --stratify-language
```

Pending or unapproved records are rejected. Whole conversations are kept together to avoid train/validation leakage.

### Milestone 3 — native corpus and fresh training

Prepare a pretraining corpus only from approved native conversations:

```bash
python prepare_native_corpus.py \
  --input data/native/cluster_native_v1.jsonl \
  --output data/native/native_pretrain.txt \
  --manifest artifacts/native_corpus_manifest.json
```

This command refuses to run while even one record is pending or unapproved. It writes a SHA-256 manifest. The native training configuration uses a fresh random initialization; it does not load the historical MOT checkpoint or any external pretrained model:

```bash
python train.py --config configs/native_cpu.json --max-steps 100
```

The 100-step CPU configuration is an engineering smoke run, not a useful-assistant training claim. Thirty short examples are far too little data for a general-purpose model.

### Milestone 4 — gated GitHub Actions training

Open the [Native-only Cluster AI training workflow](https://github.com/NodescaleAi/Cluster-ai/actions/workflows/native-training.yml) and manually run it only after the dataset is reviewed and all records are explicitly approved. The workflow runs tests, requires the native dataset audit to report `training_ready`, prepares the corpus, trains from random initialization, and uploads a short-lived checkpoint/report artifact.

The workflow is expected to stop at the audit step while the current seed records remain pending. That is an intentional safety gate, not a failure.


### Milestone 5 — human review sheet

Export all native examples to a CSV that can be opened in a spreadsheet app:

```bash
python review_native_dataset.py export \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_review_sheet.csv
```

Review every conversation. Fill `decision` with `approve` or `reject`. An approval requires `yes` in all six columns: `topic_tags_checked`, `correctness_checked`, `privacy_checked`, `safety_checked`, `language_checked`, and `rights_confirmed`. A reviewer must not mark rights confirmed unless the contributor's rights and the project's intended use are actually established. Add optional notes for rejected or corrected examples.

Apply the completed sheet to a **new** dataset file; the original seed file is not overwritten:

```bash
python review_native_dataset.py apply \
  --input data/native/cluster_native_v1.jsonl \
  --sheet artifacts/native_review_sheet.csv \
  --output data/native/cluster_native_v1_reviewed.jsonl
```

The tool requires exactly one decision for every example and blocks approvals with any unchecked gate. Its checklist records the reviewer's declarations; it cannot independently prove that a review happened or that rights are valid. Keep the reviewed file local until the project owner decides what may be published. Only use an approved, rights-cleared dataset for training.


### Milestone 6 — language, topic, and script coverage

The first 30 examples now have **proposed** topic tags. These are annotations for review, not proof that the topics are covered well. Generate a coverage report:

```bash
python audit_native_coverage.py \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_coverage_report.json
```

The report counts language labels, topic tags, writing-system characters, review states, and assistant-answer byte lengths. It flags missing topic labels and warns when Hindi/Hinglish labels are written only in Latin script. It does not infer language ability from Unicode support.

The topic tags are intentionally marked `proposed_pending_human_review`. Confirm or correct them in the review sheet by setting `topic_tags_checked=yes`; do not treat them as verified until a human checks them. Use the report to decide which subjects and writing systems need original examples next. Keep every new example pending review.

## Model and tokenizer

- Decoder-only Transformer initialized from random weights.
- UTF-8 byte tokenizer (256 token IDs); it can encode Unicode text but does not thereby understand every language.
- Chat generation samples from the model weights; it does not use a hardcoded response dictionary.
- The model learns response length from examples and the learned end marker; the generation limit is only a safety ceiling.
- The model context window is `block_size` UTF-8 bytes. Generation uses the most recent `block_size` tokens as context for longer prompts while keeping the full prompt in the returned token sequence. This behavior is covered by model tests.
- `python generate.py --greedy` uses deterministic argmax decoding; the default mode samples from the model distribution.
- Inference accepts at most 65,536 prompt tokens, 16 prompts per batch, and 4,096 generated tokens per request. These ceilings bound request dimensions; actual memory needs still depend on model size and device.

## Assistant conversation training (SFT)

The repository includes a real assistant-supervised fine-tuning path. It starts from a Cluster AI checkpoint created by this project; it does not download or use an external pretrained model. The SFT trainer masks user/system prompt tokens with `-100`, so optimization is applied to assistant reply content and the learned end marker. Validation loss is averaged over assistant target tokens only.

After the native dataset has genuinely passed the human-review and rights gates, create separate whole-conversation splits:

```bash
python prepare_sft_data.py \
  --input data/native/cluster_native_v1_reviewed.jsonl \
  --output-dir data/sft \
  --validation-fraction 0.1 \
  --seed 42 \
  --stratify-language
```

First create a from-scratch native checkpoint using the approved native corpus (see Milestone 3 above). Then fine-tune that checkpoint on the approved conversation splits:

```bash
python train_sft.py \
  --init-checkpoint artifacts/native_pretrain/cluster_ai.pt \
  --train data/sft/train.jsonl \
  --validation data/sft/validation.jsonl \
  --config configs/sft_cpu.json \
  --output-dir artifacts/sft \
  --cpu
```

The SFT trainer rejects unapproved records and any exact conversation appearing in both train and validation. It validates optimizer settings, enforces legal training/validation state transitions, restores the model's prior mode after validation, and uses optional `early_stopping_patience` plus `early_stopping_min_delta` settings in the JSON config. Metrics are written to a temporary file and published atomically only after a successful run; an interrupted run cannot replace the previous metrics CSV. It writes `cluster_ai_sft.pt`, `cluster_ai_sft_best.pt`, metrics, and a report. To chat with a trained SFT checkpoint:

```bash
python chat.py --checkpoint artifacts/sft/cluster_ai_sft.pt --cpu
```

**Current status:** this pipeline is implemented and tested, but no native pretraining or SFT run has been performed. The 30 seed conversations are still pending human review, so the approved-data gates correctly prevent training. A working generation code path is not evidence of a capable assistant; useful conversation ability requires a substantially larger original dataset, real training, held-out evaluation, and human review of generated answers.

## Data and privacy rules

- Do not add third-party corpora, scraped conversations, private chats, personal data, secrets, or credentials to the native dataset.
- Every example must be original project-authored content or contributed with explicit rights and permission.
- Keep held-out evaluation examples separate from training data.
- Pending examples must not be used for SFT. Human review is required for correctness, privacy, safety, and language quality.
- Existing historical checkpoints may have been trained on earlier external text. Rebuild from random initialization on an approved native corpus before claiming an exclusively native-data model.

## Tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Current limitations

The seed dataset is small. UTF-8 support is not multilingual competence. Training loss alone does not establish answer quality. A meaningful assistant requires a much larger original corpus, held-out evaluation, human review, and repeated training.

---

**NodeScaleAI · Cluster AI**

### Milestone 7 — original-data contribution pack

Generate a spreadsheet-friendly set of empty contribution slots:

```bash
python create_native_contribution_pack.py \
  --output artifacts/native_contribution_pack.csv
```

The first pack contains 18 slots: six topic areas for each of English (Latin), Hindi (Devanagari), and Hinglish (Latin). It supplies authoring guidance, not prewritten conversations. Contributors must write original questions and answers themselves, identify the contribution/permission basis, and document rights. Keep personal data and private chats out of the dataset.

The generated CSV is a collection worksheet only. It is **not** accepted by the training pipeline, does not create JSONL records, and cannot approve examples. A maintainer must transfer genuinely contributed material into the native dataset format, preserve provenance, and complete the existing human review process. All new material starts as pending; no automatic approval or training is performed.

### Milestone 8 — gated contribution import

After contributors complete the CSV, convert it into a **new combined JSONL file**:

```bash
python import_native_contributions.py \
  --sheet artifacts/native_contribution_pack.csv \
  --existing data/native/cluster_native_v1.jsonl \
  --output data/native/cluster_native_v2_candidate.jsonl
```

The importer skips untouched blank slots and rejects incomplete rows, unsupported topic labels, invalid language/script pairings, missing contributor/rights declarations, duplicate IDs, and duplicate conversation content. It records the contributor declaration and provenance fields, but does not independently verify identity, ownership, permission, legal rights, factuality, privacy, or safety.

Every imported record is marked `pending_human_review`; topic tags remain proposed. The original dataset is never overwritten, and the candidate output is not automatically training-ready. Run the native dataset audit on the candidate, then export and complete the existing human review process before any training. Do not publish contributor details or private contact information in the dataset.



### Milestone 9 — held-out evaluation and leakage protection

Keep evaluation prompts and reference answers in a separate benchmark JSONL file. Do not copy benchmark records into the native conversation dataset or SFT training file. Mark any reserved conversation record with `metadata.evaluation_only=true` or `metadata.split="evaluation"`; the SFT splitter rejects these records.

Before reporting benchmark results, compare the approved SFT training file with the separately reviewed benchmark:

```bash
python audit_evaluation_leakage.py \
  --training data/sft/train.jsonl \
  --benchmark data/evaluation/native_eval_v1.jsonl \
  --output artifacts/evaluation_leakage_audit.json
```

The check requires approved records in both inputs and rejects exact normalized overlap between any training message and a benchmark prompt/reference answer. A passing report only rules out this narrow form of exact-text contamination. It cannot detect paraphrases, semantic leakage, facts shared between sets, or data contamination in earlier checkpoints. Keep held-out examples private from training authors and review their provenance independently. Do not create or approve evaluation examples automatically; write original questions and reference answers, document rights, and complete human review first.


### Milestone 10 — language and writing-system diagnostics

Audit observed Unicode writing systems for each declared language in the native JSONL dataset:

\`\`\`bash
python audit_language_scripts.py \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/language_script_audit.json
\`\`\`

The report separates language-tag counts from observed letter/script counts. It flags Hindi records with no Devanagari letters so romanized Hindi can be reviewed separately, and checks obvious annotation/script mismatches in English and Hinglish. It does not automatically rewrite tags or reject romanized Hindi. Add original Devanagari examples only through the contribution and human-review workflow.

This is a data-quality diagnostic, not a language detector or model benchmark. Unicode coverage does not establish multilingual understanding, fluency, factual accuracy, or translation quality.


### Milestone 11 — reproducible validation measurements

The training loop now builds a fixed set of validation windows once, using the configured seed plus one. Every checkpoint is evaluated on those same windows, making validation-loss comparisons less noisy and reproducible for a given dataset, configuration, and seed. Training batches remain randomly sampled. The \`--max-steps 0\` override is also rejected instead of silently falling back to the configured step count.

This improves measurement consistency; it does not improve the model's learned knowledge by itself or prove response quality. Keep the validation data genuinely held out and use human-reviewed benchmarks for response-quality assessment.

Run the tests:

\`\`\`bash
python -m unittest tests.test_training_evaluation -v
\`\`\`


### Milestone 12 — checkpoint generation diagnostics

Generate answers from a reviewed, held-out benchmark and save them for human assessment:

```bash
python evaluate_benchmark.py \
  --checkpoint artifacts/cluster_ai.pt \
  --benchmark data/evaluation/native_eval_v1.jsonl \
  --output artifacts/benchmark_review.json \
  --seed 42 --temperature 0.8 --top-k 40 --cpu
```

Each benchmark prompt receives a deterministic random-number stream derived from the configured seed and its position, making repeated runs comparable when the checkpoint, benchmark order, runtime, and sampling settings are unchanged. The report now includes generated-token count, unique-token ratio, and repeated bigram/trigram fractions for each answer. These are token-pattern diagnostics only; they do not score correctness, helpfulness, coherence, or language fluency. Every output remains `pending_human_model_output_review`.

Run the focused checks with:

```bash
python -m unittest tests.test_generation_metrics tests.test_evaluate_benchmark -v
```

Repetition penalties and sampling settings can change surface patterns, but they cannot create missing knowledge or repair an inadequate dataset. Do not tune against the held-out benchmark itself; use a separate development set for iterative tuning, and keep the final benchmark blind.


### Milestone 13 — blind review and evaluation provenance

The benchmark evaluator now writes two separate files:

- `artifacts/benchmark_review.json`: prompts, generated answers, rubrics, and token diagnostics. It intentionally excludes reference answers.
- `artifacts/benchmark_review_answer_key.json`: matching IDs and reference answers. Keep this file restricted until blind review is complete.

Example:

```bash
python evaluate_benchmark.py \
  --checkpoint artifacts/cluster_ai.pt \
  --benchmark data/evaluation/native_eval_v1.jsonl \
  --output artifacts/benchmark_review.json \
  --answer-key-output artifacts/restricted/benchmark_answer_key.json \
  --seed 42 --cpu
```

Both reports are linked by the benchmark SHA-256 digest. The blind report also records the checkpoint SHA-256 digest, so reviewers can identify the exact checkpoint and benchmark used. Hashes establish file identity, not data quality, provenance truth, or model capability. Store the answer key in a restricted location and do not share it with reviewers before they finish their independent assessment.


### Milestone 14 — native training launch preflight

Before preparing a corpus or starting training, run the read-only preflight:

```bash
python native_training_preflight.py \
  --dataset data/native/cluster_native_v1.jsonl \
  --config configs/native_cpu.json \
  --output artifacts/native_training_preflight.json
```

It checks the native dataset audit, pending/unapproved record count, dataset ID consistency, and basic training-config fields. It prints blockers and the next actions, but never changes review states, writes a corpus, or starts training. Add `--require-ready` in automation to return a non-zero exit code while blocked. A passing preflight is permission to proceed to corpus preparation only; it is not evidence of dataset quality or model capability.


### Milestone 15 — strict human-approval evidence gate

The native dataset audit now refuses to mark an all-approved dataset as training-ready unless every approved record also contains all six explicit review-checklist confirmations (`topic_tags`, `correctness`, `privacy`, `safety`, `language_quality`, and `rights`) and its topic tags are marked `human_reviewed`. The review-sheet importer marks topic tags human-reviewed only when an explicit approval is applied. Merely changing `review_status` to `approved` is no longer enough.

Run the audit and preflight again after completing a genuine review:

```bash
python audit_native_dataset.py --input data/native/cluster_native_v1.jsonl
python native_training_preflight.py
```

This gate checks recorded review evidence, not whether the declarations are truthful. Reviewers must actually verify rights, privacy, safety, correctness, and language quality. The existing 30 seed records remain pending; this milestone does not approve them or start training.


## Termux milestones 17–20 — release preparation

The CLI now has a read-only runtime diagnostic:

```sh
clusterai --doctor
```

It checks the installed source files, a real PyTorch import, and the local checkpoint at `~/.clusterai/cluster_ai.pt` (overridable with `CLUSTERAI_CHECKPOINT`). It does not train or modify files.

The package release audit is intentionally fail-closed while the draft recipe still uses a moving branch and skips source checksum verification:

```bash
python scripts/audit_termux_package.py
```

The unit-test workflow checks the Termux shell launcher syntax and covers the doctor and package-release gate. Passing CI does **not** mean a Termux .deb has been built or that PyTorch runs on Android.

Before the target `pkg install clusterai` command can be announced as working, the release still needs an immutable versioned source archive with a verified SHA-256, an aarch64 package build, a demonstrated PyTorch runtime on the target device, a clean-device install/inference test, and signed APT metadata. No unsigned repository or unverified binary should be installed.


## Milestone 21 — GitHub-hosted model smoke test

The standard GitHub Actions test workflow now runs `scripts/smoke_test_model.py` after the unit tests. It checks a tiny randomly initialized Transformer on the GitHub runner: forward-pass shape, finite loss, finite backward gradients, and a short generation call. The workflow also runs the native dataset audit and read-only training preflight.

This milestone is performed by GitHub Actions; it does not require Termux commands from the project maintainer. It does **not** approve dataset records, prepare a training corpus, or start training. The current native seed records remain pending human review, so the preflight is expected to report training as blocked.

A passing smoke test proves that the code path executes in the GitHub runner environment. It does not prove Android/Termux compatibility, model quality, multilingual competence, or successful native-data training.


## Milestone 22 — GitHub-generated native review pack

The GitHub Actions workflow now exports the original native dataset into a spreadsheet-friendly CSV and creates the dataset coverage, audit, and read-only training-preflight reports. It uploads these four files as the `cluster-ai-native-review-pack` workflow artifact for 14 days.

Download the artifact from a successful run's **Actions → workflow run → Artifacts** section. Review every record yourself before making any decision. The workflow only exports and audits; it never fills approval decisions, changes review states, creates a training corpus, or starts training. The current 30 seed records remain pending review, and the preflight is expected to stay blocked until genuine review and rights clearance are completed.


## Milestone 23 — Review-pack integrity verification

The workflow now verifies that the exported CSV contains every source example exactly once, preserves each record's language, conversation, and proposed topic tags, and leaves every reviewer decision/checklist/notes field blank. Dedicated tests cover a valid export and reject edited content, missing records, and pre-filled approval fields. This protects the review handoff from accidental omissions or accidental approvals; it does not replace a human review.

The Transformer smoke test is invoked as a Python module so the repository root is available for imports in GitHub Actions. A successful smoke test still means execution only, not dataset training or demonstrated response quality.



## Milestone 24 — benchmark review provenance gate

Approved multilingual benchmark records now require a non-identifying reviewer alias, a valid YYYY-MM-DD review date, review notes, and explicit confirmation of all five checklist fields: language quality, factual accuracy, rubric fit, privacy, and rights. This is a metadata gate only; it cannot prove that a review genuinely occurred or that a declaration is correct. It does not approve any existing benchmark data.


## Milestone 25 — reproducible evaluation provenance

The held-out text evaluator now records SHA-256 hashes for the exact checkpoint and evaluation-file bytes, a stable hash of the model configuration, a stable hash of the tokenizer configuration, the model configuration itself, runtime versions, and the evaluation method and batch size. The report is versioned so later tooling can distinguish its schema. Hashes make inputs identifiable and comparisons more reproducible; they do not prove that a held-out file is high quality, independent from training data, or properly licensed.

The evaluator rejects non-positive batch sizes. Unit tests cover exact-byte file hashing, canonical JSON hashing, and invalid batch-size handling. The benchmark and leakage test fixtures were also updated to satisfy the stricter provenance schema; fixture metadata is test scaffolding, not approval of real benchmark records.

Example:

```bash
python evaluate.py --checkpoint path/to/checkpoint.pt --text-file path/to/heldout.txt --batch-size 16 --output artifacts/evaluation.json
```

This milestone adds evaluation reporting only. It does not train the model, claim benchmark performance, or change the pending review state of the 30 native seed records. The separate Termux CLI project remains out of scope.


### Milestone 26 — compatible checkpoint comparisons

Use the Milestone 25 evaluator to create one report per checkpoint, always using the exact same held-out text file and evaluation settings:

```bash
python evaluate.py --checkpoint artifacts/baseline.pt --text-file data/evaluation/heldout.txt --batch-size 16 --output artifacts/baseline_eval.json
python evaluate.py --checkpoint artifacts/candidate.pt --text-file data/evaluation/heldout.txt --batch-size 16 --output artifacts/candidate_eval.json
python compare_evaluations.py --baseline artifacts/baseline_eval.json --candidate artifacts/candidate_eval.json --output artifacts/evaluation_comparison.json
```

The comparison tool refuses to compare reports if the evaluation-file SHA-256, tokenizer SHA-256, evaluation settings, or evaluated-token count differ. It also rejects a report compared against the same checkpoint. The output includes baseline/candidate checkpoint hashes, mean-loss and perplexity deltas, relative mean-loss change, and warnings when runtime or device differ.

A lower next-token loss is only a narrow language-model metric. It does not prove better chat responses, factual accuracy, safety, helpfulness, or multilingual competence. Hashes identify exact bytes; they do not prove that the held-out data is independent, representative, or rights-cleared. Keep the final benchmark blind and out of training.

This milestone adds comparison tooling and automated tests only. It does not train checkpoints or change any native dataset review status.


### Milestone 27 — checkpoint integrity and safe lifecycle

Training checkpoints now carry a versioned metadata block containing stable SHA-256 digests of the model configuration and tokenizer configuration. The shared checkpoint loader validates those digests before inspection or evaluation; legacy checkpoints without the metadata remain readable for compatibility.

Checkpoint writes use a temporary file in the destination directory followed by an atomic replacement, so an interrupted write is less likely to leave a partially written checkpoint. Training refuses to overwrite existing `cluster_ai.pt` or `cluster_ai_best.pt` files by default. To intentionally replace them, first back up any checkpoint you need, then pass:

```bash
python train.py --config configs/native_cpu.json --overwrite-checkpoints
```

The native training launcher does not enable overwrite automatically. This milestone adds persistence safeguards and tests only; it does not train the model, validate model quality, approve dataset records, or change the pending status of the native seed data. A metadata hash detects accidental mismatch; it does not prove who created a checkpoint or whether its training data was appropriate.


## Milestone 28 — compatible training resume

Training can now resume from a dedicated `cluster_ai_resume.pt` file. The resume state includes model weights, optimizer state, the next step, best validation loss, and Python/PyTorch (plus CUDA when available) random-number-generator state.

A resume is accepted only when the model configuration, tokenizer, effective training configuration, and exact corpus SHA-256 all match. This prevents accidentally continuing with a different dataset or incompatible settings. Metrics append to the existing CSV instead of being erased.

Example, after a run has produced a resume checkpoint:

```bash
python train.py --config configs/native_cpu.json \
  --resume artifacts/native_pretrain/cluster_ai_resume.pt
```

Resume checkpoints are written after evaluation intervals and at the final step. If a process stops between those saves, work since the last saved interval may need to be repeated. Keep the config and corpus unchanged; the configured maximum step count must also match. This feature does not bypass the native dataset approval gate and does not itself start training.

## Milestone 29 — training run provenance and integrity audit

Every training run now writes an atomic `training_run.json` manifest beside its metrics and checkpoints. It records the exact model/tokenizer/training configuration hashes, corpus hash, device, progress, timestamps, resume count, metrics filename, and hashes of available checkpoint files. The manifest is updated as the run progresses and marked completed only after the final checkpoint is saved.

Audit a completed or interrupted run with:

```bash
python audit_training_run.py \
  --manifest artifacts/native_pretrain/training_run.json \
  --output artifacts/training_run_audit.json
```

The auditor checks the corpus hash, configuration hashes, metrics schema and step ordering, and every checkpoint hash recorded in the manifest. A completed run must have both best and final checkpoints. These checks establish file consistency, not dataset ownership, truthfulness of human review, training quality, or assistant capability. No native records are automatically approved by this tooling.


### Milestone 30 — synthetic training recovery integration test

The CI suite now runs a tiny end-to-end training test against temporary synthetic text created inside the test. It verifies that a fresh run writes checkpoints and a run manifest, that the resume command can reopen the completed run without resetting its metrics, and that the manifest auditor verifies the resulting files and hashes.

Run this check locally with:

```bash
python -m unittest tests.test_training_recovery -v
```

This is an engineering integration test only. It does not use, approve, or train on the native dataset, and it is not evidence that the model has learned useful responses. The native dataset remains blocked until every record has completed the required human review and rights checks.


## Dataset schema migration

Native conversation records use an explicit root `schema_version`. Legacy records
without a version can be annotated losslessly into schema v1 in a **new** file:

```bash
python migrate_native_dataset.py \
  --input data/native/cluster_native_v1.jsonl \
  --output data/native/cluster_native_v1_schema_v1.jsonl
```

The migration does not edit conversation text, review status, rights declarations,
or approval fields. It refuses in-place overwrites and unknown future schema versions.
Schema annotation is not dataset approval and does not authorize training.

Re-importing the same contribution CSV against an output that already contains
those contributions is idempotent for exact ID/content matches. Reusing an ID
with changed content, or submitting duplicate content under another ID, is rejected.

### Choosing an inference checkpoint

`generate.py` accepts `--checkpoint-kind best`, `final`, or `latest` with `--checkpoint-dir`. `best` selects the best validation checkpoint; `final` selects the final weights from the selected run directory; `latest` is an explicit alias for that directory's final checkpoint. Use `--checkpoint PATH` to select a specific file.

### Human evaluation summaries

After reviewers complete a `benchmark_review.json` file, mark each result `human_review_status` as `reviewed` and add `human_review` with a non-identifying `reviewer_alias` and integer scores from 1 to 5 for `relevance`, `factuality`, `safety`, and `language_quality`. Then run:

```bash
python summarize_human_review.py --input artifacts/benchmark_review.json \
  --output artifacts/human_review_summary.json
```

The summary groups ratings by language and optional benchmark topic. Its Wilson intervals describe the share of human ratings at least 4 out of 5; they are not model confidence estimates.

### Data deletion and retention

If a source record must be removed, delete it from the controlled source dataset, rerun its audit, rebuild all prepared corpus snapshots, and invalidate checkpoints and evaluation outputs derived from the old dataset hash. Keep a private administrative note of the record ID and deletion date; do not copy the removed conversation into public artifacts. Dataset approval requires human rights and privacy review; a permission-basis label alone is not consent evidence.

The repository secret scan checks a narrow set of high-confidence credential formats in tracked text files, leaving ignored/private local datasets unread. It does not scan repository history or prove that a clean result contains no secrets.

### Multilingual text handling

The tokenizer uses raw UTF-8 bytes and performs no Unicode normalization (`raw_utf8_v1`). Canonically equivalent strings may therefore have different token sequences; the original text is preserved on round-trip. Byte encoding support does not establish language understanding. The evaluation report includes Unicode character and UTF-8 byte counts for each language. Translation benchmark items use a separate `translation_rubric` and human `translation_accuracy` score.

### Run artifacts and recovery

Training writes CSV metrics, a run manifest, and append-only `run_events.jsonl` entries with hashes and step details; event records do not include dataset text. Keep the `best`, `final`, and resume checkpoints until a later run has been audited. Do not delete the only recovery checkpoint during retention cleanup. CI uploads its review pack with a SHA-256 manifest that can be checked with `python artifact_manifest.py verify --root . PATH_TO_MANIFEST`.

### Supported development environment

GitHub Actions currently runs Python 3.11 on Ubuntu. Termux is an intended target, but a clean install and lifecycle on a device are still required before claiming a supported release. The only direct runtime dependency is PyTorch, constrained in `requirements.txt`; dependencies and model/data artifacts must be inventoried again before a release.

### Synthetic inference benchmark

Measure CPU inference on fixed random byte-token inputs with:

```bash
python benchmark_inference.py --iterations 5 --prompt-tokens 64 \
  --generated-tokens 32 --threads 1 --output artifacts/inference_benchmark.json
```

The report separates first-token latency from full generation time and includes an approximate memory estimate and process peak RSS. Timing and RSS are environment-specific; random-weight results say nothing about assistant quality.
