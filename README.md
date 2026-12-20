# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Experimental research prototype. It has a from-scratch training pipeline and generation code, but no useful trained checkpoint yet.

## Multilingual support

The UTF-8 byte tokenizer can represent text from Unicode writing systems including Devanagari, Arabic, Bengali, Tamil, Chinese, Cyrillic, and Latin. Representation is not understanding: useful performance in a language requires enough clean, high-quality training examples in that language. Build coverage progressively and evaluate each language separately.

Prepare one authorized UTF-8 file per language:

```text
language_data/
  en.txt
  hi.txt
  ur.txt
  ar.txt
  bn.txt
  ta.txt
  fr.txt
  es.txt
```

Audit the source files before mixing them:

```bash
python audit_multilingual_data.py --input-dir /path/to/language_data --output artifacts/data_audit.json
```

The audit reports per-language paragraph and UTF-8 byte counts, very short paragraphs, exact duplicates, and large size imbalances. It does not detect the actual language, assess factual quality, or verify licenses. Review warnings and balance the source data before training.

Mix paragraphs into a corpus:

```bash
python prepare_multilingual_data.py --input-dir /path/to/language_data --output data/train.txt --balance-languages --report artifacts/multilingual_balance_report.json
```

The script interleaves paragraphs and adds language labels. For multilingual training, use `--balance-languages` to select the same paragraph count from every language, with deterministic samples spread across each source file. The optional `--report` JSON records source and selected counts/bytes. Paragraph balancing is not token balancing: paragraph lengths can differ, and the script does not translate text or verify language quality.

## Licensed multilingual source import (MOT)

The repository includes a selective importer for the Multilingual Open Text (MOT) release. MOT v1.11 is distributed as separate language/site archives; the upstream project reports that downloading every archive is several gigabytes. Cluster AI's importer downloads only the language codes you request, skips individual archives above a size limit, extracts article paragraphs, computes SHA-256 hashes, and writes a local provenance manifest. It does not add raw data or processed corpora to Git.

MOT's collection is licensed CC BY 4.0 and requires attribution to the corpus and its paper. It contains Bangla (`ben`) and Urdu (`urd`), but not Hindi (`hin`). Its material is news text, not assistant conversations, so it is only a pretraining-text source—not an instruction-tuning dataset. Review the exact release terms and the source registry in [data/SOURCES.md](data/SOURCES.md) before use.

For a modest first import of Bangla and Urdu:

```bash
python fetch_mot_subset.py --languages ben,urd
python audit_multilingual_data.py --input-dir language_data --output artifacts/mot_audit.json
```

The default per-archive limit is 350 MB. Increase `--max-archive-mb` only if you intentionally want larger site archives. To pin a release, add `--release-tag v1.11`. The importer records archive URLs, release tag, sizes, SHA-256 hashes, paragraph counts, and output paths in `language_data/mot_manifest.json`. Keep that manifest and all downloaded material local; the output directory is ignored by Git.

MOT does not supply Hindi. Do not label another language as Hindi or treat script support as language understanding; Hindi needs its own rights-cleared corpus and held-out evaluation set.

## Per-language evaluation

Keep held-out text separate from training data, with one file per language:

```text
held_out/
  en.txt
  hi.txt
  ur.txt
  ar.txt
```

After training a checkpoint, run:

```bash
python evaluate_multilingual.py \
  --checkpoint artifacts/cluster_ai.pt \
  --input-dir /path/to/held_out \
  --output artifacts/multilingual_evaluation.json
```

The report contains metrics separately for each language. Use the same tokenizer and evaluation protocol when comparing runs. Byte-level perplexity is not a direct measure of answer quality and should not be compared to scores from a different tokenizer. Include human-reviewed sample answers in future language quality evaluations.

## First real pretraining run (v0.12)

A GitHub Actions workflow now performs a real CPU training run from random initialization using selected MOT text (not a pretrained model). The default starter languages are Bangla (`ben`) and Urdu (`urd`); MOT does not provide Hindi. This is **pretraining on news text**, not assistant instruction tuning, so it is not expected to behave like a capable chatbot yet.

The workflow downloads selected source archives at run time, audits them, mixes their paragraphs, performs optimizer updates, and uploads the final checkpoint, best-validation checkpoint, metrics, audit, and provenance manifest as a short-lived Actions artifact. Raw corpora are not committed to Git. The artifact is retained for 14 days; download it from the workflow run's **Artifacts** section and keep it private if you do not want to distribute the model.

The first run is intentionally a small CPU baseline (1,500 optimizer steps, 2-layer / 64-dimensional model). It proves end-to-end data acquisition and weight updates; it is not a production model or evidence of multilingual conversational ability. Increase training only after inspecting the corpus audit and loss curve. Do not interpret a falling training loss alone as language quality.

Run it from **GitHub → Actions → Cluster AI starter pretraining → Run workflow**. Defaults are `ben,urd`, 350 MB maximum per archive, and 1,500 steps. You can change these inputs, but keep the first run modest. Hindi must wait for a separately rights-cleared Hindi source.

## Human-reviewed multilingual answer benchmarks

Model quality must be measured separately from training loss. Keep one JSONL record per evaluation task, with a language tag, prompt, reference answer, scoring rubric, source/license attribution, and review status. See [benchmarks/README.md](benchmarks/README.md) for the schema.

Validate a benchmark file:

```bash
python validate_multilingual_benchmark.py --input /path/to/benchmark.jsonl --output artifacts/benchmark_summary.json
```

Before treating it as a gold evaluation set, require every item to be approved by a human reviewer:

```bash
python validate_multilingual_benchmark.py --input /path/to/benchmark.jsonl --require-approved
```

The validator checks structure, duplicate IDs, language tags, attribution fields, and review status. It cannot establish factual correctness or independently verify dataset licenses. Benchmark files stay separate from training data and are excluded from Git.

## Automatic reply length

The model is intended to emit `### End:` when its answer is complete. It should learn to end concise replies sooner and detailed explanations later from varied training examples. Start chat with:

```bash
python chat.py
```

The generation limit is only a safety ceiling, not a user-selected answer length. You can force CPU inference on a low-resource machine:

```bash
python chat.py --max-new-tokens 512 --cpu
```

The chat runner loads the selected checkpoint and samples new tokens from its model weights; it has no hardcoded response dictionary. It stops on the learned assistant end marker and also guards against accidentally continuing into a new user/system turn. A pretraining-only checkpoint can produce text but is not expected to give coherent assistant answers. The runner prints the checkpoint's training stage so this limitation is visible.

## Conversation dataset and admission gate (v0.13)

Conversation training data must be rights-cleared and reviewed before formatting. Each JSONL line contains a conversation and its provenance/review metadata:

```json
{"metadata":{"dataset_id":"my-dataset-v1","source":"Contributor-created examples","license":"CC0-1.0","permission_basis":"created_by_contributor","review_status":"approved"},"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4."}]}
```

Accepted declared permission bases are `created_by_contributor`, `public_domain`, `license_permits_training`, `written_permission`, and `explicit_informed_consent`. The validator requires a non-empty dataset ID, source, license, permission basis, and approved review status. It also checks message roles, non-empty content, turn order, and exact duplicate conversations.

Run the admission gate before formatting:

```bash
python validate_conversation_dataset.py --input /path/to/conversations.jsonl --output artifacts/conversation_validation.json
```

For an exploratory audit that includes pending/rejected review states (never use that output as training approval):

```bash
python validate_conversation_dataset.py --input /path/to/conversations.jsonl --allow-pending-review
```

Before any supervised fine-tuning, create a deterministic conversation-level train/validation split:

```bash
python prepare_sft_data.py --input /path/to/approved_conversations.jsonl --output-dir data/sft --validation-fraction 0.1 --seed 42
```

The script reruns strict admission checks, rejects duplicate conversations, preserves provenance metadata, and splits whole conversations (never individual messages) to prevent turn-level leakage. It writes private `train.jsonl`, `validation.jsonl`, and a source-hash split manifest. The split is reproducible for the same input and seed. Keep these outputs private.\n\n### Assistant-token-masked SFT (v0.15)\n\nThe supervised trainer initializes only from a Cluster AI checkpoint created by this repository. It does not load a third-party pretrained model. Prompt/system/user bytes are retained as context, while loss is masked to assistant reply bytes and the `### End:` marker. Conversation windows are kept separate, and validation is performed on the held-out conversation split.\n\nAfter downloading your own base checkpoint artifact and preparing the approved split locally, run:\n\n```bash\npython train_sft.py \\\n  --init-checkpoint artifacts/cluster_ai.pt \\\n  --train data/sft/train.jsonl \\\n  --validation data/sft/validation.jsonl \\\n  --config configs/sft_cpu.json \\\n  --output-dir artifacts/sft\n```\n\nThe trainer writes `cluster_ai_sft.pt`, `cluster_ai_sft_best.pt`, a CSV loss log, and an SFT report. The default 200-step config is a smoke/starter run, not evidence of useful assistant quality. No actual SFT run is claimed until an approved conversation dataset is supplied and the resulting run artifacts are inspected. Dataset permissions and content quality still require human review.

### Held-out answer-quality review (v0.16)

Use a separate benchmark JSONL file that was not used for training. Every benchmark record must be approved and include a prompt, reference answer, rubric, language tag, and source metadata. Generate candidate answers for human review:

```bash
python evaluate_benchmark.py \\\n  --checkpoint artifacts/sft/cluster_ai_sft_best.pt \\\n  --benchmark data/private/benchmark.jsonl \\\n  --output artifacts/benchmark_review.json \\\n  --cpu
```

The output contains each prompt, model answer, reference answer, and rubric. It deliberately does not invent an automatic correctness score: reviewers must judge the answer against the rubric. Keep private benchmark files and generated review reports out of the public repository. This evaluation measures only the supplied benchmark and does not prove general intelligence or broad language coverage.

### Multilingual benchmark coverage gate (v0.17)

Before interpreting multilingual results, check that the approved held-out benchmark has enough records for each language:

```bash
python audit_language_coverage.py \\\n  --benchmark data/private/benchmark.jsonl \\\n  --require-languages en,hi,ur,bn \\\n  --minimum-per-language 20 \\\n  --output artifacts/language_coverage.json
```

The command fails if any required language is below the minimum or if any record is not approved. This is a dataset coverage check only: it does not verify language identity, factual quality, cultural suitability, or model proficiency. The report lists those limitations explicitly.

Only after the strict validator passes, format the approved file:

```bash
python prepare_conversations.py --input /path/to/approved_conversations.jsonl --output data/conversations.txt
```

This is a metadata and structure gate, not legal verification. It cannot independently prove licenses, consent, factuality, privacy, safety, or language identity. Human review remains mandatory. Do not add private chats or personal data without explicit informed permission.

## Private training files

Raw datasets, processed corpora, conversation JSONL, evaluation text, model checkpoints, and experiment artifacts are excluded by `.gitignore`. The public repository keeps code and preparation scripts, not private training content. The previous tiny `data/train.txt` sample was removed from the latest tree; older Git history may still contain it.

Use only text you created, public-domain material, or datasets whose license permits model training. Do not commit private conversations, personal data, passwords, secrets, or credentials. Keep held-out evaluation data separate. Do not automatically collect user chats for training; feedback must be explicitly opted into and reviewed.

## Quick start (Linux)

Use Python 3.10 or newer and a PyTorch build suitable for your machine. For CUDA, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare_multilingual_data.py --input-dir /path/to/language_data --output data/train.txt
python train.py --config configs/small.json
python chat.py
```

The repository does not include a useful trained checkpoint or a large training corpus yet. A small smoke test is not enough to create a capable assistant.

## Roadmap

- [x] From-scratch decoder-only Transformer.
- [x] UTF-8 byte tokenizer and multilingual corpus preparation.
- [x] Training, validation, and held-out evaluation.
- [x] Multi-turn conversation preparation and learned end marker.
- [x] Per-language held-out evaluation report.
- [x] Add a selective, provenance-aware MOT import pipeline for supported languages.
- [ ] Approve and acquire a rights-cleared Hindi corpus and other target-language corpora.\n- [ ] Assemble a substantial, licensed corpus for each target language.
- [ ] Train and evaluate language-by-language.
- [x] Add a schema and validation gate for human-reviewed multilingual answer-quality benchmarks.\n- [x] Add a rights-metadata and structure admission gate for supervised conversation JSONL.\n- [x] Add deterministic conversation-level train/validation splitting with duplicate/leakage checks.\n- [ ] Implement assistant-token-masked supervised fine-tuning and held-out evaluation.
- [ ] Compare byte tokenizer with multilingual BPE/subword tokenization.
- [ ] Export a mobile inference checkpoint and benchmark Android runtime.

## License

No license has been added yet. Until one is published, normal copyright restrictions apply.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.


### Tokenizer safety and multilingual round-trip tests (v0.18)

The current checkpoint-compatible tokenizer remains UTF-8 byte-level with a fixed 256-token vocabulary. Regression tests cover round-trips across several writing systems, empty input, vocabulary bounds, invalid token IDs, and checkpoint metadata compatibility. These tests verify text encoding/decoding only; they do not demonstrate that the language model understands those languages.

We are keeping the tokenizer format stable for existing checkpoints. A subword tokenizer migration will require a separately versioned vocabulary, checkpoint conversion strategy, and retraining from random initialization rather than silently changing token IDs.


## Real assistant conversation dataset: OpenAssistant OASST1

Cluster AI now has a source importer for the public OpenAssistant OASST1 conversation corpus. OASST1 is a human-generated and human-annotated assistant-style dataset released under Apache-2.0. Its full corpus contains 161,443 messages across 35 languages, but language counts are uneven and do not establish proficiency.

Import a local capped sample:

```bash
python import_oasst1.py --max-conversations 5000
```

Or run **GitHub → Actions → Import OpenAssistant OASST1 conversations → Run workflow**. The workflow downloads the upstream ready-for-export messages, filters for positive upstream review, non-deleted and non-synthetic messages, minimum review count, and zero upstream safety/privacy flags, then uploads a short-lived pending-review artifact. The normalized data stays out of Git.

Every record is deliberately marked `pending_human_review`. Do not change it to approved automatically. The upstream review labels are useful filters, not a guarantee of privacy, correctness, or suitability. A human review and the existing strict admission validator are required before splitting or SFT. See [the OASST1 import guide](data/oasst1/README.md) and [the source registry](data/SOURCES.md).

The importer reports conversation counts by language. Hindi should not be assumed to have meaningful coverage; add and evaluate a separate rights-cleared Hindi dataset before making Hindi capability claims.
