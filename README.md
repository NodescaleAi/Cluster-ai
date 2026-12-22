# Cluster AI

<p align="center">
  <strong>NodeScaleAI · Independent Language Model Research</strong><br/>
  Building a language model from random initialization, with an original-data-first workflow.
</p>

<p align="center">
  <a href="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/ci.yml/badge.svg"/></a>
  <a href="https://github.com/NodescaleAi/Cluster-ai/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/NodescaleAi/Cluster-ai?style=flat"/></a>
  <a href="https://github.com/NodescaleAi/Cluster-ai/issues"><img alt="Issues" src="https://img.shields.io/github/issues/NodescaleAi/Cluster-ai?style=flat"/></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white"/>
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-Transformer-EE4C2C?logo=pytorch&logoColor=white"/>
  <img alt="Model" src="https://img.shields.io/badge/weights-random%20initialization-6f42c1"/>
</p>
<p align="center">
  <a href="docs/index.html"><strong>✦ OPEN THE ANIMATED CLUSTER AI EXPERIENCE ✦</strong></a>
</p>

> **Note:** GitHub README rendering does not run repository CSS or JavaScript. The linked project page is the source-controlled CSS animation experience; README itself stays compatible with GitHub's renderer.


<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#native-data--training">Training</a> ·
  <a href="#evaluation--reproducibility">Evaluation</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

## License and copyright

The **Cluster AI software source code authored and controlled by NodeScaleAI** is licensed under the **GNU Affero General Public License, version 3 only (AGPL-3.0-only)**. See the full [LICENSE](LICENSE) text and [COPYRIGHT](COPYRIGHT) notice.

Copyright (C) 2026 NodeScaleAI. This notice applies only to project-owned material for which NodeScaleAI holds the relevant rights. Third-party components and independently contributed material retain their respective copyright and license terms; see their notices.

**Dataset and model-artifact scope:** the native seed dataset is not relicensed by this software license. Its existing authorization remains limited to internal Cluster AI training; redistribution and public release are not authorized. Do not assume model weights, datasets, generated outputs, trademarks, or external dependencies are covered by this software license unless a separate notice says so.

AGPL-3.0 is a strong copyleft license: when you distribute a covered modified version, or operate a modified version for users over a network, the license includes source-code availability obligations. Review the full license before reuse.

## Overview

**Cluster AI** is an independent language-model engineering and research project by **NodeScaleAI**. The project is developing a decoder-only Transformer that starts with randomly initialized parameters and learns from project-controlled data.

The intended direction is deliberately simple and auditable:

- Build and initialize the model inside this repository.
- Use a UTF-8 byte-level tokenizer with a 256-token vocabulary.
- Create original project data and record its provenance.
- Keep dataset review, rights, and training-readiness checks explicit.
- Train, evaluate, and compare checkpoints with reproducible artifacts.
- Never present a code smoke test or a low training loss as proof of assistant quality.

> **Pretrained-model policy:** the native training path does not initialize from Qwen, Llama, Gemma, or another third-party pretrained checkpoint. Historical checkpoints from earlier experiments are legacy artifacts and must not be described as native-data-only models.

## Project status

<table>
  <tr><th align="left">Area</th><th align="left">Current state</th></tr>
  <tr><td>Model implementation</td><td>Decoder-only Transformer; 256-byte context; byte-level repetition penalty disabled by default to avoid suppressing common UTF-8 bytes</td></tr>
  <tr><td>Tokenizer</td><td>UTF-8 byte tokenizer; 256 token IDs</td></tr>
  <tr><td>Native seed data</td><td>30 short original examples across English, Hindi, and Hinglish</td></tr>
  <tr><td>Data authorization</td><td>Internal Cluster AI training only; redistribution/public release not authorized</td></tr>
  <tr><td>Review provenance</td><td>Project owner accepted the assistant-prepared preliminary screening; this is not independent human or legal verification</td></tr>
  <tr><td>Automated tests</td><td>Latest verified CI run #528 passed, including the v4 candidate audit, review-pack export, and corpus-wide duplicate audit</td></tr>
  <tr><td>Native training</td><td>Corrected 256-byte-context pretraining (2,000 steps) + SFT (200 steps) completed in run #9; SFT validation loss 2.5266. Diagnostic samples remain incoherent, so assistant quality is not established</td></tr>
  <tr><td>Model capability</td><td>Not established; the seed set is far too small for a useful general-purpose assistant</td></tr>
</table>

**Important:** approval metadata in the dataset records the project-owner acceptance decision and its scope. The preliminary screening was performed by an assistant. It does not independently establish every fact, guarantee legal rights, or substitute for specialist review. The data is authorized for internal project training only—not redistribution or public release.

## Contents

- [Overview](#overview)
- [Project status](#project-status)
- [Architecture](#architecture)
- [Repository map](#repository-map)
- [Quick start](#quick-start)
- [Native data and training](#native-data--training)
- [Assistant SFT](#assistant-supervised-fine-tuning)
- [Evaluation and reproducibility](#evaluation--reproducibility)
- [Web chat](#web-chat)\n- [Termux demo](packaging/termux/DEMO.md)
- [Data governance and security](#data-governance-and-security)
- [Testing and CI](#testing-and-ci)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)

## Architecture

```text
                    Cluster AI
                        |
          +-------------+-------------+
          |                           |
    Native data                  Model core
          |                           |
  JSONL conversations       Byte tokenizer (256 IDs)
          |                           |
  Provenance + review        Random initialization
          |                           |
  Dataset audit              Decoder-only Transformer
          |                           |
  Readiness preflight        Train / generate
          |                           |
  Native corpus              Checkpoints + metrics
          |                           |
          +-------------+-------------+
                        |
              Held-out evaluation
                        |
          Human review + reproducible reports
```

### Model components

| Component | Design |
|---|---|
| Model family | Decoder-only Transformer |
| Initialization | Fresh random initialization for native pretraining |
| Tokenization | UTF-8 byte-level, 256 token IDs |
| Training objective | Next-token prediction |
| Assistant tuning | Supervised fine-tuning on assistant response tokens |
| Prompt masking | User/system prompt tokens are excluded from SFT loss |
| Checkpoint safety | Configuration/tokenizer metadata, hashes, atomic writes |
| Resume support | Model, optimizer, step, best loss, and RNG state |
| Generation | Samples from learned model weights; no response dictionary |

Byte-level encoding makes arbitrary UTF-8 text representable. It does **not** mean the model understands every language or script.

## Animated project overview

GitHub sanitizes many embedded CSS and script features inside README files, so the animated visual overview lives in the repository's documentation page instead of relying on unsupported README styling.

- [Open the animated overview source](docs/index.html)
- [View the CSS animation system](docs/styles.css)

The page uses lightweight CSS-only motion, responsive layout, and a `prefers-reduced-motion` fallback. It is source-controlled here; it is not claimed to be publicly hosted unless GitHub Pages is configured for this repository.

## Repository map

| Path | Purpose |
|---|---|
| `cluster_ai/` | Model, tokenizer, and core implementation |
| `data/native/` | Original native conversation data and review records |
| `data/evaluation/` | Held-out evaluation data (keep restricted) |
| `configs/` | Model and training configurations |
| `tests/` | Unit and integration tests |
| `scripts/` | Audits and engineering utilities |
| `artifacts/` | Generated reports, metrics, and checkpoints (normally local/CI output) |
| `train.py` | Next-token pretraining loop |
| `train_sft.py` | Assistant supervised fine-tuning |
| `chat.py` | Checkpoint-based text generation |
| `audit_native_dataset.py` | Native dataset structure/provenance/review audit |
| `audit_native_conversation_quality.py` | Non-approving conversation quality triage |
| `native_training_preflight.py` | Read-only training-readiness check |
| `audit_training_run.py` | Training-run artifact integrity audit |
| `evaluate.py` | Held-out text evaluation |
| `demo_evaluate.py` | Multilingual generation diagnostics and human-review report |
| `compare_evaluations.py` | Compatible evaluation report comparison |

## Quick start

### Requirements

- Python 3.11 or newer
- PyTorch (install a build compatible with your environment)
- Dependencies listed in `requirements.txt`

### Install

```bash
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### Run the test suite

```bash
python -m unittest discover -s tests -v
```

### Inspect a checkpoint

After a valid checkpoint exists:

```bash
python chat.py --checkpoint artifacts/native_pretrain/cluster_ai.pt --cpu
```

The command requires a trained checkpoint at the supplied path. A randomly initialized model or a successful generation call is not evidence of useful language ability. Byte-token sampling defaults to no repetition penalty because repeatedly used byte IDs include ordinary letters and spaces; an optional penalty can be set explicitly for experiments.

## Native data & training

The current seed dataset is:

`data/native/cluster_native_v1.jsonl`

It contains 30 short examples in English, Hindi, and Hinglish. This is a bootstrap dataset for pipeline engineering—not a sufficient language-model corpus.

### v4 multilingual dialogue candidates

The v4 candidate pack adds nine AI-generated, three-exchange drafts: three English, three Hindi (Devanagari), and three Hinglish. Topics include Python basics, debugging, software design, model evaluation, data quality, AI fundamentals, and responsible AI. All nine are explicitly marked as AI-generated drafts. Their content review is recorded as approved in a separate `content_review_status` / `content_review_audit` trail, while the overall `review_status` remains pending and rights clearance remains unresolved. The audit reports these two gates independently; content approval alone never makes a record training-ready. They are not included in any training run.

CI exports a separate v4 human-review sheet and runs structural, coverage, corpus-duplicate, and non-approving quality audits. Reviewers must make independent content decisions and separately verify a documented rights basis before any approval.

### Conversation quality triage (review aid only)

Run the non-approving quality report across all native datasets:

```bash
python audit_native_conversation_quality.py \
  --output artifacts/native_conversation_quality.json
```

It summarizes language labels, conversation depth, short assistant turns, repeated answers, and unusually long messages. Flags are review prompts only: this tool does not approve records, determine language fluency, verify facts, or clear rights. AI-generated candidate records remain pending until the separate human content and rights gates are satisfied.

### 1. Audit the dataset

```bash
python audit_native_dataset.py \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_dataset_audit.json
```

The audit checks structure, declared provenance, record states, review evidence, and related dataset invariants. It cannot independently prove that declarations are true or establish legal ownership. Its report also lists `training_eligible_records`, `training_ineligible_records`, eligible example IDs, and per-record blockers. Eligibility is derived from all required approval and rights gates; it is never a manually asserted flag.

### 2. Run the read-only preflight

```bash
python native_training_preflight.py \
  --dataset data/native/cluster_native_v1.jsonl \
  --config configs/native_cpu.json \
  --output artifacts/native_training_preflight.json
```

Add `--require-ready` in automation to return a non-zero exit code if a required gate is blocked. Preflight does not approve records, prepare a corpus, or start training.

### 3. Prepare the native-only corpus

Only after the audit and readiness gate pass:

```bash
python prepare_native_corpus.py \
  --input data/native/cluster_native_v1.jsonl \
  --output data/native/native_pretrain.txt \
  --manifest artifacts/native_corpus_manifest.json
```

The preparation command enforces the dataset gate and writes a SHA-256 manifest for the prepared corpus.

### 4. Run the small CPU experiment

The current `configs/native_cpu.json` configuration specifies 100 maximum optimizer steps.

```bash
python train.py --config configs/native_cpu.json --max-steps 100
```

This is an **engineering smoke experiment**. With only 30 short examples, it cannot establish useful assistant behavior, factual reliability, or multilingual competence.

### 5. Optional GitHub Actions workflow

The [Native-only Cluster AI training workflow](https://github.com/NodescaleAi/Cluster-ai/actions/workflows/native-training.yml) can be manually dispatched. It runs repository tests, requires the native dataset audit to report `training_ready`, prepares the corpus, trains from random initialization, and uploads run artifacts.

The workflow is fail-closed: if the dataset audit does not pass the readiness gate, training stops before corpus preparation. A passing standard CI workflow is not the same as a successful native training run.

## Assistant supervised fine-tuning

The repository includes a supervised fine-tuning (SFT) path for assistant-style conversations.

The intended sequence is:

1. Complete native-data governance and readiness checks.
2. Create a fresh native pretraining checkpoint.
3. Create conversation-level training and validation splits.
4. Fine-tune only on approved assistant examples.
5. Evaluate on a genuinely held-out benchmark.
6. Have generated answers reviewed by people.

Create deterministic conversation-level splits:

```bash
python prepare_sft_data.py \
  --input data/native/cluster_native_v1.jsonl \
  --output-dir data/sft \
  --validation-fraction 0.1 \
  --seed 42 \
  --stratify-language
```

Fine-tune a native checkpoint:

```bash
python train_sft.py \
  --init-checkpoint artifacts/native_pretrain/cluster_ai.pt \
  --train data/sft/train.jsonl \
  --validation data/sft/validation.jsonl \
  --config configs/sft_cpu.json \
  --output-dir artifacts/sft \
  --cpu
```

The SFT objective masks user/system prompt tokens and optimizes assistant response tokens. SFT windows now overlap their conditioning context while assigning each target byte to only one window. The native model context is 256 UTF-8 bytes. The data tooling keeps whole conversations together to reduce train/validation leakage.

Chat with an SFT checkpoint:

```bash
python chat.py --checkpoint artifacts/sft/cluster_ai_sft.pt --cpu
```

The corrected run is available as [workflow run #9](https://github.com/NodescaleAi/Cluster-ai/actions/runs/51025058728). Its checkpoint uses 256-byte context and context-overlapping SFT windows. However, its diagnostic samples are still incoherent; 30 short examples remain insufficient to produce a reliable assistant.

## Evaluation & reproducibility

Training loss is a diagnostic—not a quality score. Cluster AI includes tools to make experiments easier to inspect and compare.

### Evaluate a checkpoint

```bash
python evaluate.py \
  --checkpoint artifacts/native_pretrain/cluster_ai.pt \
  --text-file data/evaluation/heldout.txt \
  --batch-size 16 \
  --output artifacts/evaluation.json
```

### Run multilingual generation diagnostics

The demo evaluator runs the same fixed prompt set with deterministic per-prompt seeds and records empty outputs, possible Unicode replacement characters, leaked conversation markers, repeated character n-grams, and per-language summaries. It creates explicit pending human-review fields for correctness, helpfulness, language quality, and safety; automated flags are not quality judgments.

```bash
python demo_evaluate.py \
  --checkpoint artifacts/native_sft/model/cluster_ai_sft_best.pt \
  --prompts data/evaluation/demo_prompts_v1.jsonl \
  --output artifacts/generation_quality_v2.json \
  --max-new-tokens 96 --temperature 0.8 --top-k 40 \
  --repetition-penalty 1.0 --seed 42 --cpu
```

To compare decoding settings fairly, run this command again with the same checkpoint, prompt file, seed, and all settings except the one being tested, using a different output path. The report records the settings. The current nine prompts are smoke tests only, not a validated benchmark.

### Compare two compatible reports

```bash
python compare_evaluations.py \
  --baseline artifacts/baseline_eval.json \
  --candidate artifacts/candidate_eval.json \
  --output artifacts/evaluation_comparison.json
```

Comparisons require matching evaluation data, tokenizer, settings, and token counts. A lower next-token loss does not prove better conversations, factual accuracy, safety, or helpfulness.

### Audit a training run

```bash
python audit_training_run.py \
  --manifest artifacts/native_pretrain/training_run.json \
  --output artifacts/training_run_audit.json
```

Run manifests and checkpoint metadata record hashes and configuration details to help detect accidental mismatches. Hashes identify bytes; they do not prove data quality, ownership, or model capability.

### Protect held-out evaluation data

Keep benchmark prompts and reference answers out of training files. The repository also includes a leakage audit:

```bash
python audit_evaluation_leakage.py \
  --training data/sft/train.jsonl \
  --benchmark data/evaluation/native_eval_v1.jsonl \
  --output artifacts/evaluation_leakage_audit.json
```

This check detects exact normalized text overlap. It does not detect paraphrases or semantic leakage.

## Termux CLI

The repository includes a Termux-oriented command-line interface. Its read-only diagnostic can be run with:

```sh
clusterai --doctor
```

The doctor checks the installed source, PyTorch import, and configured local checkpoint. It does not train a model. Android compatibility and package-release readiness must be verified on a real target device; a passing GitHub runner test does not prove Termux compatibility.

## Data governance and security

- Use original project-authored material or contributions with explicit, documented permission.
- Keep the current seed data restricted to the authorized internal training purpose.
- Do not redistribute or publicly release the current seed dataset.
- Do not add private chats, personal information, credentials, secrets, or scraped third-party corpora.
- Keep evaluation answer keys restricted until blind review is complete.
- Keep new contributions pending until the required checks and rights review are complete.
- Do not infer legal rights, factual correctness, or safety from a metadata flag alone.
- Do not publish local checkpoints, private datasets, access tokens, or personal review information.

The current 30-record seed has project-owner acceptance of an assistant-prepared preliminary screening report. That provenance must remain visible; it must not be described as independent human verification or legal certification.

## Testing and CI

The GitHub Actions test workflow checks the repository's engineering paths, including:

- Unit tests
- Termux launcher syntax
- Synthetic training and checkpoint-resume recovery
- Evaluation comparison and training-run audit CLIs
- Transformer forward pass, backward pass, and generation smoke test
- Model initialization and parameter-count checks
- Native tokenizer integrity
- Native dataset audit and review-pack integrity

**Latest verified result:** CI run [#517](https://github.com/NodescaleAi/Cluster-ai/actions/runs/51028682273) passed, including the byte-safe sampling tests and multilingual generation-diagnostics v2 tests.

CI validates code execution in the GitHub runner environment. It does not mean the native training workflow ran, a checkpoint was trained on the native dataset, or the model is a capable assistant.

## Known limitations

- Thirty short seed examples are far too little data for a general-purpose assistant.
- Byte-level Unicode support is not multilingual understanding.
- A working tokenizer, Transformer, or generation loop does not imply useful responses.
- Training loss and perplexity are narrow statistical measurements.
- Automated screening and metadata checks cannot independently establish legal rights or guarantee review quality.
- Android/Termux performance and packaging need separate device-level verification.
- A corrected native pretraining + SFT run has completed (workflow run #9), but diagnostic generations remain incoherent and assistant capability is not established.

## Roadmap

| Stage | Goal | Exit evidence |
|---|---|---|
| Engineering foundation | Model, tokenizer, training, checkpoint lifecycle | Automated tests and reproducible smoke checks |
| Native data governance | Original examples, provenance, review, rights | Audited dataset and documented authorization |
| First native experiment | Fresh-init 100-step CPU run | Corpus manifest, run manifest, checkpoints, metrics |
| Assistant SFT | Assistant-target training | SFT metrics and checkpoint |
| Evaluation | Blind held-out testing and human review | Reproducible reports and reviewed outputs |
| Scale-up | Expand original data and improve training | Larger validated dataset and repeatable quality gains |
| Device support | Termux packaging and Android validation | Verified install and inference on target hardware |

---

<p align="center">
  <strong>NodeScaleAI · Cluster AI</strong><br/>
  <sub>Research first. Reproducibility always. No capability claims without evidence.</sub>
</p>
