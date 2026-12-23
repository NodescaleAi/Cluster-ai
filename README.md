# Cluster AI

<p align="center">
  <strong>NodeScaleAI · Native Language Model Research</strong><br>
  An experimental language model built from random initialization, with an original-data-first and reproducible engineering workflow.
</p>

<p align="center">
  <a href="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml"><img src="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/NodescaleAi/Cluster-ai/stargazers"><img src="https://img.shields.io/github/stars/NodescaleAi/Cluster-ai?style=flat" alt="GitHub stars"></a>
  <a href="https://github.com/NodescaleAi/Cluster-ai/issues"><img src="https://img.shields.io/github/issues/NodescaleAi/Cluster-ai?style=flat" alt="Open issues"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-Transformer-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Initialization-Random-7952B3" alt="Random initialization">
  <img src="https://img.shields.io/badge/License-AGPL--3.0--only-blue" alt="AGPL-3.0-only">
</p>

<p align="center">
  <a href="docs/index.html"><strong>Explore the animated project overview →</strong></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#features">Features</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training">Training</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

> **Project status — experimental research.** The model, tokenizer, training loop, checkpointing and evaluation tools are implemented. The current model is very small and its generated samples are not yet coherent enough to claim useful assistant capability. This repository documents real progress, not a production-ready AI product.

## Overview

**Cluster AI** is an independent language-model engineering project by **NodeScaleAI**. Its native training path builds a decoder-only Transformer from randomly initialized parameters and trains it using project-controlled data.

The project focuses on:

- A native model implementation rather than loading third-party pretrained weights.
- UTF-8 byte-level tokenization.
- Auditable data provenance, review and rights gates.
- Reproducible pretraining and assistant fine-tuning experiments.
- Checkpoint integrity, safe resume and automated tests.
- Held-out evaluation and human review of generated answers.

**Pretrained weights policy:** the native path does not initialize from Qwen, Llama, Gemma or another third-party pretrained checkpoint. Historical experiments, if present, are not evidence of native-data-only training.

## Current status

| Area | Current state |
|---|---|
| Model | Small decoder-only Transformer |
| Initialization | Random initialization for native pretraining |
| Tokenizer | UTF-8 byte tokenizer; 256 token IDs |
| Context | 256 bytes in the current native configuration |
| Training | Next-token pretraining and assistant SFT pipelines |
| Checkpointing | Metadata, hashes, atomic writes and resume support |
| Native seed corpus | 30 short examples across English, Hindi and Hinglish |
| Candidate data | Additional v2–v4 candidate records exist; they are not automatically training-eligible |
| Latest completed native run | 2,000 pretraining steps + 200 SFT steps; SFT validation loss 2.5266 |
| Observed generation quality | Diagnostic samples remain incoherent; assistant capability is not established |
| Python assistant evaluation | 18 evaluation prompts added across English, Hindi and Hinglish; evaluation-only, not training data |
| Public release | Dataset and model-weight distribution are not currently cleared |

The 30-record seed set is a pipeline bootstrap, not a sufficient corpus for a reliable assistant. A completed training run or a lower loss does not establish factuality, helpfulness, safety or language fluency.

## Features

Cluster AI is being developed as a native, inspectable language-model stack. The features below describe what the repository implements today—not a claim that the current checkpoint is already a capable chatbot.

### Native model core

| Feature | What it does | Status |
|---|---|---|
| Decoder-only Transformer | Project-owned model implementation | Implemented |
| Random initialization | Starts native training without third-party pretrained weights | Implemented |
| UTF-8 byte tokenizer | Represents text using 256 byte IDs | Implemented |
| Context-aware generation | Generates from a trained checkpoint | Implemented; quality experimental |
| CPU training path | Runs small native experiments without a GPU | Implemented |

### Training and fine-tuning

- **Next-token pretraining** — trains the model on an eligible native text corpus.
- **Assistant SFT** — fine-tunes on conversation examples and masks prompt tokens from the response loss.
- **Conversation-level splitting** — creates train/validation splits without splitting one conversation across both sets.
- **Checkpoint recovery** — stores metadata and integrity information and supports safe resume workflows.
- **Training-run audits** — checks run manifests and generated artifacts.

### Multilingual and data tooling

- **Unicode-safe input** — byte-level encoding can represent UTF-8 text, including Hindi and Hinglish.
- **Language coverage audits** — inspect language distribution and dataset coverage.
- **Script and encoding audits** — check multilingual data for encoding and script issues.
- **Conversation quality review** — inspect candidate examples before they become training material.
- **Rights evidence registry** — tracks evidence and permitted use scopes separately from content approval.
- **Fail-closed preflight** — blocks training when required review or rights conditions are not met.

### Evaluation and developer tools

- **Generation diagnostics** — flags empty output, replacement characters, leaked control markers and repetition patterns.
- **Held-out Python assistant prompts** — an 18-prompt evaluation-only set across English, Hindi and Hinglish.
- **Evaluation comparison** — compares compatible baseline and candidate reports.
- **Benchmark validation** — validates multilingual benchmark structure and review metadata.
- **Termux diagnostics** — checks the local Android/Termux environment and configured checkpoint.

### Feature availability

| Area | Available now | Not yet established |
|---|---|---|
| Model | Native Transformer and byte tokenizer | Reliable assistant-quality answers |
| Training | Pretraining, SFT, checkpointing | Large-scale training results |
| Languages | UTF-8 representation and language audits | Proven fluency across languages |
| Evaluation | Diagnostics, prompt sets and benchmark validation | Strong independent benchmark scores |
| Runtime | Python CLI and Termux diagnostics | Production Android app or hosted API |
| Data governance | Review and rights-gate tooling | Public dataset or weight release clearance |

## Benchmarks

Cluster AI includes tooling for reproducible multilingual benchmark preparation and validation. Benchmark files are kept separate from training data to reduce evaluation leakage.

- [Benchmark format and review requirements](benchmarks/README.md)
- [Generation evaluation guide](docs/GENERATION_EVALUATION.md)
- [Evaluation leakage audit](audit_evaluation_leakage.py)
- [Language coverage audit](audit_language_coverage.py)
- [Native dataset coverage audit](audit_native_coverage.py)

**No public model-quality score is claimed yet.** The current small native checkpoint's diagnostic samples are not coherent enough to report a meaningful assistant benchmark result. Benchmark validation checks structure and review metadata; it does not independently prove factual accuracy or rights.


## Architecture

```text
                   CLUSTER AI
                       |
          +------------+-------------+
          |                          |
      Native data                 Model core
          |                          |
   JSONL conversations        Byte tokenizer (256 IDs)
          |                          |
   Provenance + review         Random initialization
          |                          |
    Dataset audit             Decoder-only Transformer
          |                          |
  Readiness preflight          Pretrain / SFT
          |                          |
          +------------+-------------+
                       |
               Checkpoints + metrics
                       |
              Held-out evaluation
                       |
                Human review
```

### Model design

| Component | Current design |
|---|---|
| Model family | Decoder-only Transformer |
| Tokenization | UTF-8 byte-level |
| Vocabulary | 256 byte IDs |
| Training objective | Next-token prediction |
| Assistant tuning | Supervised fine-tuning |
| SFT loss | Assistant response tokens; prompt tokens masked |
| Context window | 256 bytes |
| Generation | Samples from learned checkpoint weights |

Byte-level encoding makes UTF-8 input representable. It does **not** mean the model already understands every language.

## Repository map

| Path | Purpose |
|---|---|
| `cluster_ai/` | Model, tokenizer and core implementation |
| `data/native/` | Native conversation data and review records |
| `data/evaluation/` | Evaluation prompts and held-out material |
| `configs/` | Model and training configurations |
| `tests/` | Unit and integration tests |
| `docs/` | Project documentation and animated overview |
| `artifacts/` | Local reports, metrics and checkpoints |
| `train.py` | Native next-token pretraining |
| `train_sft.py` | Assistant supervised fine-tuning |
| `chat.py` | Checkpoint-based generation |
| `native_training_preflight.py` | Read-only training readiness checks |
| `audit_native_dataset.py` | Dataset structure and eligibility audit |
| `audit_training_run.py` | Training-run artifact audit |
| `evaluate.py` | Held-out text evaluation |
| `demo_evaluate.py` | Generation diagnostics |
| `compare_evaluations.py` | Evaluation report comparison |

## Quick start

### Requirements

- Python 3.11 or newer
- PyTorch compatible with your platform
- Packages in `requirements.txt`

### Install

```bash
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

### Open a trained checkpoint

```bash
python chat.py --checkpoint artifacts/sft/cluster_ai_sft.pt --cpu
```

Use the checkpoint path produced by your own training run. A successful command only proves that inference executed; it does not prove that the model produces useful answers.

## Training

The native data workflow is deliberately fail-closed. Dataset content review and rights authorization are separate gates. A record must pass all required checks before it can enter an eligible training corpus.

### 1. Audit native data

```bash
python audit_native_dataset.py \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/native_dataset_audit.json
```

### 2. Check training readiness

```bash
python native_training_preflight.py \
  --dataset data/native/cluster_native_v1.jsonl \
  --config configs/native_cpu.json \
  --output artifacts/native_training_preflight.json
```

Add `--require-ready` in automation when a blocked dataset must stop the pipeline. Preflight is read-only: it does not approve records or start training.

### 3. Prepare the corpus

Only proceed after the dataset audit and preflight pass:

```bash
python prepare_native_corpus.py \
  --input data/native/cluster_native_v1.jsonl \
  --output data/native/native_pretrain.txt \
  --manifest artifacts/native_corpus_manifest.json
```

### 4. Run a small CPU experiment

```bash
python train.py --config configs/native_cpu.json --max-steps 100
```

This is an engineering smoke experiment, not a route to production-quality language ability.

### Assistant fine-tuning

Create conversation-level splits:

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

The SFT pipeline masks user/system prompt tokens and trains on assistant response tokens. Its windowing logic carries context across windows while supervising each target byte once.

## Evaluation

Evaluation is separate from training. Keep held-out prompts and reference answers out of training files.

### Generation diagnostics

```bash
python demo_evaluate.py \
  --checkpoint artifacts/sft/cluster_ai_sft.pt \
  --prompts data/evaluation/demo_prompts_v1.jsonl \
  --output artifacts/generation_quality.json \
  --max-new-tokens 96 \
  --temperature 0.8 \
  --top-k 40 \
  --repetition-penalty 1.0 \
  --seed 42 \
  --cpu
```

The diagnostics report generation issues such as empty output, replacement characters, leaked conversation markers and repeated character patterns. These are descriptive signals, not semantic quality scores.

### Python assistant prompt set

The repository includes 18 Python-help prompts covering beginner concepts such as variables, lists, dictionaries, functions, loops, syntax errors and conditionals. The prompts are split across English, Hindi and Hinglish.

File: `data/evaluation/python_assistant_prompts_v1.jsonl`

This is an evaluation prompt set only. It is not approved training material and does not contain a reviewed answer key. Model outputs still need human assessment for correctness, clarity and usefulness.

### Compare evaluation reports

```bash
python compare_evaluations.py \
  --baseline artifacts/baseline_eval.json \
  --candidate artifacts/candidate_eval.json \
  --output artifacts/evaluation_comparison.json
```

Compare only reports produced with matching evaluation data, tokenizer and compatible settings. Loss and repetition metrics alone cannot establish answer quality.

### Audit a training run

```bash
python audit_training_run.py \
  --manifest artifacts/native_pretrain/training_run.json \
  --output artifacts/training_run_audit.json
```

## Termux

Cluster AI includes a Termux-oriented CLI diagnostic:

```bash
clusterai --doctor
```

It checks the local environment and configured checkpoint. It does not train a model. Android compatibility, memory use and packaging still require verification on actual target devices.

## Data governance

- Prefer original project-authored material and contributions with documented permission.
- Keep the current seed dataset restricted to its authorized internal-training purpose.
- Do not redistribute the current seed dataset or publish model weights as if their rights were cleared.
- Keep candidate records pending until the separate content and rights gates are satisfied.
- Do not add private conversations, personal information, credentials or access tokens.
- Keep evaluation answer keys restricted until blind review is complete.
- Metadata and automated audits do not independently prove ownership, permission or factual correctness.

**License scope matters:** the AGPL-3.0-only license applies to covered project software. It does not automatically license datasets, model weights, generated outputs, trademarks or third-party dependencies.

## Testing and CI

The GitHub Actions test workflow exercises the engineering code, including unit tests, model smoke tests, checkpoint recovery, evaluation utilities, dataset audits and CLI checks.

- [View test workflow](https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml)
- [Open issues](https://github.com/NodescaleAi/Cluster-ai/issues)
- [Browse source](https://github.com/NodescaleAi/Cluster-ai)

A passing CI run means the tested code paths passed in the GitHub runner environment. It does not mean a new training run completed or that model quality has been established.

## Roadmap

- [x] Native decoder-only Transformer implementation
- [x] UTF-8 byte tokenizer
- [x] Native pretraining and assistant SFT pipelines
- [x] Checkpoint integrity and recovery tests
- [x] Dataset review and rights-gate tooling
- [x] Generation diagnostics and report comparison
- [x] Python assistant evaluation prompt set
- [ ] Expand original, reviewed and rights-cleared training material
- [ ] Run repeatable Python-assistant evaluations on held-out data
- [ ] Improve answer correctness and language quality
- [ ] Verify Android/Termux performance and packaging
- [ ] Establish separate, documented rights clearance before any public dataset or weight release

## Known limitations

- The model is very small and is not a general-purpose assistant.
- The current native seed corpus is too small for reliable language generation.
- Existing native-run diagnostic samples remain incoherent.
- Byte-level Unicode support does not guarantee multilingual competence.
- Automated checks cannot replace human content review or legal rights verification.
- Android packaging and device performance are not yet established.

## License

The project software is licensed under **GNU Affero General Public License v3.0 only (AGPL-3.0-only)**. See [LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT).

Copyright (C) 2026 NodeScaleAI. Third-party components and independently contributed material retain their applicable notices and terms.

---

<p align="center">
  <strong>NodeScaleAI · Cluster AI</strong><br>
  <sub>Build carefully. Measure honestly. Improve continuously.</sub>
</p>
