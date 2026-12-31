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

## ✨ Project pulse

A quick live view of Cluster AI's development, using GitHub's own repository pages rather than external image widgets.

| Project metric | Open live data |
|---|---|
| ⭐ Community stars | [View stargazers](https://github.com/NodescaleAi/Cluster-ai/stargazers) |
| 🍴 Repository forks | [View network](https://github.com/NodescaleAi/Cluster-ai/network/members) |
| 👀 Watchers | [View watchers](https://github.com/NodescaleAi/Cluster-ai/watchers) |
| 🧑‍💻 Contributors | [Meet contributors](https://github.com/NodescaleAi/Cluster-ai/graphs/contributors) |
| 📈 Commit activity | [View development graph](https://github.com/NodescaleAi/Cluster-ai/graphs/commit-activity) |
| 🐛 Issues and ideas | [Open issues](https://github.com/NodescaleAi/Cluster-ai/issues) |
| 🔀 Pull requests | [Review pull requests](https://github.com/NodescaleAi/Cluster-ai/pulls) |
| 🧩 Languages | [Explore repository languages](https://github.com/NodescaleAi/Cluster-ai) |

## 🌍 GitHub Star History & Global Rank

Track Cluster AI's community growth and live GitHub star ranking.

<p align="center">
  <a href="https://www.star-history.com/NodescaleAi/Cluster-ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=NodescaleAi/Cluster-ai&type=rank&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=NodescaleAi/Cluster-ai&type=rank" />
      <img alt="Star History Global Rank" src="https://api.star-history.com/badge?repo=NodescaleAi/Cluster-ai&type=rank" />
    </picture>
  </a>
</p>
## GitHub Global Rank

[![Star History Rank](https://api.star-history.com/badge?repo=NodescaleAi/Cluster-ai&type=rank)](https://www.star-history.com/NodescaleAi/Cluster-ai)
[![Star History Chart](https://api.star-history.com/svg?repos=NodescaleAi/Cluster-ai&type=Date)](https://star-history.com/#NodescaleAi/Cluster-ai&Date)

Global rank measures GitHub repository popularity by stars, not AI model quality. The badge is provided by Star History and may display no rank when the repository is not yet ranked.

## 🧭 Explore Cluster AI

| Destination | Explore |
|---|---|
| [📈 Star history](https://star-history.com/#NodescaleAi/Cluster-ai&Date) | Community stars over time |
| [⚙️ Actions](https://github.com/NodescaleAi/Cluster-ai/actions) | Tests and research workflow runs |
| [🧪 Automated tests](https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml) | Engineering checks |
| [🗺️ Roadmap](#roadmap) | What's done and what's next |
| [🐛 Issues](https://github.com/NodescaleAi/Cluster-ai/issues) | Bugs and ideas |
| [💬 Discussions](https://github.com/NodescaleAi/Cluster-ai/discussions) | Project conversations |

---


<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#features">Features</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#coverage">Coverage</a> ·
  <a href="#language-support">Language</a> ·
  <a href="#cost">Cost</a> ·
  <a href="#download">Download</a> ·
  <a href="#build">Build</a> ·
  <a href="#license">License</a>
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


## Benchmark

<p align="center">
  <a href="docs/GENERATION_EVALUATION.md">Evaluation method</a> ·
  <a href="benchmarks/README.md">Benchmark format</a> ·
  <a href="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml">Automated tests</a>
</p>

The current checkpoint has **no publishable answer-quality score**. The latest documented native run completed 2,000 pretraining steps and 200 SFT steps, with SFT validation loss 2.5266; its diagnostic generations were still incoherent. Loss is not a measure of helpfulness or factual accuracy.

| Evaluation area | Current evidence | Result |
|---|---|---|
| Native training | Run #9: 2,000 pretraining + 200 SFT steps | Completed |
| SFT validation loss | 2.5266 | Recorded; not a quality score |
| Python assistant prompts | 18 held-out prompts in English, Hindi and Hinglish | Prompt set exists; model score not established |
| Human-reviewed benchmark | Validator and inference-capture workflow | Tooling exists; no public score claimed |
| General assistant quality | Diagnostic samples | Not established |

## Coverage

This section reports the project's current implementation scope, not a fabricated percentage-complete meter.

| Component | Current coverage |
|---|---|
| Model core | Small decoder-only Transformer |
| Tokenizer | 256-ID UTF-8 byte vocabulary |
| Context | 256 bytes in the current native configuration |
| Training | Next-token pretraining and assistant SFT |
| Checkpointing | Metadata, hashes, atomic writes and resume support |
| Data governance | Content review, rights registry and fail-closed preflight |
| Evaluation | Generation diagnostics, held-out prompts and benchmark validation |
| Automated checks | Python unit-test suite and GitHub Actions workflow |

The seed corpus currently contains 30 short records across English, Hindi and Hinglish. Additional candidate records are tracked separately and are not automatically eligible for training. See [finalization status](docs/FINALIZATION_STATUS.md) for release boundaries.

## Language support

The byte tokenizer can encode UTF-8 text, so Hindi, English, Hinglish and other Unicode text can be represented at the input level.

| Language area | What is implemented | What this does not prove |
|---|---|---|
| English | UTF-8 byte representation and evaluation prompts | Reliable English answers |
| Hindi | UTF-8 byte representation and evaluation prompts | Fluent Hindi generation |
| Hinglish | UTF-8 byte representation and evaluation prompts | Natural code-switching |
| Other Unicode scripts | Representable by byte encoding | Trained coverage or language proficiency |

**Translation is not yet a verified product feature.** The repository does not claim a completed translation system or measured translation accuracy.

## Cost

Cluster AI's native training code is designed to run locally and does not require a paid model API.

- **Model API charges:** none required by the native training path.
- **Software license:** AGPL-3.0-only for covered project software.
- **Compute:** uses the CPU or supported accelerator available on the machine.
- **Actual cost:** depends on the user's device, electricity, storage and any optional hosted infrastructure.

No universal dollar estimate is published because hardware and runtime conditions vary. The current small CPU configuration is for engineering experiments, not efficient large-scale training.

## Download

There is currently no verified, production-ready APK, desktop installer, hosted model endpoint or public model-weight release to download.

Get the source:

```bash
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai
```

Training checkpoints and local evaluation artifacts are generated by running the project. Dataset and model-weight distribution remain subject to their separate rights gates.

## Automatic local-only web knowledge

Cluster AI does not use a teacher API, hosted LLM, Groq, OpenRouter, or an API key for answering. Each ordinary chat message:

1. Searches DuckDuckGo for up to three live results.
2. Saves available snippets/page text and source URLs to `~/.clusterai/knowledge.sqlite3`.
3. Passes the question and compact retrieved notes to the locally loaded Cluster AI checkpoint.
4. Prints the source URLs below the answer.
5. If live search is unavailable, retrieves matching saved notes for offline use.

The repository also has a bounded background collector: `python self_learn.py --rounds 1`. The scheduled native research workflow runs a limited collection cycle every six hours. This collection adds retrieval notes, not model weights.

**Important distinction:** saving Internet pages makes them searchable knowledge for retrieval; it does not automatically teach the neural network. The native training workflow remains separate and must use reviewed, rights-cleared training data. Random web pages are not silently added to training.

**Model limitation:** answers are generated by the project's local checkpoint. The current small native model has not yet demonstrated coherent general-assistant quality. Web search can provide evidence, but it cannot by itself make a weak checkpoint reason like Gemini or ChatGPT.

## Assistant tools (experimental)

The terminal assistant now exposes explicit tool commands alongside its native Transformer:

| Tool | Command | What it does |
|---|---|---|
| Web search | `/search QUERY` | Searches public web results and stores readable pages with source URLs |
| Webpage reader | `/open https://example.com` | Extracts readable text from a public webpage |
| Python interpreter | `/python print(6 * 7)` | Runs user-entered Python in a separate process with a short timeout |
| Research answer | `/web QUESTION` | Searches sources and produces an extractive, source-linked answer |

The existing `/learn TOPIC` command saves research notes for later retrieval. Saved web pages are **retrieval-only**: they do not silently enter the model's training corpus or change model weights. Training still requires the repository's independent dataset review and rights gates.

**Search provider status:** the current keyless search implementation uses DuckDuckGo HTML results, not Google Search Grounding. A Google-backed provider is not configured. Do not describe this feature as Google-powered until a supported Google API integration and credentials are configured.

**Python execution warning:** `/python` runs code with the local user's operating-system permissions. The subprocess timeout is a reliability limit, not a security sandbox. Only run code you trust; do not expose this command to untrusted remote users.

These tools are experimental and do not make the small native model equivalent to Gemini. Tool access and model reasoning quality are separate capabilities.

## Build

### Requirements

- Python 3.11+
- PyTorch compatible with the host platform
- Dependencies listed in `requirements.txt`

### Set up the development environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\\Scripts\\Activate.ps1
```

### Run the test suite

```bash
python -m unittest discover -s tests -v
```

### Run a small native CPU experiment

```bash
python train.py --config configs/native_cpu.json --max-steps 100
```

This is a smoke experiment. It does not create a production-ready assistant.

### Run checkpoint-backed chat

```bash
python chat.py --checkpoint PATH_TO_YOUR_CHECKPOINT --cpu
```

Replace the path with a checkpoint created by your own training run.

### CI and engineering checks

The repository uses GitHub Actions for automated tests. A passing workflow confirms only the tested code paths in that runner; it does not certify model quality, Android packaging or public-release rights.

<p align="center">
  <a href="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml"><img src="https://github.com/NodescaleAi/Cluster-ai/actions/workflows/tests.yml/badge.svg" alt="Cluster AI tests"></a>
  <a href="https://github.com/NodescaleAi/Cluster-ai/issues"><img src="https://img.shields.io/github/issues/NodescaleAi/Cluster-ai" alt="Open issues"></a>
  <a href="https://github.com/NodescaleAi/Cluster-ai/stargazers"><img src="https://img.shields.io/github/stars/NodescaleAi/Cluster-ai" alt="GitHub stars"></a>
</p>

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

### 1. Prepare the owner-authorized internal copy

The v1 seed records have a project-owner approval for internal training only. This command preserves the source file and writes a separate local training copy and rights registry:

```bash
python prepare_owner_authorized_training.py \
  --input data/native/cluster_native_v1.jsonl \
  --output data/native/cluster_native_v1.training.jsonl \
  --rights-registry artifacts/rights_registry_v1.json
```

This path only accepts original Cluster AI project-owner seeds. Contributor or third-party records still need independent rights evidence. The local training copy and model weights are not cleared for public distribution.

### 2. Check training readiness

```bash
python native_training_preflight.py \
  --dataset data/native/cluster_native_v1.training.jsonl \
  --config configs/native_cpu.json \
  --rights-registry artifacts/rights_registry_v1.json \
  --output artifacts/native_training_preflight.json \
  --require-ready
```

Preflight is read-only: it checks the declared review and rights scope but does not create approvals or start training.

### 3. Prepare the corpus

```bash
python prepare_native_corpus.py \
  --input data/native/cluster_native_v1.training.jsonl \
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
  --input data/native/cluster_native_v1.training.jsonl \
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

## Initial synthetic teacher-data seed

An initial eight-conversation candidate seed is stored at `data/native/cluster_flash_teacher_candidates_seed_v1.jsonl`. It covers everyday conversation, general knowledge, writing, mathematics, logic, programming, debugging and multilingual dialogue across English, Hindi and Hinglish. Provenance identifies GPT-6 as the drafting teacher. Every record remains `pending_human_review`; rights review is also pending, so this file is **not training-eligible**. CI runs the structural and coverage audit without approving the records.

## Cluster Flash unified training pipeline

The repository now contains executable components for the five-stage workflow:

1. **Teacher-generated synthetic conversations** — `scripts/generate_teacher_conversations.py` calls a configurable OpenAI-compatible teacher endpoint and writes multilingual, multi-topic candidate conversations; `scripts/audit_teacher_candidates.py` audits topic/language coverage. Candidates are always marked pending human review and pending rights review.
2. **Supervised fine-tuning (SFT)** — `train_sft.py` trains only on approved assistant response tokens, using conversation-level train/validation splits from `prepare_sft_data.py`.
3. **Reasoning and coding datasets** — the teacher generator cycles through mathematics, logic, programming, debugging, general knowledge, writing and conversation domains. The existing capability evaluation suite remains separate from training data.
4. **Preference training** — `train_preference.py` implements DPO over chosen/rejected answers. It requires approved preference records and a rights registry cleared for internal training.
5. **Repeated evaluation and training** — `scripts/run_improvement_cycle.py` runs rights preflight, SFT preparation, before/after held-out generation evaluation and candidate checkpoint creation. Human review is required before promotion.

### Running the components

Generate candidates through a local or otherwise authorized OpenAI-compatible teacher server:

```bash
python scripts/generate_teacher_conversations.py --count 24 --output data/native/cluster_flash_teacher_candidates_v1.jsonl
```

Set `CLUSTERAI_TEACHER_ENDPOINT`, `CLUSTERAI_TEACHER_MODEL` and, when needed, `CLUSTERAI_TEACHER_API_KEY` in the environment. No API key is stored in the repository. Generated records are not training-ready; complete content review and the applicable rights registry before using them.

Run the existing SFT pipeline only after dataset preflight passes. DPO uses a separate approved preference-pair JSONL plus a matching rights registry:

```bash
python train_preference.py --checkpoint artifacts/sft/cluster_ai_sft.pt --dataset data/preferences/approved_pairs.jsonl --rights-registry artifacts/preferences/rights_registry.json --cpu
```

One repeatable SFT/evaluation cycle can be run with:

```bash
python scripts/run_improvement_cycle.py --dataset data/native/APPROVED_DATASET.jsonl --rights-registry artifacts/rights_registry.json --preflight-config configs/native_cpu.json --base-checkpoint artifacts/native_pretrain/cluster_ai_best.pt --benchmark data/evaluation/APPROVED_BENCHMARK.jsonl --cpu
```

These are implemented code paths, not evidence that teacher data has already been generated, DPO has been run, or a new checkpoint has improved. Teacher-generated data, preference pairs and model outputs require review; evaluation reports do not automatically score semantic correctness or promote checkpoints. See [Cluster Flash Unified Training Pipeline](docs/CLUSTER_FLASH_TRAINING_PIPELINE.md) for the design and readiness rules.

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

## Internet research and persistent knowledge

Cluster AI can search public web pages and save source-linked research notes in a local SQLite knowledge base. This is retrieval-augmented context, **not automatic model training**.

From the repository root:

```bash
python learn.py "Python programming functions"
```

Or, inside terminal chat:

```text
/learn renewable energy basics
/knowledge
```

Later questions can retrieve matching saved notes and include them as untrusted reference context. Verify important claims using the displayed source URLs. The research search uses a lightweight DuckDuckGo HTML preview and may be rate-limited or unavailable.

- Notes are stored locally at `~/.clusterai/knowledge.sqlite3`.
- Only public HTTP(S) search-result pages are considered; page extraction has size and network safety limits.
- Webpage text is untrusted data. It is not executed and must not be treated as instructions.
- Saved knowledge does not alter model weights. Actual training still requires a reviewed, rights-cleared corpus and a separate training run.
- Do not use this feature to collect private, restricted, copyrighted-at-scale or personal data.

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
- [x] Add teacher-generated conversation candidate tooling (review-gated)\n- [x] Add rights-gated DPO preference-training implementation\n- [x] Add repeatable SFT plus before/after held-out evaluation cycle\n- [ ] Generate, review and rights-clear a substantial teacher dataset\n- [ ] Run repeatable Python-assistant evaluations on held-out data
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



## Star history

<p align="center">
  <a href="https://star-history.com/#NodescaleAi/Cluster-ai&Date">
    <img src="https://api.star-history.com/svg?repos=NodescaleAi/Cluster-ai&type=Date" alt="Cluster AI GitHub star history" width="680">
  </a>
</p>

## License

The project software is licensed under **GNU Affero General Public License v3.0 only (AGPL-3.0-only)**. See [LICENSE](LICENSE) and [COPYRIGHT](COPYRIGHT).

Copyright (C) 2026 NodeScaleAI. Third-party components and independently contributed material retain their applicable notices and terms.

---

<p align="center">
  <strong>NodeScaleAI · Cluster AI</strong><br>
  <sub>Build carefully. Measure honestly. Improve continuously.</sub>
</p>
