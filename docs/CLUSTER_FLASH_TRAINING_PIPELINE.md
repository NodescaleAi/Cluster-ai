# Cluster Flash — Unified Training Pipeline

This document describes the five-stage training and improvement loop for Cluster Flash, the unified general-purpose assistant model in Cluster AI.

## Goal

Train one shared model to handle natural conversation, explanations, coding, mathematics, logic, and multilingual interaction. These are capabilities of one assistant, not separate bots.

The current repository model is a small random-initialized decoder-only Transformer with a byte-level tokenizer. Executable pipeline components are now present, but their existence does not mean data has been generated, training has run, or current checkpoints have acquired these capabilities.

## Five-stage training loop

### 1. Teacher-generated synthetic conversations

Create diverse, high-quality conversation examples with a capable teacher model. Cover:

- Everyday conversation, follow-up questions, writing and explanations.
- General knowledge with uncertainty handling and source-aware answers.
- Mathematics, arithmetic, algebra, logic and step-by-step explanations.
- Programming fundamentals, debugging, code generation and code review.
- English, Hindi, Hinglish and additional languages as data quality permits.
- Multi-turn context retention, clarification, and correction of earlier mistakes.

**Data quality requirements**

- Store each conversation with a stable ID, language, topic, task type, generation provenance, review state and rights/use scope.
- Filter malformed, repetitive, contradictory, low-value and unsafe examples.
- Use deterministic checks where possible and human review for correctness-sensitive examples.
- Keep teacher outputs distinct from human-authored or independently verified answers.
- Do not place private conversations, secrets, personal data or unlicensed material in the corpus.
- Synthetic generation does not automatically establish permission to train on, redistribute, or publish the resulting dataset or model weights. The existing content-review and rights gates remain mandatory.

### 2. Supervised fine-tuning (SFT)

Use approved instruction/conversation pairs to teach the model the desired assistant response format and behaviour.

- Train on assistant response tokens while masking user/system prompt tokens from the loss.
- Preserve conversation boundaries and split by conversation, not individual message.
- Mix general conversation, explanation, multilingual, coding, maths and reasoning examples.
- Track per-domain and per-language validation metrics to detect capability regressions.
- Keep a held-out evaluation set separate from all training and tuning data.

### 3. Reasoning and coding datasets

Build separately tagged, reviewed datasets and mix them into the shared SFT/training stream.

| Domain | Example coverage | Quality checks |
|---|---|---|
| Mathematics | Arithmetic, algebra, word problems, proofs and explanations | Recompute answers; test equivalent forms |
| Logic and reasoning | Deduction, constraints, patterns and multi-step problems | Verify premises and conclusions |
| Programming | Python, debugging, algorithms, tests and code explanations | Run tests in a sandbox; inspect correctness |
| General conversation | Dialogue, writing, summarization and follow-ups | Human review for relevance and clarity |
| Multilingual | English, Hindi, Hinglish and other reviewed languages | Native-speaker review where feasible |

Training examples must include explanations when useful, but the model should not be rewarded for fabricated reasoning or unsupported claims. Keep answer keys and held-out tests protected from training leakage.

### 4. Preference training

After a reliable SFT baseline exists, collect comparisons between candidate answers and train the model to prefer clearer, more helpful responses.

- Prepare prompt plus chosen/rejected response pairs.
- Prefer answers that are correct, relevant, clear, appropriately detailed and honest about uncertainty.
- Penalize unsupported confidence, irrelevant verbosity, broken code and failure to follow the request.
- Use a documented preference objective such as Direct Preference Optimization (DPO) only after validating the pair format and baseline.
- Keep preference data provenance, review and rights records.
- Evaluate for regressions and reward hacking; preference scores are not a substitute for factual tests.

### 5. Repeated evaluation and training

Use a continuous loop:

1. Run a fixed held-out evaluation suite before training.
2. Measure conversation, maths, logic, coding, multilingual quality, instruction following and context retention separately.
3. Review representative failures and classify their causes.
4. Add corrected, approved examples to the next training version without leaking held-out tests.
5. Train a candidate checkpoint with a recorded config, seed, data manifest and code revision.
6. Compare candidate and baseline on the same evaluation suite.
7. Accept a candidate only when improvements are supported by metrics and human review and important capabilities do not regress.

Every run should record dataset versions and hashes, rights/preflight report, model/config, optimizer settings, training steps, validation metrics, evaluation outputs and checkpoint hashes. Keep failed experiments for reproducibility, but do not label them as releases.

## Data mixing and anti-forgetting rules

- Use one shared model and a balanced mixture of approved domains.
- Track sample counts and validation results by task and language.
- Avoid allowing a large synthetic domain to drown out conversation or multilingual examples.
- Use replay/mixed batches and compare against the previous checkpoint to reduce catastrophic forgetting.
- Do not train on the evaluation set or tune repeatedly against hidden answer keys.
- Prefer verified correctness over raw dataset size.

## Readiness gates

A training run must pass the repository's existing dataset audit, content review, rights registry and fail-closed training preflight. Do not bypass these gates to increase corpus size. Teacher-generated data, contributor data and third-party data need their applicable provenance and use authorization. Internal training permission and public redistribution permission are separate scopes.

## Implementation status

| Stage | Repository implementation | What remains |
|---|---|---|
| Teacher-generated conversations | `scripts/generate_teacher_conversations.py` calls an OpenAI-compatible teacher endpoint and writes pending candidates with provenance | Configure an available teacher endpoint; generate data; review quality and rights |
| SFT | `prepare_sft_data.py` and `train_sft.py` provide conversation-level splits and assistant-token-masked training | Run on a sufficiently large approved corpus and measure capability |
| Reasoning and coding | Teacher generation cycles through maths, logic, programming, debugging and explanation domains; capability evaluation prompts are separate | Expand reviewed domain data and verify code/math answers |
| Preference training | `train_preference.py` implements DPO with a frozen reference model and internal-training rights-registry gate | Create and approve preference pairs; run DPO; evaluate for regressions |
| Repeated improvement | `scripts/run_improvement_cycle.py` performs preflight, SFT, before/after held-out response capture and creates a candidate checkpoint | Human-review outputs, correct weak areas, and repeat; no automatic promotion |

The teacher generator defaults to a local OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1/chat/completions`. Configure `CLUSTERAI_TEACHER_ENDPOINT`, `CLUSTERAI_TEACHER_MODEL`, and optionally `CLUSTERAI_TEACHER_API_KEY`. It does not bundle a teacher model or silently download one. Generated records are always pending and cannot pass the training gates without separate review and rights clearance. Audit the resulting file with `python scripts/audit_teacher_candidates.py --input data/native/cluster_flash_teacher_candidates_v1.jsonl`.

Preference data uses records with approved metadata plus `prompt`, `chosen`, and `rejected` fields. The matching rights registry must pass the `internal_training` scope. The DPO implementation uses the supplied SFT checkpoint as both the initial policy and frozen reference.

The repeated cycle captures baseline and candidate responses against the same approved benchmark. It deliberately does not auto-score semantic quality or auto-promote a checkpoint: human review must assess correctness, clarity, safety, language quality and cross-domain regressions.

The current small random-initialized model and tiny seed corpus are not sufficient to produce ChatGPT- or Claude-level capability. Progress must be demonstrated by repeatable held-out evaluations, not by roadmap wording or training loss alone.
