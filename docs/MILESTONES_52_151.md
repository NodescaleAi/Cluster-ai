# Cluster AI engineering roadmap: milestones 52–151

**Planning only:** this document defines the next 100 milestones. None is marked complete by being listed here. A milestone is complete only after implementation, focused tests, documentation, and a passing GitHub Actions run for the latest commit. This roadmap does not authorize native-data training or bypass review gates.


### Training correctness

| # | Milestone | Completion evidence |
|---:|---|---|
| 52 | Optimizer and scheduler contract | **Implemented:** cosine/warmup scheduler boundary tests, invalid-setting tests, and SFT optimizer config validation; latest CI run 50660002147 passed. |
| 53 | Gradient clipping verification | **Implemented:** finite-gradient checks, clipping behavior and unchanged-below-limit tests; latest CI run 50660002147 passed. |
| 54 | Loss masking contract | **Implemented:** assistant-only SFT targets, ignored-label loss behavior, and target-token-weighted validation; latest CI run 50660002147 passed. |
| 55 | Batch construction invariants | **Implemented:** SFT batch builder rejects empty, malformed, out-of-range, inconsistent, and target-free windows; verifies tensor shapes and dtypes; latest CI run 50660002147 passed. |
| 56 | Validation isolation | **Implemented:** evaluation restores the model's prior train/eval mode even on failure; tests verify parameters remain unchanged; latest CI run 50660002147 passed. |
| 57 | Early stopping policy | **Implemented:** deterministic patience/min-delta helper, invalid metric/config tests, optional SFT integration and explicit stop reason; latest CI run 50660002147 passed. |
| 58 | Training state machine | **Implemented:** SFT training/validation/completion phases are enforced and reported; illegal, unknown, and terminal transitions are tested; latest CI run 50660002147 passed. |
| 59 | Atomic metrics writing | **Implemented:** SFT metrics stream to a temporary file, are flushed to disk, and replace the published CSV only after success; injected validation failure preserves the previous CSV; latest CI run 50660002147 passed. |
| 60 | Resume compatibility matrix | **Implemented:** mismatch matrix tests cover model config, tokenizer, training config and corpus identity. |
| 61 | Resume crash-window tests | **Implemented:** fault injection verifies atomic checkpoint and manifest preservation when writes fail; true process-kill interruption remains a follow-up. |

### Data engineering and provenance

| # | Milestone | Completion evidence |
|---:|---|---|
| 62 | Dataset schema versioning | **Implemented:** explicit root schema v1, lossless legacy annotation migration, unknown-version rejection, and focused tests. |
| 63 | Stable record identifiers | **Implemented:** importer maps IDs to content hashes and rejects conflicting ID reuse and duplicate content across slots. |
| 64 | Import idempotency | **Implemented:** importing the same slot and exact content again is a no-op; changed content under an existing ID is rejected. |
| 65 | Source attribution validation | **Implemented:** native audit requires a non-empty author and contributor-specific source notes in addition to source and permission declarations; tests cover contributor attribution. |
| 66 | Transformation provenance | **Implemented:** native corpus manifest records a named serialization version and SHA-256 of its canonical transformation specification. |
| 67 | Split leakage audit | **Implemented:** exact overlap checks plus lexical near-duplicate candidates (threshold 0.92) fail the audit and require human inspection; semantic leakage remains out of scope. |
| 68 | Dataset snapshot locking | **Implemented locally:** pretraining and SFT capture exact input bytes once, verify manifest hashes where available, consume only captured bytes, and record split hashes and byte counts in SFT artifacts. Focused tests pass; latest-commit CI verification pending. |
| 69 | Dataset diff reports | **Implemented:** ID/hash-based added, removed, changed and unchanged snapshot report; conversation text is never copied into the report. |
| 70 | Language metadata validation | **Implemented:** conservative BCP 47 syntax validator integrated into native dataset audit; it does not assert registry membership or language identity. |
| 71 | Script distribution report | **Implemented:** existing Unicode script diagnostics plus multilingual byte-tokenizer round-trip audit; CI rejects unknown labels and invalid encoding records. |

### Tokenizer and model foundations

| # | Milestone | Completion evidence |
|---:|---|---|
| 72 | Tokenizer fuzz testing | **Implemented:** 500 seeded random Unicode strings round-trip exactly; all 256 single-byte values decode safely; tuple input and multilingual fixtures are covered. CI verification pending for this commit. |
| 73 | Tokenizer compatibility fixtures | **Implemented:** versioned JSON golden fixtures lock exact ASCII, Hindi and Hinglish UTF-8 token IDs and round-trip decoding; CI verification pending. |
| 74 | Tokenizer performance baseline | **Implemented:** multilingual benchmark reports encode/decode bytes per second, runtime/platform metadata and round-trip status; timings are explicitly environment-specific. Focused tests added; CI verification pending. |
| 75 | Context-window boundary tests | **Implemented:** model forward accepts exactly block_size and rejects overflow; generation crops attention context while preserving the original prompt in returned tokens. Focused tests added; CI pending. |
| 76 | Attention mask correctness | **Implemented:** future-token perturbation tests verify causal isolation for every batch member; single-token attention and gradient behavior are covered. |
| 77 | Numerical stability checks | **Implemented:** forward/loss/backward checks assert finite values across supported dropout settings, including boundary values. |
| 78 | Initialization diagnostics | **Implemented:** initialization audit reports per-tensor distributions, finite status, and aggregate parameter counts; CI runs the audit. |
| 79 | Parameter-count estimator | **Implemented:** parameter-count diagnostics are checked against actual module parameter totals. |
| 80 | Model serialization contract | **Implemented:** checkpoint round-trip test restores weights and verifies identical inference outputs. |
| 81 | Architecture configuration schema | **Implemented:** model constructor rejects invalid dimensions, incompatible head sizes, and invalid dropout settings. |

### Generation and inference

| # | Milestone | Completion evidence |
|---:|---|---|
| 82 | Sampling distribution tests | **Implemented:** deterministic top-k=1 selection and generation option boundaries are tested. |
| 83 | Repetition penalty contract | **Implemented:** deterministic fixtures verify repetition penalty changes repeated-token ranking as specified. |
| 84 | Stop-sequence boundary tests | **Implemented:** deterministic stop-sequence tests cover prompt/generation boundaries, multi-token generated matches, absent stops, and the exact generation limit. |
| 85 | Prompt length policy | **Implemented:** generation crops overlong context from the left while preserving the full prompt in returned tokens; behavior is documented and tested. |
| 86 | Batch inference API | **Implemented locally:** `generate_batch` returns independent variable-length token sequences per prompt; shape and sequence preservation tests pass. CI verification pending. |
| 87 | Streaming generation interface | **Implemented locally:** `stream_generate` yields one token at a time, supports cooperative cancellation, and has focused cancellation and invalid-callback tests. CI verification pending. |
| 88 | Inference determinism mode | **Implemented locally:** explicit deterministic argmax mode is available in the generation API and CLI, with repeatability tests and documentation. CI verification pending. |
| 89 | Checkpoint selection policy | **Implemented locally:** best/final/latest resolution is explicit, limited to a selected run directory, and rejects unknown or missing selections; focused tests pass. CI verification pending. |
| 90 | Model loading security | **Implemented:** checkpoint loading uses PyTorch `weights_only=True`; malformed and untrusted pickle payloads are rejected by focused tests. |
| 91 | Inference resource limits | **Implemented locally:** generation enforces prompt, batch, and output-token ceilings in the API and CLI. Memory use is bounded indirectly by those dimensions; no device-specific hard memory cap is claimed. Focused tests pass; CI pending. |

### Evaluation and quality

| # | Milestone | Completion evidence |
|---:|---|---|
| 92 | Benchmark dataset versioning | **Implemented locally:** generated review reports include benchmark schema version and exact-byte SHA-256 snapshot ID. CI verification pending. |
| 93 | Prompt-set leakage checks | **Implemented:** exact-text overlaps and lexical near-duplicate candidates are reported by the training/benchmark leakage audit; semantic leakage is explicitly out of scope. |
| 94 | Metric implementation audit | **Implemented locally:** token n-gram diagnostics have hand-calculated fixtures; human rating summary has a checked Wilson interval fixture. CI pending. |
| 95 | Confidence intervals | **Implemented locally:** human 1–5 ratings report a Wilson 95% interval for the fraction scoring at least 4; no model confidence is claimed. CI pending. |
| 96 | Per-language evaluation | **Implemented locally:** benchmark generation reports group counts and human-reviewed score summaries segment by language labels. CI pending. |
| 97 | Per-topic evaluation | **Implemented locally:** optional reviewed topic tags flow into generation reports and human score summaries. CI pending. |
| 98 | Answer relevance rubric | **Implemented:** benchmark schema requires a non-empty human rubric; human summaries include relevance as a separately rated criterion. |
| 99 | Factuality review workflow | **Implemented:** approved benchmark records require human factual review metadata; generated answers remain pending until reviewers score them. |
| 100 | Calibration diagnostics | **Implemented:** no model confidence score is exposed; rating intervals describe reviewer ratings only. |
| 101 | Evaluation sample provenance | **Implemented:** reports bind each result ID to a benchmark snapshot hash and include checkpoint hash and generation settings. |

### Safety, privacy, and rights

| # | Milestone | Completion evidence |
|---:|---|---|
| 102 | Safety policy versioning | **Implemented locally:** generated benchmark reviews and rating summaries include `cluster-safety-review-v1`; this versions the review framing and does not certify safe behavior. CI pending. |
| 103 | Unsafe-request test suite | **Implemented locally:** versioned safety case schema, three synthetic cases, duplicate/reviewer checks, and an approval gate are tested. Cases remain pending human review, so the milestone is not complete. |
| 104 | Sensitive-data fixture tests | **Implemented locally:** synthetic credential and private-key markers test detection without real user data. PII pattern coverage remains a follow-up. CI pending. |
| 105 | Secret scanning in CI | **Implemented locally:** a high-confidence text scanner runs in unit-test CI with a hash-pinned allowlist format; it scans the current checkout, not history, and has documented detection limits. CI pending. |
| 106 | Data minimization review | Reviewer aliases are non-identifying labels; dataset collection remains limited to conversation content and review/provenance fields. Re-review before adding fields. |
| 107 | Retention and deletion workflow | **Implemented in policy:** remove a record from the source, rebuild derived snapshots, invalidate affected checkpoints/evaluations, and retain a private audit note. |
| 108 | Consent evidence schema | **Implemented locally:** `explicit_informed_consent` requires evidence type, opaque evidence reference, scope, and UTC timestamp; a separate rights-evidence registry and human review are still required. CI pending. |
| 109 | License compatibility matrix | **Matrix drafted; review pending:** `docs/LICENSE_COMPATIBILITY.md` lists code, dependencies, native data, benchmarks, and derived artifacts with required maintainer decisions. |
| 110 | Third-party asset inventory | **Implemented locally:** `requirements.txt` is the current direct dependency list; transitive artifacts and any future model/data assets still need release-time inventory. |
| 111 | Safety limitation reporting | **Implemented:** evaluation reports require human review and list limits; no benchmark score is treated as a safety certification. |

### Multilingual readiness

| # | Milestone | Completion evidence |
|---:|---|---|
| 112 | Unicode normalization policy | **Implemented:** tokenizer policy is versioned as raw UTF-8 with no normalization; composed/decomposed forms are tested and preserved exactly. |
| 113 | Indic script fixtures | **Implemented:** synthetic Devanagari, Tamil, Bengali, Gujarati, and Punjabi round-trip fixtures exist. They test encoding only, not language quality. |
| 114 | Right-to-left text handling | **Partly implemented:** Arabic and Hebrew encoding fixtures exist; terminal/UI bidi rendering still needs device review. |
| 115 | Mixed-language prompts | **Implemented:** Hinglish and mixed-script round-trip fixtures exist; meaning and response quality require human evaluation. |
| 116 | Language-specific token statistics | **Implemented locally:** evaluation outputs Unicode character counts, UTF-8 bytes, and byte-token count by language. CI pending. |
| 117 | Translation quality rubric | **Implemented locally:** translation benchmark records require a separate rubric and human summaries require an independent translation-accuracy rating. CI pending. |
| 118 | Locale-aware formatting tests | **Implemented:** ASCII/Indic/Arabic date numerals and mixed punctuation are covered by exact round-trip tests. |
| 119 | Unsupported-language behavior | **Implemented:** documentation states byte coverage does not establish language understanding and asks reviewers to report unsupported languages. |
| 120 | Multilingual regression thresholds | **Policy documented:** no automated quality thresholds are enabled until a human-reviewed benchmark and approved threshold set exist. |
| 121 | Language review contributor guide | **Implemented:** `docs/LANGUAGE_REVIEW_GUIDE.md` describes language, rights, privacy, mixed-script, and translation review expectations. |

### Reliability and observability

| # | Milestone | Completion evidence |
|---:|---|---|
| 122 | Structured training logs | **Implemented locally:** pretraining and SFT emit versioned JSONL events with stable timestamp/run/event/step/details fields and no dataset text. CI pending. |
| 123 | Run event timeline | **Implemented locally:** start/resume, validation, checkpoint, failure (validation path), and completion events are recorded; pause and other failure paths remain follow-ups. |
| 124 | Failure taxonomy | **Implemented locally:** shared classifier labels input/configuration, missing artifact, filesystem/resource, runtime/model, and unknown errors. |
| 125 | Disk-space preflight | **Implemented locally:** pretraining and SFT estimate checkpoint, optimizer, data, and reserve space before the training loop and fail early when free space is insufficient. |
| 126 | Checkpoint retention policy | **Policy documented:** preserve best/final and resume checkpoints until a newer run is audited; never remove the only recovery point. |
| 127 | Artifact manifest validation | **Implemented locally:** SHA-256 artifact manifest create/verify CLI rejects missing, changed, duplicate, and escaped paths. CI pending. |
| 128 | CI artifact integrity | **Implemented locally:** test workflow creates and verifies SHA-256 manifest for uploaded review artifacts. CI verification pending. |
| 129 | Offline operation test | **Implemented locally:** model generation passes while socket network methods are blocked in a focused test. CI pending. |
| 130 | Dependency health report | **Partly implemented:** direct dependency is constrained and CI Python 3.11/Ubuntu is documented; Termux compatibility needs clean-device verification. |
| 131 | Long-run stability test | **Partial:** 24 repeated bounded inference calls preserve model state shape; long-run memory profiling remains. |

### Performance and deployment

| # | Milestone | Completion evidence |
|---:|---|---|
| 132 | CPU throughput benchmark | **Implemented locally:** `benchmark_inference.py` measures synthetic token throughput with fixed model/workload parameters and environment metadata. CI pending. |
| 133 | First-token latency benchmark | **Implemented locally:** synthetic first-token latency and full generation time are reported separately. CI pending. |
| 134 | Memory budget estimator | **Implemented locally:** conservative model/attention/activation estimate is reported beside process peak RSS; allocator/device overhead and accuracy need empirical device comparison. |
| 135 | Low-memory inference mode | **Implemented locally:** constrained generation token, batch, and prompt ceilings plus CPU CLI path are tested; actual target-device memory still needs measurement. |
| 136 | Thread-count controls | **Implemented locally:** inference benchmark accepts an explicit CPU thread count and records it. CI pending. |
| 137 | Quantization feasibility study | **Pending:** no quantized model is enabled; quality/runtime comparison needs a trained checkpoint and held-out reviewed evaluation. |
| 138 | Export format investigation | **Deferred:** no export format has been selected; tokenizer/model contract tests are prerequisites. |
| 139 | Termux clean build test | **Pending device verification:** static recipe audit exists, but no clean Termux build has been run in this work. |
| 140 | Termux install lifecycle test | **Pending device verification:** install/upgrade/uninstall need a clean Android/Termux device. |
| 141 | Termux command compatibility | **Partial:** wrapper syntax, doctor, and package metadata have host tests; Android shell lifecycle remains unverified. |

### Security, release, and governance

| # | Milestone | Completion evidence |
|---:|---|---|
| 142 | Dependency pin audit | **Partial:** direct PyTorch constraint is recorded; transitive hashes and a supported-version matrix remain open. |
| 143 | Software bill of materials | **Implemented locally:** CI generates a direct dependency inventory; transitive package hashes/assets remain outside its scope. |
| 144 | License notices packaging | **Partial:** AGPL-3.0-only project software notice exists; complete dependency/data notices and packaging still require maintainer/legal review. |
| 145 | CLI input validation | **Implemented across core tools:** positive/range checks and malformed JSON/path failures have focused tests; continue per-command audit before release. |
| 146 | Path traversal protection | **Implemented locally:** artifact manifest creation/verification rejects resolved paths outside its declared root. Other user-selected input paths are explicit CLI paths. |
| 147 | Permissions and file modes | **Partial:** atomic checkpoint temporaries use restrictive `mkstemp` permissions; other logs follow process umask and need review. |
| 148 | Release signing plan | **Implemented in plan:** `docs/RELEASE_GOVERNANCE.md` describes protected key custody, rotation, and no embedded secrets; no key exists. |
| 149 | Version and changelog policy | **Implemented locally:** `VERSION`, initial `CHANGELOG.md`, and release policy are present; public versioning begins only after review. |
| 150 | Release candidate checklist | **Implemented as a checklist:** `docs/RELEASE_GOVERNANCE.md`; no release candidate is currently ready. |
| 151 | Post-release issue triage | **Implemented in policy:** `docs/RELEASE_GOVERNANCE.md` defines report content, private vulnerability routing, and support limits. |

## Execution and acceptance rules

- Execute milestones in numerical order, unless a dependency requires a documented adjustment.
- Keep synthetic test data separate from native training data.
- Native training remains blocked until each record passes the existing human-review and rights gates. Never auto-approve.
- Never treat metadata, automated scans, or benchmark scores as proof of consent, factuality, privacy, safety, or language proficiency.
- Do not add third-party datasets or pretrained weights without explicit rights review and a documented user decision.
- Keep user data and secrets out of tests, logs, fixtures, and public artifacts.
- Every milestone must include focused tests, relevant documentation, and a latest-commit CI verification.
- Report failures and incomplete work honestly. Do not call a roadmap an implementation.
- Release readiness requires a clean-environment build and documented device tests; a CLI wrapper or build recipe alone is not a published package.
