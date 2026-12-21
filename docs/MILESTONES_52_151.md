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
| 68 | Dataset snapshot locking | Training binds to immutable, hash-verified dataset snapshots. |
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
| 85 | Prompt length policy | Overlong prompts handled with documented truncation/rejection behavior. |
| 86 | Batch inference API | Input/output shapes and independent sequence handling tested. |
| 87 | Streaming generation interface | Incremental output API has cancellation and error tests. |
| 88 | Inference determinism mode | Greedy output repeatability documented and tested. |
| 89 | Checkpoint selection policy | Best/final/latest selection is explicit and validated. |
| 90 | Model loading security | Untrusted checkpoint inputs are rejected or safely constrained. |
| 91 | Inference resource limits | Configurable token and memory guardrails prevent runaway requests. |

### Evaluation and quality

| # | Milestone | Completion evidence |
|---:|---|---|
| 92 | Benchmark dataset versioning | Benchmark snapshots are immutable and hash-addressed. |
| 93 | Prompt-set leakage checks | Training/evaluation overlap is detected and reported. |
| 94 | Metric implementation audit | Metric calculations have hand-checked reference fixtures. |
| 95 | Confidence intervals | Evaluation reports uncertainty where sample sizes permit. |
| 96 | Per-language evaluation | Scores are segmented by reviewed language labels. |
| 97 | Per-topic evaluation | Quality reports expose topic-level strengths and gaps. |
| 98 | Answer relevance rubric | Human rubric defines relevance and acceptable response behavior. |
| 99 | Factuality review workflow | Claims are reviewed with evidence; automation does not certify truth. |
| 100 | Calibration diagnostics | Confidence claims are not exposed unless calibrated and validated. |
| 101 | Evaluation sample provenance | Each evaluated item traces to a controlled benchmark snapshot. |

### Safety, privacy, and rights

| # | Milestone | Completion evidence |
|---:|---|---|
| 102 | Safety policy versioning | Evaluation records the exact policy/rubric version. |
| 103 | Unsafe-request test suite | Reviewed test cases cover refusal and safe redirection behavior. |
| 104 | Sensitive-data fixture tests | Synthetic secrets/PII fixtures test detection without real user data. |
| 105 | Secret scanning in CI | Repository history/current files scanned with documented exceptions. |
| 106 | Data minimization review | Collection fields justified; unnecessary personal fields excluded. |
| 107 | Retention and deletion workflow | Documented removal path for contributed records and derived snapshots. |
| 108 | Consent evidence schema | Consent provenance captured where applicable; missing evidence blocks use. |
| 109 | License compatibility matrix | Project and data licenses reviewed for compatibility. |
| 110 | Third-party asset inventory | Dependencies, datasets, and assets have source/license records. |
| 111 | Safety limitation reporting | Reports state known limitations and prohibit unsupported safety claims. |

### Multilingual readiness

| # | Milestone | Completion evidence |
|---:|---|---|
| 112 | Unicode normalization policy | Normalization is explicit, versioned, and regression-tested. |
| 113 | Indic script fixtures | Reviewed synthetic fixtures cover supported Indic scripts. |
| 114 | Right-to-left text handling | RTL rendering and evaluation fixtures cover bidirectional text. |
| 115 | Mixed-language prompts | Code-switching test fixtures and metrics are added. |
| 116 | Language-specific token statistics | Token fertility and sequence-length diagnostics are reported. |
| 117 | Translation quality rubric | Human rubric separates translation from general chat quality. |
| 118 | Locale-aware formatting tests | Dates, numerals, and punctuation do not silently corrupt text. |
| 119 | Unsupported-language behavior | Model limitations are stated instead of claiming universal support. |
| 120 | Multilingual regression thresholds | Only human-approved benchmark thresholds can gate releases. |
| 121 | Language review contributor guide | Reviewers receive clear language-quality and rights instructions. |

### Reliability and observability

| # | Milestone | Completion evidence |
|---:|---|---|
| 122 | Structured training logs | Stable event fields support machine-readable run analysis. |
| 123 | Run event timeline | Start, resume, pause, failure, and completion events are traceable. |
| 124 | Failure taxonomy | Known failure classes map to actionable diagnostics. |
| 125 | Disk-space preflight | Training estimates required space and fails early when insufficient. |
| 126 | Checkpoint retention policy | Retention is documented and tested without deleting the only recovery point. |
| 127 | Artifact manifest validation | All published artifacts are enumerated and hash-checked. |
| 128 | CI artifact integrity | CI artifacts include checksums and provenance metadata. |
| 129 | Offline operation test | Core tests and inference work without network access. |
| 130 | Dependency health report | Supported Python/platform versions and dependency constraints are audited. |
| 131 | Long-run stability test | Bounded synthetic run checks for leaks and steadily growing state. |

### Performance and deployment

| # | Milestone | Completion evidence |
|---:|---|---|
| 132 | CPU throughput benchmark | Token throughput measured on reproducible synthetic workload. |
| 133 | First-token latency benchmark | Prompt and generation latency measured separately. |
| 134 | Memory budget estimator | Model and batch memory estimates compared with observed peaks. |
| 135 | Low-memory inference mode | Small bounded settings are tested on constrained environments. |
| 136 | Thread-count controls | CPU thread settings are configurable and benchmarked. |
| 137 | Quantization feasibility study | Numerical quality and runtime tradeoffs assessed before adoption. |
| 138 | Export format investigation | Any export path must preserve tokenizer/model contracts. |
| 139 | Termux clean build test | Package builds from a clean checkout in supported Termux environment. |
| 140 | Termux install lifecycle test | Install, upgrade, uninstall, and reinstall are tested on device. |
| 141 | Termux command compatibility | CLI commands and exit codes are tested on Android shell. |

### Security, release, and governance

| # | Milestone | Completion evidence |
|---:|---|---|
| 142 | Dependency pin audit | Direct/transitive dependencies and hashes are reviewed. |
| 143 | Software bill of materials | Release includes a machine-readable dependency inventory. |
| 144 | License notices packaging | Notices ship with distributions and are validated. |
| 145 | CLI input validation | Paths, flags, and malformed arguments fail safely. |
| 146 | Path traversal protection | Artifact and dataset paths cannot escape configured roots. |
| 147 | Permissions and file modes | Sensitive local artifacts use restrictive permissions where supported. |
| 148 | Release signing plan | Signing approach and key custody are documented without embedding secrets. |
| 149 | Version and changelog policy | Semantic versioning and user-visible changes are consistent. |
| 150 | Release candidate checklist | Clean environment, tests, provenance, and limitations reviewed. |
| 151 | Post-release issue triage | Bug/security report process and support boundaries documented. |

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
