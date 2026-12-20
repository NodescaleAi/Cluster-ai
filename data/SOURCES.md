# Cluster AI multilingual data source registry

This file records candidate sources before any text is admitted to a training corpus. It is not a claim that these datasets have been downloaded, audited, or used for training.

## Starter candidate: Multilingual Open Text (MOT)

- Project: https://github.com/bltlab/mot
- Paper: https://aclanthology.org/2022.lrec-1.224/
- Content: public-domain Voice of America news text, distributed as a multilingual corpus.
- Dataset collection license: CC BY 4.0; cite the MOT paper and preserve attribution.
- Coverage: the repository README lists 43 languages in its current release, including Bangla and Urdu. It does not list Hindi.
- Size: the upstream project README reports about 5.6 GB compressed for all sites. The selective importer defaults to a 350 MB maximum per archive and downloads only explicitly requested language codes.
- Intended role: broad multilingual language-model pretraining text. It is news-domain material, not a conversational instruction dataset, so it cannot by itself teach assistant behavior or balanced general knowledge.
- Handling: download only selected language/site archives; keep the raw archive outside Git; record release/version, source URL, date, language, and checksums in a private manifest. Do not upload corpus archives or extracted text to this repository.

## Additional candidate: Mozilla Common Voice

- Project and dataset catalogue: https://commonvoice.mozilla.org/
- Dataset documentation: https://common-voice.github.io/common-voice-docs/en/datasets/
- License: language datasets are generally CC0-1.0; check the license displayed for each exact dataset release.
- Content: sentence prompts and speech transcripts, primarily designed for speech recognition.
- Intended role: supplementary short-form language text only. It is not a substitute for long-form pretraining or assistant conversation data.
- Access: current releases are distributed through Mozilla Data Collective. Follow its terms and do not mirror the dataset elsewhere.

## Research-only candidate: HPLT Indic Language Corpus (CoRover)

- Dataset card: https://huggingface.co/datasets/CoRover/hplt
- The dataset card labels the packaging CC0-1.0 and lists 12 Indic language/script collections, including Hindi, Urdu, Bangla, Tamil, and others.
- Important restriction: the card also says the underlying text is web-derived and may be subject to third-party rights, licenses, terms, or restrictions. CC0 for packaging does not automatically clear every underlying source.
- Status: **not approved for training** until the underlying source-rights question is reviewed for the intended use.

## Data admission rules

1. Never assume that a dataset host's open-access label means every underlying text is cleared for model training.
2. Check the exact release, license, source provenance, terms, and intended-use restrictions before downloading or training.
3. Keep raw datasets, extracted corpora, private manifests, held-out evaluation files, and checkpoints out of Git.
4. Keep evaluation documents separate from training documents.
5. Audit language identity, script, duplicates, quality, privacy, and language balance before mixing corpora.
6. Pretraining text alone does not teach reliable assistant dialogue. A separately licensed, reviewed multilingual instruction/conversation dataset is needed for supervised fine-tuning.
7. Do not use private conversations or personal data without explicit informed permission and review.

## Current status

- No dataset has been downloaded into this repository.
- No dataset has been approved or audited for this project yet.
- No training run has been performed from these candidates.
- No trained checkpoint exists in the repository.

The first practical data milestone is to obtain a small, representative MOT release subset for languages it covers, verify its exact release and attribution requirements, and build a provenance-aware importer. Additional sources are needed for Hindi and for assistant-style supervised examples.

## Hindi source review (v0.11)

Hindi is not covered by the current MOT release list. The following options were reviewed as leads, not approved training inputs:

- **LDC-IL Gold Standard Hindi Raw Text Corpus** — the catalogue describes about 10.3 million words and provides separate non-commercial and commercial user undertakings. Access and use depend on those terms; do not assume it is open or cleared for redistribution/model training. Status: **permission review required**. https://data.ldcil.org/a-gold-standard-hindi-raw-text-corpus
- **IIT Bombay English-Hindi corpus** — OPUS lists CC BY-NC 4.0 and notes that component corpora retain their own licenses. The non-commercial restriction is not suitable for a commercial product without separate permission. Status: **not approved for commercial training**. https://opus.nlpl.eu/datasets/IITB?pair=en%26hi
- **Mozilla Data Collective Hindi 10 Million Text Corpus** — its current listing says CC-BY-ND-4.0. No-derivatives terms need legal review for the intended model-training and output use; do not treat it as approved. Status: **not approved pending rights review**. https://mozilladatacollective.com/datasets/cmnx6rab3032gml07xu2xkwym
- **AI4Bharat IndicCorp** — public project materials describe a Hindi corpus, but the specific data release and applicable terms must be established before use. Status: **license/provenance review required**. https://github.com/AI4Bharat/indicnlp_corpus
- **HPLT Indic / CoRover** — remains research-only pending source-level rights review, as described above.

No Hindi source is currently approved for this project. A dataset's size, public download link, or host-side license badge is not sufficient evidence of training permission. Before admission, record exact release/version, source-level licenses, permitted use, attribution, redistribution restrictions, and any commercial-use restrictions. If those terms are unclear, exclude the data.

## v0.11 evaluation gate

The repository now includes `validate_multilingual_benchmark.py` and `benchmarks/README.md`. Benchmark JSONL must remain held out from training. Items marked approved require review notes, and the strict validation mode rejects pending or rejected items. The validator verifies schema and metadata only; it cannot certify truth, reviewer competence, or legal rights.


## Assistant conversation source: OpenAssistant OASST1

- Dataset card: https://huggingface.co/datasets/OpenAssistant/oasst1
- Upstream repository: https://github.com/LAION-AI/Open-Assistant
- Source export: `2023-04-12_oasst_ready.messages.jsonl.gz` (ready-for-export messages; upstream excludes deleted and negative-review messages).
- License: Apache-2.0. Preserve the upstream license and attribution; the dataset license does not grant rights to unrelated material users might add later.
- Content: human-generated and human-annotated assistant-style conversations, 161,443 messages in the complete corpus and 35 languages; actual per-language counts are uneven and Hindi should not be assumed covered adequately.
- Intended role: supervised assistant conversation fine-tuning, not base-model pretraining.
- Import: `python import_oasst1.py --max-conversations 5000` (or omit the cap to import all eligible branches).
- Safety filter: positive upstream review result, not deleted, non-synthetic, at least two reviews, and zero scores for spam, language mismatch, PII, inappropriate content, hate speech, sexual content, and violence.
- Review status: all imported examples remain `pending_human_review`; upstream labels do not substitute for local human review. The strict SFT validator rejects pending records.
- Handling: raw archive and normalized JSONL remain under ignored `data/raw/` and `data/private/`; never commit the dataset itself.
- Status: importer and tests are code-only until the importer is run; no dataset has yet been downloaded or used for training.
