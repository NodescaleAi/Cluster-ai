# Cluster AI — Finalization Status

**Status: experimental research build; not a general-purpose assistant release.**

This document records the release boundary honestly. A completed training script, successful CI run, or checkpoint file does not by itself establish useful assistant capability.

## Verified project state

- The model is a small decoder-only Transformer initialized from random weights, with a 256-token byte vocabulary and 256-byte context.
- Native training run #9 completed 2,000 pretraining steps and 200 assistant-SFT steps. Its reported SFT validation loss was 2.5266.
- The run's diagnostic generations were incoherent. General conversational quality is therefore **not established**.
- The repository README records CI run #528 as passed for the then-current tested changes.
- The v1 seed set contains 30 short records and is authorized for internal Cluster AI training only.
- v2 and v3 are candidate datasets; do not treat them as approved training data.
- v4 contains nine AI-generated dialogue drafts. Their content review is approved, but rights clearance and overall training approval remain separate and unresolved.
- The software source code is licensed under AGPL-3.0-only. That software license does not automatically license datasets, model weights, generated outputs, or third-party material.

## Training and release gates

A record may enter a training run only when its content review, overall review, required checks, provenance, and rights/license evidence satisfy the repository audit. Content approval alone is insufficient. Never change a rights status to cleared merely to make preflight pass.

Before calling a model release-ready, complete all of the following:

1. Run the full unit test suite and confirm a green CI run on the exact release commit.
2. Run the dataset audit and training preflight against the exact corpus used for training.
3. Preserve a reproducible training manifest, dataset hashes, configuration, seed, checkpoint hash, and metrics.
4. Evaluate on held-out English, Hindi, and Hinglish prompts that were not used for training.
5. Review generated answers for factual correctness, helpfulness, language quality, safety, repetition, and prompt adherence.
6. Fix critical failures and repeat evaluation; publish the limitations and evaluation report.
7. Confirm that the intended distribution scope is covered by the relevant dataset and model-artifact rights. Internal-training permission is not public redistribution permission.

## What can be released now

The repository can be shared as an **experimental engineering project** with its source code, tests, documented training pipeline, and clearly labeled experimental artifacts whose use is authorized. It must not be advertised as a ChatGPT-level assistant, a production chatbot, or a generally capable multilingual AI.

## Current decision

**Do not label the current checkpoint “final” or “production-ready.”** Keep it as an experimental checkpoint until held-out evaluation demonstrates usable response quality and the release rights checks are complete.
