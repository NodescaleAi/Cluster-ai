# Cluster AI training curriculum

This document distinguishes implemented learning from the later work required for useful dialogue.

## Stage 1 — UTF-8 byte / character-pattern pretraining

**Implemented.** `ByteTokenizer` maps UTF-8 text to byte IDs (0–255). `train.py` trains a randomly initialized decoder-only Transformer with next-token cross-entropy. This learns byte/character patterns, punctuation, whitespace, and fragments of words. It does not directly teach meaning.

A byte is not always a full visible character. Many Hindi characters occupy multiple UTF-8 bytes. The tokenizer can represent them, but the model must learn their patterns from enough examples.

**Latest verified run:** GitHub Actions run [#4](https://github.com/NodescaleAi/Cluster-ai/actions/runs/50802915335) completed 500 optimizer steps. Validation loss fell from 5.7681 to 3.2243. The diagnostic continuations remained incoherent, so this is a training-pipeline result—not a conversational model.

## Stage 2 — Larger native text corpus

**Blocked on data scale and rights review.** The current authorized seed has 30 short examples. Do not inflate it with fabricated facts, copied web text, or synthetic examples presented as human-authored. Add original, permissioned material, review it, and preserve the internal-training-only restriction unless rights are separately changed.

Exit checks: materially larger native corpus; language/script coverage report; deduplication and conversation-level splits; rights and safety review; audit and preflight pass.

## Stage 3 — Assistant-response supervised fine-tuning

The repository has an assistant SFT path. Run it only after a suitable native pretraining checkpoint and approved conversation data exist. SFT must calculate loss on assistant response tokens, not teach the model merely to copy user prompts.

Exit checks: conversation-level split; prompt-token loss masking tests; validation metrics and checkpoint audit; generated answers reviewed on unseen prompts.

## Stage 4 — Blind evaluation and iteration

Evaluate held-out English, Hindi, and Hinglish prompts. Track relevance, factuality, language quality, repetition, and safe behavior. A falling next-byte loss alone is not a pass.

## Current honest status

- Byte-level next-token training: implemented and smoke-trained.
- Useful response generation: **not achieved yet**.
- Main bottleneck: tiny native corpus, followed by response-target SFT and blind evaluation.
