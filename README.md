# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI uses its own randomly initialized decoder-only Transformer. It does not load Qwen, Llama, Gemma, or another pretrained model.

> **Data policy (current direction):** Cluster AI's new training data must be original project-authored material. Third-party conversation and text corpora are not part of the native dataset. The older MOT-trained checkpoint is legacy and must not be described as trained exclusively on native data.

## Native dataset v1

The first original seed set is stored at [data/native/cluster_native_v1.jsonl](data/native/cluster_native_v1.jsonl). It contains 30 original, short assistant conversations written for Cluster AI across English, Hindi, and Hinglish. No external dataset was copied or imported to create this seed.

All entries are marked `pending_human_review`. This is an intentionally small seed, not a large-scale language corpus and not proof of language proficiency. A project maintainer must review the examples and settle the dataset's redistribution license before changing their status or publishing a training release.

Validate after review:

```bash
python validate_conversation_dataset.py --input data/native/cluster_native_v1.jsonl
```

Only after every record has been reviewed and approved, create a deterministic split:

```bash
python prepare_sft_data.py --input data/native/cluster_native_v1.jsonl --output-dir data/sft
```

Then train the assistant head from a Cluster AI checkpoint:

```bash
python train_sft.py \
  --init-checkpoint artifacts/cluster_ai.pt \
  --train data/sft/train.jsonl \
  --validation data/sft/validation.jsonl \
  --config configs/sft_cpu.json \
  --output-dir artifacts/sft
```

The current SFT config is a smoke/starter run. A 30-example seed cannot create a capable assistant; expand the native dataset substantially with original, reviewed examples before making quality claims.

## Model and tokenizer

- Decoder-only Transformer initialized from random weights.
- UTF-8 byte tokenizer (256 token IDs); it can encode Unicode text but does not thereby understand every language.
- Chat generation samples from the model weights; it does not use a hardcoded response dictionary.
- The model learns response length from examples and the learned end marker; the generation limit is only a safety ceiling.

## Data and privacy rules

- Do not add third-party corpora, scraped conversations, private chats, personal data, secrets, or credentials to the native dataset.
- Every example must be original project-authored content or contributed with explicit rights and permission.
- Keep held-out evaluation examples separate from training data.
- Pending examples must not be used for SFT. Human review is required for correctness, privacy, safety, and language quality.
- Existing historical checkpoints may have been trained on earlier external text. Rebuild from random initialization on an approved native corpus before claiming an exclusively native-data model.

## Tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Current limitations

The seed dataset is small. UTF-8 support is not multilingual competence. Training loss alone does not establish answer quality. A meaningful assistant requires a much larger original corpus, held-out evaluation, human review, and repeated training.

---

**NodeScaleAI · Cluster AI**
