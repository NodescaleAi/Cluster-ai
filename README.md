# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Experimental research prototype. It has a from-scratch training pipeline and generation code, but no useful trained checkpoint yet.

## Multilingual support

The UTF-8 byte tokenizer can represent text from Unicode writing systems including Devanagari, Arabic, Bengali, Tamil, Chinese, Cyrillic, and Latin. Representation is not understanding: useful performance in a language requires enough clean, high-quality training examples in that language. Build coverage progressively and evaluate each language separately.

Prepare one authorized UTF-8 file per language:

```text
language_data/
  en.txt
  hi.txt
  ur.txt
  ar.txt
  bn.txt
  ta.txt
  fr.txt
  es.txt
```

Audit the source files before mixing them:

```bash
python audit_multilingual_data.py --input-dir /path/to/language_data --output artifacts/data_audit.json
```

The audit reports per-language paragraph and UTF-8 byte counts, very short paragraphs, exact duplicates, and large size imbalances. It does not detect the actual language, assess factual quality, or verify licenses. Review warnings and balance the source data before training.

Mix paragraphs into a corpus:

```bash
python prepare_multilingual_data.py --input-dir /path/to/language_data --output data/train.txt
```

The script interleaves paragraphs and adds language labels. It does not translate text, verify language quality, or guarantee equal token counts.

## Per-language evaluation

Keep held-out text separate from training data, with one file per language:

```text
held_out/
  en.txt
  hi.txt
  ur.txt
  ar.txt
```

After training a checkpoint, run:

```bash
python evaluate_multilingual.py \
  --checkpoint artifacts/cluster_ai.pt \
  --input-dir /path/to/held_out \
  --output artifacts/multilingual_evaluation.json
```

The report contains metrics separately for each language. Use the same tokenizer and evaluation protocol when comparing runs. Byte-level perplexity is not a direct measure of answer quality and should not be compared to scores from a different tokenizer. Include human-reviewed sample answers in future language quality evaluations.

## Automatic reply length

The model is intended to emit `### End:` when its answer is complete. It should learn to end concise replies sooner and detailed explanations later from varied training examples. Start chat with:

```bash
python chat.py
```

The generation limit is only a safety ceiling, not a user-selected answer length:

```bash
python chat.py --max-new-tokens 512
```

## Conversation dataset

Prepare UTF-8 JSONL with one conversation per line:

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4."}]}
{"messages":[{"role":"user","content":"Explain photosynthesis in detail."},{"role":"assistant","content":"A complete, detailed explanation goes here."}]}
```

Convert it:

```bash
python prepare_conversations.py --input /path/to/conversations.jsonl --output data/conversations.txt
```

The formatter appends the assistant end marker automatically. Include concise, normal, and detailed examples across target languages.

## Private training files

Raw datasets, processed corpora, conversation JSONL, evaluation text, model checkpoints, and experiment artifacts are excluded by `.gitignore`. The public repository keeps code and preparation scripts, not private training content. The previous tiny `data/train.txt` sample was removed from the latest tree; older Git history may still contain it.

Use only text you created, public-domain material, or datasets whose license permits model training. Do not commit private conversations, personal data, passwords, secrets, or credentials. Keep held-out evaluation data separate. Do not automatically collect user chats for training; feedback must be explicitly opted into and reviewed.

## Quick start (Linux)

Use Python 3.10 or newer and a PyTorch build suitable for your machine. For CUDA, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare_multilingual_data.py --input-dir /path/to/language_data --output data/train.txt
python train.py --config configs/small.json
python chat.py
```

The repository does not include a useful trained checkpoint or a large training corpus yet. A small smoke test is not enough to create a capable assistant.

## Roadmap

- [x] From-scratch decoder-only Transformer.
- [x] UTF-8 byte tokenizer and multilingual corpus preparation.
- [x] Training, validation, and held-out evaluation.
- [x] Multi-turn conversation preparation and learned end marker.
- [x] Per-language held-out evaluation report.
- [ ] Assemble a substantial, licensed corpus for each target language.
- [ ] Train and evaluate language-by-language.
- [ ] Add human-reviewed multilingual answer-quality benchmarks.
- [ ] Compare byte tokenizer with multilingual BPE/subword tokenization.
- [ ] Export a mobile inference checkpoint and benchmark Android runtime.

## License

No license has been added yet. Until one is published, normal copyright restrictions apply.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
