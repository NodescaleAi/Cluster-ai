# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Experimental research prototype. It has a from-scratch training pipeline and generation code, but no useful trained checkpoint yet.

## Multilingual support

The current tokenizer converts UTF-8 text into byte tokens. This allows it to represent text from any Unicode writing system, including Devanagari, Arabic, Bengali, Tamil, Chinese, Cyrillic, Latin, and others, without a fixed character vocabulary.

**Representation is not understanding.** The model will only learn a language well if the training corpus contains enough clean, high-quality examples in that language. "All languages" is not a realistic one-step promise: many languages have limited digital data, multiple scripts, or regional varieties. Build coverage progressively and measure each language separately.

Prepare one authorized UTF-8 file per language, named with a language tag:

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

Mix the paragraphs into a training corpus:

```bash
python prepare_multilingual_data.py --input-dir /path/to/language_data --output data/train.txt
```

The script interleaves paragraphs and adds language labels. It does not translate, verify, or guarantee equal token balance. Review data quantity and quality for every language before training. Use native writing systems and include regional variants when suitable licensed data exists.

## Automatic reply length

The model is trained to emit `### End:` when its answer is complete. It should learn to end concise replies sooner and detailed explanations later from varied examples in the training data. The chat interface has a maximum-token safety ceiling only; it does not ask the user to choose short or long mode.

```bash
python chat.py
```

Optional safety ceiling:

```bash
python chat.py --max-new-tokens 512
```

A longer ceiling does not make answers more knowledgeable. The model must learn both answer quality and when to stop from substantial, authorized training data.

## Conversation dataset

Prepare UTF-8 JSONL with one conversation per line:

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4."}]}
{"messages":[{"role":"user","content":"Explain photosynthesis in detail."},{"role":"assistant","content":"A complete, detailed explanation goes here."}]}
```

Convert it to the role-marked format:

```bash
python prepare_conversations.py --input /path/to/conversations.jsonl --output data/conversations.txt
```

The formatter appends the assistant end marker automatically. Include concise, normal, and detailed answers across all target languages. Do not put the end marker in source assistant content.

## Private training files

Raw datasets, processed corpora, conversation JSONL, evaluation text, model checkpoints, and experiment artifacts are excluded by `.gitignore`. The public repository keeps the training code and data-preparation scripts, not the private training content.

The previous tiny `data/train.txt` smoke-test corpus has been removed from the repository. You must provide your own authorized corpus before training. Git history may still contain older versions of a previously committed file; removing it from the latest tree does not erase old Git history or copies already cloned. If a dataset must be confidential, use a private repository or access-controlled storage and consider rewriting history only after making a backup.

## Quick start (Linux)

Use Python 3.10 or newer and a PyTorch build suitable for your machine. For CUDA, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Prepare a corpus first. For multilingual training:

```bash
python prepare_multilingual_data.py --input-dir /path/to/language_data --output data/train.txt
python train.py --config configs/small.json
python chat.py
```

For a single language, use `prepare_data.py`. For conversational data, use `prepare_conversations.py`. Keep held-out evaluation material separate from training data.

## Responsible data and evaluation

Use only text you created, public-domain material, or datasets whose license permits model training. Keep a private manifest recording source, license, language, collection date, and preprocessing. Do not commit private conversations, personal data, passwords, secrets, or credentials. Do not automatically collect user chats for training; feedback must be explicitly opted into and reviewed.

Evaluate quality separately for each language and script. Track data volume, validation loss, and held-out examples per language; an overall score can hide weak performance in low-resource languages.

## Roadmap

- [x] From-scratch decoder-only Transformer.
- [x] UTF-8 byte tokenizer that can represent multilingual Unicode text.
- [x] Training, validation, and held-out evaluation pipeline.
- [x] Multi-turn conversation preparation and learned end marker.
- [x] Multilingual corpus preparation utility.
- [x] Ignore private datasets and model artifacts in Git.
- [ ] Assemble a substantial, licensed corpus for each target language.
- [ ] Train and evaluate language-by-language.
- [ ] Compare byte tokenizer with multilingual BPE/subword tokenization.
- [ ] Export a mobile inference checkpoint and benchmark Android runtime.

## License

No license has been added yet. Until one is published, normal copyright restrictions apply.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
