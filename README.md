# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI is an experimental small-language-model project. It trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Research prototype. The repository contains a starter training and inference pipeline plus multi-turn conversation formatting. It does not yet contain a production-ready assistant, Android app, or a useful trained checkpoint.

## Project principles

- Train model weights from scratch and document the process.
- Prefer reproducible experiments and honest evaluation over unsupported capability claims.
- Support CPU and CUDA environments through PyTorch.
- Keep cloud training separate from the planned Android inference app.
- Use only appropriately licensed or authorized training data.

## Current milestone: conversational foundation

- [x] Decoder-only Transformer and UTF-8 byte tokenizer.
- [x] Training/validation split, checkpoint saving, and CSV metrics.
- [x] Held-out evaluation with loss and perplexity reports.
- [x] Dataset provenance template and plain-text corpus preparation.
- [x] Interactive terminal chat CLI.
- [x] Role-based conversation formatting for system/user/assistant messages.
- [x] Multi-turn chat history with context-window trimming.
- [x] UTF-8-safe response slicing by token IDs.
- [x] JSONL conversation corpus preparation utility.
- [x] Unit tests for conversation formatting and response extraction.
- [ ] Train a useful baseline on a documented, authorized conversational corpus.

The byte tokenizer represents UTF-8 text without an unknown-token error. Its trade-off is longer sequences than a trained subword tokenizer. The current model still needs substantial training data and compute; adding conversation formatting does not itself make the model knowledgeable.

## Conversation dataset format

Create a UTF-8 JSONL file with one conversation per line. Each record contains a non-empty `messages` array. Supported roles are `system`, `user`, and `assistant`.

```json
{"messages":[{"role":"system","content":"You are Cluster AI."},{"role":"user","content":"Hello"},{"role":"assistant","content":"Hello!"}]}
{"messages":[{"role":"user","content":"What is Python?"},{"role":"assistant","content":"Python is a programming language."}]}
```

Convert it into the role-marked text format:

```bash
python prepare_conversations.py --input data/conversations.jsonl --output data/conversations.txt
```

The output can be used as a UTF-8 training text corpus with the existing training pipeline. Only use data you created, public-domain material, or datasets whose license explicitly permits this use. Do not include private conversations, personal data, passwords, or secrets.

## Architecture

```text
Authorized conversation corpus -> UTF-8 bytes -> Decoder-only Transformer
                                                       |
                                                       v
                                             Checkpoint + metrics
                                                       |
                                     +-----------------+----------------+
                                     v                                  v
                              Multi-turn chat                    Held-out evaluation
```

## Repository layout

```text
Cluster-ai/
├── .github/workflows/tests.yml
├── cluster_ai/
│   ├── __init__.py
│   ├── conversation.py
│   ├── evaluation.py
│   ├── model.py
│   └── tokenizer.py
├── configs/small.json
├── data/
│   ├── README.md
│   ├── manifest.example.json
│   └── train.txt
├── tests/
│   ├── test_conversation.py
│   ├── test_evaluation.py
│   └── test_model.py
├── chat.py
├── evaluate.py
├── generate.py
├── prepare_conversations.py
├── prepare_data.py
├── requirements.txt
├── train.py
└── README.md
```

## Quick start (Linux)

Use Python 3.10 or newer and a PyTorch build suitable for your machine. For CUDA, choose the matching command from the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Create a tiny smoke-test checkpoint:

```bash
python train.py --config configs/small.json --max-steps 20
python chat.py
```

Type `/exit` to quit. The included corpus is only a tiny pipeline sample and 20 steps are only a smoke test. Expect poor or nonsensical output; this is not a trained conversational assistant yet.

## Training and evaluation

Prepare an authorized UTF-8 text corpus and document its origin/license using `data/manifest.example.json`:

```bash
python prepare_data.py --input /path/to/authorized_training.txt --output data/train.txt
python train.py --config configs/small.json
python evaluate.py --checkpoint artifacts/cluster_ai.pt --text-file /path/to/held_out.txt
```

Conversation JSONL can be converted using `prepare_conversations.py` as shown above. Keep evaluation data separate from training data.

## Configuration

Edit `configs/small.json` to change model width, attention heads, layers, context length, batch size, training steps, learning rate, warmup, and evaluation frequency. Keep `n_embd` divisible by `n_head`. Start small and increase settings only after checking available memory.

## Roadmap

- [x] Initial from-scratch Transformer and training pipeline.
- [x] UTF-8 byte tokenizer and corpus preparation.
- [x] Validation safeguards, learning-rate schedule, and experiment metrics.
- [x] Held-out evaluation and perplexity reporting.
- [x] Interactive terminal inference.
- [x] Multi-turn conversation foundation and JSONL data preparation.
- [ ] Train a baseline on a documented, authorized conversational dataset.
- [ ] Compare byte and subword tokenization.
- [ ] Export an inference checkpoint for a mobile runtime.
- [ ] Build and benchmark the Android application layer.

## Responsible data and reporting

Use only your own, public-domain, or properly licensed text. Record dataset sources, licenses, preprocessing, and collection dates. Never commit credentials, private data, or confidential documents. Keep evaluation data separate from training data. Report hardware, model parameters, token count, training steps, and evaluation method. Do not automatically collect private chat history for training; any feedback dataset should be explicitly opted into and reviewed.

## License

No license has been added yet. Until a license is published, normal copyright restrictions apply; do not assume the code is available for unrestricted reuse.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
