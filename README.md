# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI is an experimental small-language-model project. It trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Research prototype. The repository contains a starter training and inference pipeline. It does not yet contain a production-ready assistant, Android app, or a useful pretrained checkpoint.

## Project principles

- Train model weights from scratch and document the process.
- Prefer reproducible experiments and honest evaluation over unsupported capability claims.
- Support CPU and CUDA environments through PyTorch.
- Keep cloud training separate from the planned Android inference app.
- Use only appropriately licensed or authorized training data.

## Current milestone: training foundations

- [x] Decoder-only Transformer with causal self-attention.
- [x] UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- [x] Explicit train/validation split; training fails clearly when the corpus is too small.
- [x] Warmup and cosine learning-rate schedule.
- [x] Gradient clipping and best-validation checkpoint saving.
- [x] CSV experiment metrics.
- [x] Corpus preparation and validation utility.
- [x] Tests for model shapes, generation, and multilingual tokenizer round trips.

The byte tokenizer can represent any UTF-8 text without an unknown-token error. Its trade-off is longer sequences than a trained subword tokenizer; a subword tokenizer is a future experiment, not a claim of this milestone.

## Architecture

```text
Authorized UTF-8 corpus
        |
        v
Corpus cleanup and validation
        |
        v
UTF-8 byte tokenizer (256 IDs)
        |
        v
Train / validation split
        |
        v
Decoder-only Transformer
        |
        +---- loss, evaluation, CSV metrics
        |
        v
Best validation checkpoint
        |
        v
Autoregressive text generation
```

The network uses token embeddings, learned positional embeddings, causal multi-head self-attention, feed-forward blocks, layer normalization, and a language-model output head.

## Repository layout

```text
Cluster-ai/
├── cluster_ai/
│   ├── __init__.py
│   ├── model.py
│   └── tokenizer.py
├── configs/
│   └── small.json
├── data/
│   ├── README.md
│   └── train.txt
├── tests/
│   └── test_model.py
├── .gitignore
├── generate.py
├── prepare_data.py
├── requirements.txt
├── train.py
└── README.md
```

## Quick start

Use Python 3.10 or newer. Install a PyTorch build suitable for your machine. For CUDA, choose the matching command from the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
```

Activate the environment:

- Linux/macOS: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Prepare data

The included `data/train.txt` is only a tiny smoke-test corpus. For meaningful experiments, prepare a larger authorized text corpus:

```bash
python prepare_data.py --input /path/to/authorized_corpus.txt --output data/train.txt
```

The utility normalizes line endings, removes null bytes and blank lines, checks the minimum corpus size, and reports the resulting size. Keep dataset source and license notes with your experiment records.

### Train

```bash
python train.py --config configs/small.json
```

For a short smoke run:

```bash
python train.py --config configs/small.json --max-steps 20
```

Training writes:

- `artifacts/cluster_ai.pt` — best checkpoint by validation loss.
- `artifacts/metrics.csv` — train loss, validation loss, and learning rate by evaluation step.

### Generate

```bash
python generate.py --checkpoint artifacts/cluster_ai.pt --prompt "Cluster AI" --tokens 120
```

The generated output depends heavily on corpus quality, size, model capacity, and training time. The tiny checked-in corpus is not enough to produce useful general-purpose responses.

### Test

```bash
python -m unittest discover -s tests -v
```

## Configuration

Edit `configs/small.json` to change model width, attention heads, layers, context length, batch size, training steps, learning rate, warmup, and evaluation frequency. Keep `n_embd` divisible by `n_head`. Start small and increase settings only after checking available memory.

## Development roadmap

- [x] Initial from-scratch Transformer and training pipeline.
- [x] Fixed-vocabulary multilingual byte tokenizer.
- [x] Dataset preparation and train/validation safeguards.
- [x] Reproducible seed, learning-rate schedule, and experiment metrics.
- [ ] Run and record baseline experiments on a suitable cloud or local machine.
- [ ] Add a documented dataset manifest and held-out evaluation suite.
- [ ] Compare byte and subword tokenization.
- [ ] Evaluate model-size and context-length trade-offs.
- [ ] Export an inference checkpoint for a mobile runtime.
- [ ] Build and benchmark the Android application layer.

## Android and cloud plan

**Cloud training:** train and evaluate in a supported Python/PyTorch environment, then keep versioned checkpoints and experiment records.

**Android inference:** a later milestone will convert a trained checkpoint to a mobile-compatible runtime and measure latency and memory use on target devices. The repository does not yet include that Android application.

## Responsible data and reporting

- Use your own, public-domain, or properly licensed text.
- Record dataset sources, licenses, preprocessing, and collection dates.
- Never commit credentials, private data, or confidential documents.
- Keep evaluation data separate from training data.
- Report hardware, model parameters, token count, training steps, and evaluation method.
- Do not describe a low training loss as proof of intelligence or general capability.

## License

No license has been added yet. Until a license is published, normal copyright restrictions apply; do not assume the code is available for unrestricted reuse.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
