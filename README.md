# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI is an experimental small-language-model project. It trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Research prototype. The repository contains a starter training and inference pipeline plus evaluation tooling. It does not yet contain a production-ready assistant, Android app, or a useful pretrained checkpoint.

## Project principles

- Train model weights from scratch and document the process.
- Prefer reproducible experiments and honest evaluation over unsupported capability claims.
- Support CPU and CUDA environments through PyTorch.
- Keep cloud training separate from the planned Android inference app.
- Use only appropriately licensed or authorized training data.

## Current milestone: evaluation foundations

- [x] Decoder-only Transformer with causal self-attention.
- [x] UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- [x] Explicit train/validation split and small-corpus safeguards.
- [x] Warmup and cosine learning-rate schedule.
- [x] Gradient clipping, best-validation checkpoint saving, and CSV training metrics.
- [x] Corpus preparation utility and dataset documentation.
- [x] Independent held-out evaluation with mean loss and perplexity.
- [x] JSON evaluation reports and automated evaluation tests.
- [ ] Run a baseline experiment on a documented, authorized dataset.

The byte tokenizer represents UTF-8 text without an unknown-token error. Its trade-off is longer sequences than a trained subword tokenizer.

## Architecture

```text
Authorized training corpus + dataset manifest
        |
        v
Corpus cleanup and UTF-8 byte tokenizer
        |
        v
Train / validation split
        |
        v
Decoder-only Transformer (random initialization)
        |
        +---- Training loss and validation loss
        |
        v
Best checkpoint + CSV experiment metrics
        |
        v
Separate held-out evaluation corpus
        |
        v
Mean loss + perplexity + JSON report
```

## Repository layout

```text
Cluster-ai/
├── .github/workflows/tests.yml
├── cluster_ai/
│   ├── __init__.py
│   ├── evaluation.py
│   ├── model.py
│   └── tokenizer.py
├── configs/small.json
├── data/
│   ├── README.md
│   ├── manifest.example.json
│   └── train.txt
├── tests/
│   ├── test_evaluation.py
│   └── test_model.py
├── .gitignore
├── evaluate.py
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

### Prepare training data

The included `data/train.txt` is only a tiny smoke-test corpus. For meaningful experiments, prepare a larger authorized text corpus:

```bash
python prepare_data.py --input /path/to/authorized_training.txt --output data/train.txt
```

Copy `data/manifest.example.json` to a dataset-specific manifest and document the real source and license. Keep held-out evaluation text separate from training text.

### Train

```bash
python train.py --config configs/small.json
```

For a short pipeline smoke run:

```bash
python train.py --config configs/small.json --max-steps 20
```

Training writes `artifacts/cluster_ai.pt` (best checkpoint) and `artifacts/metrics.csv` (training and validation metrics).

### Generate

```bash
python generate.py --checkpoint artifacts/cluster_ai.pt --prompt "Cluster AI" --tokens 120
```

### Evaluate on held-out text

Use a separate UTF-8 text file that was not used for training:

```bash
python evaluate.py --checkpoint artifacts/cluster_ai.pt --text-file /path/to/held_out.txt
```

The command writes `artifacts/evaluation.json` containing mean next-token loss, perplexity, evaluated token count, checkpoint metadata, and device. Perplexity is tokenizer- and dataset-dependent; compare results only under matching conditions.

### Run tests

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the unit tests automatically on pushes and pull requests to `main`.

## Configuration

Edit `configs/small.json` to change model width, attention heads, layers, context length, batch size, training steps, learning rate, warmup, and evaluation frequency. Keep `n_embd` divisible by `n_head`. Start small and increase settings only after checking available memory.

## Roadmap

- [x] Initial from-scratch Transformer and training pipeline.
- [x] Fixed-vocabulary multilingual byte tokenizer.
- [x] Dataset preparation and train/validation safeguards.
- [x] Reproducible seed, learning-rate schedule, and experiment metrics.
- [x] Held-out evaluation and perplexity reporting.
- [ ] Run and record a baseline experiment on a documented, authorized dataset.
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
- Do not describe a low training loss or perplexity score as proof of general intelligence.

## License

No license has been added yet. Until a license is published, normal copyright restrictions apply; do not assume the code is available for unrestricted reuse.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
