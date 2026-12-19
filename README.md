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

## Current milestone: terminal inference

- [x] Decoder-only Transformer and UTF-8 byte tokenizer.
- [x] Training/validation split, checkpoint saving, and CSV metrics.
- [x] Held-out evaluation with loss and perplexity reports.
- [x] Dataset provenance template and corpus preparation utility.
- [x] Interactive terminal chat CLI for local checkpoint testing.
- [x] GitHub Actions unit tests.
- [ ] Train a useful baseline on a documented, authorized corpus.

The byte tokenizer represents UTF-8 text without an unknown-token error. Its trade-off is longer sequences than a trained subword tokenizer.

## Architecture

```text
Authorized corpus -> UTF-8 bytes -> Decoder-only Transformer
                                      |
                                      v
                           Checkpoint + metrics
                                      |
                         +------------+-----------+
                         v                        v
                   Terminal chat            Held-out evaluation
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
├── chat.py
├── evaluate.py
├── generate.py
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
```

## Run on Android with Termux

PyTorch wheels are generally not installed directly into standard Termux's Android/Bionic Python environment. The supported test route is to run an Ubuntu userland inside Termux with `proot-distro`, then install Linux ARM64 PyTorch there. This runs on the device CPU; it is not Android-native acceleration.

In Termux:

```bash
pkg update -y
pkg install proot-distro git -y
proot-distro install ubuntu
proot-distro login ubuntu
```

Inside Ubuntu:

```bash
apt update
apt install -y python3 python3-venv python3-pip git
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

Create a tiny smoke-test checkpoint:

```bash
python train.py --config configs/small.json --max-steps 20
```

Start the interactive terminal test:

```bash
python chat.py
```

Type `/exit` to quit. The included corpus is only a tiny pipeline sample and 20 steps are only a smoke test. Expect poor or nonsensical output; this is not a trained conversational assistant yet.

If PyTorch installation fails on the device, use a supported Linux ARM64 cloud/PC environment for training and inference, then transfer the checkpoint into the repository's `artifacts/` folder. Do not commit large checkpoint files to Git.

## Training and evaluation

Prepare an authorized UTF-8 corpus and document its origin/license using `data/manifest.example.json`:

```bash
python prepare_data.py --input /path/to/authorized_training.txt --output data/train.txt
python train.py --config configs/small.json
```

Evaluate using a separate held-out text file:

```bash
python evaluate.py --checkpoint artifacts/cluster_ai.pt --text-file /path/to/held_out.txt
```

Generate a single continuation:

```bash
python generate.py --checkpoint artifacts/cluster_ai.pt --prompt "Cluster AI" --tokens 120
```

## Configuration

Edit `configs/small.json` to change model width, attention heads, layers, context length, batch size, training steps, learning rate, warmup, and evaluation frequency. Keep `n_embd` divisible by `n_head`. Start small and increase settings only after checking available memory.

## Roadmap

- [x] Initial from-scratch Transformer and training pipeline.
- [x] UTF-8 byte tokenizer and corpus preparation.
- [x] Validation safeguards, learning-rate schedule, and experiment metrics.
- [x] Held-out evaluation and perplexity reporting.
- [x] Interactive terminal inference.
- [ ] Train a baseline on a documented, authorized dataset.
- [ ] Compare byte and subword tokenization.
- [ ] Export an inference checkpoint for a mobile runtime.
- [ ] Build and benchmark the Android application layer.

## Responsible data and reporting

Use only your own, public-domain, or properly licensed text. Record dataset sources, licenses, preprocessing, and collection dates. Never commit credentials, private data, or confidential documents. Keep evaluation data separate from training data. Report hardware, model parameters, token count, training steps, and evaluation method.

## License

No license has been added yet. Until a license is published, normal copyright restrictions apply; do not assume the code is available for unrestricted reuse.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
