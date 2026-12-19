# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI is an experimental small-language-model project. Its first milestone is a compact decoder-only Transformer trained from randomly initialized weights on text prepared by the project. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Project status:** Early research prototype. The training and inference pipeline is the starting point; no production-ready assistant, mobile app, or pretrained checkpoint is included yet.

## Goals

- Build and understand a small language model from the fundamentals.
- Train the model from scratch using a transparent, reproducible pipeline.
- Keep the first model small enough for practical experiments on modest cloud hardware.
- Support CPU and CUDA training where PyTorch is available.
- Keep Android integration separate from model training so mobile devices are not required to train the model.
- Publish clear experiments, limitations, and evaluation results.

## Current milestone

The initial codebase provides:

- A character-level tokenizer built from the training corpus.
- A compact decoder-only Transformer with causal self-attention.
- A training loop with validation loss, gradient clipping, and checkpoint saving.
- Text generation from a saved checkpoint.
- A tiny sample corpus for smoke-testing the pipeline.

The sample corpus is only test data. It is not enough to create a useful general-purpose language model.

## Architecture

```text
Text corpus
    |
    v
Character tokenizer
    |
    v
Token ID sequences
    |
    v
Decoder-only Transformer
    |
    +---- Training + validation
    |
    v
Checkpoint (model weights + vocabulary + config)
    |
    v
Autoregressive text generation
```

The first model uses token embeddings, learned positional embeddings, causal multi-head self-attention, feed-forward blocks, layer normalization, and a language-model output head.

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
│   └── train.txt
├── tests/
│   └── test_model.py
├── .gitignore
├── generate.py
├── requirements.txt
├── train.py
└── README.md
```

## Quick start

Use Python 3.10 or newer. PyTorch installation depends on your operating system and whether you have a supported CUDA GPU. Follow the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) if the default install command is not suitable for your machine.

### 1. Create an environment

```bash
python -m venv .venv
```

Activate it:

- Linux/macOS: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Prepare training text

Put a UTF-8 plain-text corpus in `data/train.txt`. Use text you have permission to use. The included file is a tiny smoke-test corpus.

### 4. Train

```bash
python train.py --config configs/small.json
```

Checkpoints are written to `artifacts/`.

### 5. Generate text

```bash
python generate.py --checkpoint artifacts/cluster_ai.pt --prompt "Cluster AI"
```

Generation is experimental and may be incoherent, especially when trained only on the sample corpus.

### 6. Run the shape test

```bash
python -m unittest discover -s tests -v
```

## Configuration

The starter configuration lives in `configs/small.json`. It controls model width, attention heads, layers, context length, batch size, learning rate, training steps, and evaluation interval.

Start with the small settings. Increase model size only after the pipeline works and the available memory has been checked.

## Android and cloud development plan

**Cloud training:** use a supported Python/PyTorch environment for experiments and checkpoint creation.

**Android runtime:** a later milestone will add a lightweight inference interface for Android. The initial repository does not yet contain an Android application or an optimized mobile model format.

The intended workflow is:

1. Train and evaluate the model in the cloud.
2. Save a versioned checkpoint and record its configuration.
3. Export/convert the model for a mobile runtime in a separate milestone.
4. Integrate the runtime into an Android app and measure latency and memory use.

## Responsible data and evaluation

- Use licensed, public-domain, or otherwise authorized training data.
- Keep dataset sources and preprocessing notes with each experiment.
- Do not put private data, credentials, API keys, or personal information in the repository.
- Evaluate on held-out text; do not report training loss as proof of general intelligence.
- Record model size, dataset size, training steps, hardware, and evaluation method for every published result.

## Roadmap

- [x] Establish the project structure and first training pipeline.
- [ ] Add a documented dataset preparation and validation workflow.
- [ ] Add experiment logs and reproducible evaluation.
- [ ] Compare tokenizer and model-size choices.
- [ ] Add checkpoint export for mobile inference.
- [ ] Build the Android application layer.
- [ ] Publish model cards and benchmark results.

## Contributing

Issues and focused pull requests are welcome. Please include reproduction steps for bugs and experiment details for model changes.

## License

No license has been added yet. Until a license is published, normal copyright restrictions apply; do not assume the code is available for unrestricted reuse.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
