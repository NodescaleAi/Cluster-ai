# Cluster AI

**An independent, from-scratch language-model research project by NodeScaleAI.**

Cluster AI trains a compact decoder-only Transformer from randomly initialized weights. It does **not** load Qwen, Llama, Gemma, or another pretrained model.

> **Status:** Experimental research prototype. The model can generate text from its learned weights, but it does not yet have a useful trained checkpoint or production-ready assistant.

## Current capabilities

- Decoder-only Transformer and UTF-8 byte tokenizer.
- Training/validation split, checkpoint saving, CSV metrics, and held-out evaluation.
- Multi-turn chat formatting and JSONL conversation preparation.
- Top-k sampling and repetition penalty.
- Model-controlled reply ending through a learned assistant end marker.
- Tests for generation controls and conversation formatting.

The model does not use a hand-written response map. It predicts the next token from its learned weights. Its answer length is intended to be learned from examples: a concise answer ends with the end marker sooner; a detailed answer emits more text before the marker. The chat program has a maximum-token safety ceiling, but no short/long mode is selected by the user.

**Important:** This behavior only becomes meaningful after training on a substantial, varied, high-quality, authorized conversation dataset containing examples of both concise and detailed answers. The tiny included sample and a 20-step smoke test will not teach reliable answer length or useful knowledge.

## Automatic reply length

After training, start chat:

```bash
python chat.py
```

The model is trained to emit `### End:` when its current answer is complete. The inference loop stops when it generates that marker. A small question should learn to receive a short answer, while a request for a detailed explanation should learn to continue longer, based on patterns in the training examples.

`--max-new-tokens` is only a safety ceiling, not a requested answer length:

```bash
python chat.py --max-new-tokens 512
```

The default ceiling is 512 UTF-8 byte tokens. Since one visible character may use several byte tokens, this is not a word count. If the model has not learned the end marker, it may continue until the ceiling; the ceiling prevents unlimited generation.

## Conversation dataset

Create a UTF-8 JSONL file with one conversation per line:

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4.\n### End:"}]}
{"messages":[{"role":"user","content":"Explain photosynthesis in detail."},{"role":"assistant","content":"Photosynthesis is the process ... [full detailed explanation]"}]}
```

The preparation utility adds the assistant end marker automatically; do not include it in the source assistant content:

```bash
python prepare_conversations.py --input data/conversations.jsonl --output data/conversations.txt
```

Include a balanced mix of short factual answers, normal explanations, and detailed responses. The assistant message content should contain the answer only. The formatter appends `### End:` after each assistant turn.

Use only data you created, public-domain material, or datasets whose license explicitly permits this use. Do not include private conversations, personal data, passwords, or secrets. Keep held-out evaluation data separate from training data.

## Quick start (Linux)

Use Python 3.10 or newer and a PyTorch build suitable for your machine. For CUDA, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --config configs/small.json --max-steps 20
python chat.py
```

The included corpus is only a pipeline smoke-test sample. Twenty steps only verify that training runs; expect poor or nonsensical output.

## Training a real baseline

Prepare a documented, authorized UTF-8 corpus and update `configs/small.json` to point to it:

```bash
python prepare_data.py --input /path/to/authorized_training.txt --output data/train.txt
python train.py --config configs/small.json
python evaluate.py --checkpoint artifacts/cluster_ai.pt --text-file /path/to/held_out.txt
```

Track dataset source, license, preprocessing, token count, hardware, training steps, validation loss, and held-out results. Do not automatically collect private chat history for training; feedback must be explicitly opted into and reviewed.

## Architecture

```text
Authorized short + detailed conversations
                  |
            UTF-8 byte tokenizer
                  |
        Decoder-only Transformer
                  |
        Learned checkpoint + metrics
                  |
        Model predicts answer tokens
                  |
        Model emits ### End: when done
```

## Roadmap

- [x] From-scratch Transformer and training pipeline.
- [x] UTF-8 byte tokenizer and corpus preparation.
- [x] Validation, metrics, and held-out evaluation.
- [x] Multi-turn chat and JSONL conversation preparation.
- [x] Learned assistant end marker and model-controlled stopping.
- [ ] Build and document a substantial authorized conversational corpus with varied answer lengths.
- [ ] Train and evaluate a useful baseline model.
- [ ] Compare byte tokenizer with BPE/subword tokenizer.
- [ ] Export an inference checkpoint for a mobile runtime.
- [ ] Build and benchmark the Android application layer.

## License

No license has been added yet. Until one is published, normal copyright restrictions apply.

---

**NodeScaleAI · Cluster AI**  
Independent model research, built step by step.
