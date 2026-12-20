#!/usr/bin/env bash
# Run the complete native-only pipeline. Every gate must pass before training.
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATASET="${DATASET:-data/native/cluster_native_v1.jsonl}"
CONFIG="${CONFIG:-configs/native_cpu.json}"
MAX_STEPS="${MAX_STEPS:-}"

if [[ ! -f "$DATASET" ]]; then
  echo "ERROR: native dataset not found: $DATASET" >&2
  exit 2
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: training config not found: $CONFIG" >&2
  exit 2
fi
if [[ -n "$MAX_STEPS" && ! "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: MAX_STEPS must be a positive integer." >&2
  exit 2
fi

echo "[1/4] Strict native dataset audit..."
"$PYTHON" audit_native_dataset.py \
  --input "$DATASET" \
  --output artifacts/native_dataset_audit.json \
  --require-training-ready

echo "[2/4] Read-only training preflight..."
"$PYTHON" native_training_preflight.py \
  --dataset "$DATASET" \
  --config "$CONFIG" \
  --output artifacts/native_training_preflight.json \
  --require-ready

echo "[3/4] Prepare native-only corpus and provenance manifest..."
"$PYTHON" prepare_native_corpus.py \
  --input "$DATASET" \
  --output data/native/native_pretrain.txt \
  --manifest artifacts/native_corpus_manifest.json

echo "[4/4] Train from fresh random initialization..."
if [[ -n "$MAX_STEPS" ]]; then
  "$PYTHON" train.py --config "$CONFIG" --max-steps "$MAX_STEPS"
else
  "$PYTHON" train.py --config "$CONFIG"
fi

echo "Training command completed. Review artifacts/native_pretrain/metrics.csv and generated outputs."
