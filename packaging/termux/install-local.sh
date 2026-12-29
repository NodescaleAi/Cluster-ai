#!/data/data/com.termux/files/usr/bin/bash
# Install the Cluster AI source runtime and automatic checkpoint downloader.
set -euo pipefail

if [[ -z "${PREFIX:-}" || ! -d "$PREFIX" ]]; then
  echo "Run this script inside Termux; PREFIX is not set." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP_DIR="$PREFIX/share/clusterai"
BIN_DIR="$PREFIX/bin"
PYTHON="${PYTHON:-python}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python is missing. Install it with: pkg install python" >&2
  exit 2
fi

if ! "$PYTHON" -c 'import torch' >/dev/null 2>&1; then
  echo "PyTorch is missing. On supported Termux repositories try: pkg install python-torch" >&2
  echo "Do not install untrusted wheels or add untrusted package repositories." >&2
  exit 2
fi

for required in chat.py termux_doctor.py cluster_ai/model.py cluster_ai/tokenizer.py packaging/termux/download_checkpoint.py packaging/termux/bin/Cluster-AI; do
  if [[ ! -f "$ROOT/$required" ]]; then
    echo "Required source file is missing: $required" >&2
    exit 2
  fi
done

mkdir -p "$APP_DIR" "$BIN_DIR"
cp -R "$ROOT/cluster_ai" "$APP_DIR/"
cp "$ROOT/chat.py" "$ROOT/termux_doctor.py" "$ROOT/packaging/termux/download_checkpoint.py" "$APP_DIR/"
install -m 755 "$ROOT/packaging/termux/bin/clusterai" "$BIN_DIR/clusterai"
install -m 755 "$ROOT/packaging/termux/bin/Cluster-AI" "$BIN_DIR/Cluster-AI"
install -m 755 "$ROOT/packaging/termux/bin/clusterai-download-checkpoint" "$BIN_DIR/clusterai-download-checkpoint"

echo "Cluster AI runtime installed."
echo "Run: clusterai --doctor"
echo "Download the latest successful SFT checkpoint automatically:"
echo "  clusterai-download-checkpoint"
echo "Start the assistant with: Cluster-AI"
