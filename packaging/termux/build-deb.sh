#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG="$ROOT/packaging/termux/deb"
OUT="${1:-$ROOT/dist}"
mkdir -p "$OUT"
for required in chat.py termux_doctor.py cluster_ai/model.py cluster_ai/tokenizer.py packaging/termux/download_checkpoint.py; do
  test -f "$ROOT/$required" || { echo "Missing required file: $required" >&2; exit 2; }
done
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R "$PKG/." "$STAGE/"
install -d "$STAGE/data/data/com.termux/files/usr/share/clusterai"
cp -R "$ROOT/cluster_ai" "$STAGE/data/data/com.termux/files/usr/share/clusterai/"
install -m 644 "$ROOT/chat.py" "$ROOT/termux_doctor.py" "$ROOT/packaging/termux/download_checkpoint.py" "$STAGE/data/data/com.termux/files/usr/share/clusterai/"
install -d "$STAGE/data/data/com.termux/files/usr/bin"
install -m 755 "$PKG/usr/bin/clusterai" "$PKG/usr/bin/Cluster-AI" "$PKG/usr/bin/clusterai-download-checkpoint" "$STAGE/data/data/com.termux/files/usr/bin/"
chmod 755 "$STAGE/DEBIAN/postinst"
chmod 755 "$STAGE/data/data/com.termux/files/usr/bin/clusterai" "$STAGE/data/data/com.termux/files/usr/bin/Cluster-AI"
# The template usr/ directory is source-only; never ship root /usr in Termux.
rm -rf "$STAGE/usr"
test ! -e "$STAGE/usr"
mkdir -p "$OUT"
dpkg-deb --build --root-owner-group "$STAGE" "$OUT/cluster-ai_0.1.0_all.deb"
echo "Built: $OUT/cluster-ai_0.1.0_all.deb"
