#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:-$ROOT/web/apt}"
DEB="${2:-$ROOT/dist/cluster-ai_0.1.0_all.deb}"
: "${TERMUX_REPO_SIGNING_KEY:=}"
: "${TERMUX_REPO_SIGNING_PASSPHRASE:=}"

if [[ -z "$TERMUX_REPO_SIGNING_KEY" ]]; then
  echo "APT repository signing is not configured; skipping signed repository publication."
  echo "Add TERMUX_REPO_SIGNING_KEY in GitHub Actions secrets to enable pkg install."
  exit 0
fi
command -v gpg >/dev/null
command -v apt-ftparchive >/dev/null
test -f "$DEB"

WORK="$(mktemp -d)"
GNUPGHOME="$WORK/gnupg"
mkdir -m 700 "$GNUPGHOME"
export GNUPGHOME
trap 'rm -rf "$WORK"' EXIT

printf '%s' "$TERMUX_REPO_SIGNING_KEY" | gpg --batch --import
FINGERPRINT="$(gpg --batch --with-colons --list-secret-keys | awk -F: '$1=="fpr"{print $10; exit}')"
if [[ -z "$FINGERPRINT" ]]; then
  echo "No private signing key found in TERMUX_REPO_SIGNING_KEY." >&2
  exit 2
fi

rm -rf "$OUT"
mkdir -p "$OUT/pool/main" "$OUT/dists/stable/main"
for arch in aarch64 arm i686 x86_64; do
  mkdir -p "$OUT/dists/stable/main/binary-$arch"
done
cp "$DEB" "$OUT/pool/main/"
(
  cd "$OUT"
  for arch in aarch64 arm i686 x86_64; do
    dpkg-scanpackages --arch "$arch" pool/main /dev/null > "dists/stable/main/binary-$arch/Packages"
    gzip -9fk "dists/stable/main/binary-$arch/Packages"
  done
  cat > "$WORK/release.conf" <<'EOF'
APT::FTPArchive::Release {
  Origin "NodescaleAi";
  Label "NodescaleAi Cluster AI";
  Suite "stable";
  Codename "stable";
  Architectures "aarch64 arm i686 x86_64";
  Components "main";
  Description "Official NodescaleAi Termux packages";
};
EOF
  apt-ftparchive -c "$WORK/release.conf" release dists/stable > dists/stable/Release
)
if [[ -n "$TERMUX_REPO_SIGNING_PASSPHRASE" ]]; then
  exec 3<<<"$TERMUX_REPO_SIGNING_PASSPHRASE"
  gpg --batch --yes --pinentry-mode loopback --passphrase-fd 3 --local-user "$FINGERPRINT" --clearsign --output "$OUT/dists/stable/InRelease" "$OUT/dists/stable/Release"
  gpg --batch --yes --pinentry-mode loopback --passphrase "$TERMUX_REPO_SIGNING_PASSPHRASE" --local-user "$FINGERPRINT" --armor --detach-sign --output "$OUT/dists/stable/Release.gpg" "$OUT/dists/stable/Release"
  exec 3<&-
else
  gpg --batch --yes --local-user "$FINGERPRINT" --clearsign --output "$OUT/dists/stable/InRelease" "$OUT/dists/stable/Release"
  gpg --batch --yes --local-user "$FINGERPRINT" --armor --detach-sign --output "$OUT/dists/stable/Release.gpg" "$OUT/dists/stable/Release"
fi
gpg --batch --armor --export "$FINGERPRINT" > "$OUT/nodescaleai-termux-repo.asc"
gpg --batch --dearmor --output "$WORK/public.gpg" "$OUT/nodescaleai-termux-repo.asc"
gpgv --keyring "$WORK/public.gpg" "$OUT/dists/stable/InRelease"
gpgv --keyring "$WORK/public.gpg" "$OUT/dists/stable/Release.gpg" "$OUT/dists/stable/Release"
echo "Signed Termux APT repository prepared and signatures verified at $OUT"
