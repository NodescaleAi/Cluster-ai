# Termux installation

This repository contains a Termux `.deb` package definition, a package build workflow, and a GitHub Pages APT-repository publisher. The signed APT repository becomes installable only after the repository owner adds the `TERMUX_REPO_SIGNING_KEY` GitHub Actions secret (and optionally `TERMUX_REPO_SIGNING_PASSPHRASE`) and the Pages deployment completes. Until then, `pkg install cluster-ai` is not available. Do not add unofficial or untrusted package sources.

## 1. Install prerequisites

```sh
pkg update
pkg install git python
pkg install python-torch
```

The `python-torch` package must exist in your configured Termux repository and import successfully. If unavailable, stop here; do not install random PyTorch wheels or add untrusted repositories.

## 2. Install the runtime

```sh
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai
bash packaging/termux/install-local.sh
```

## 3. Download model weights automatically

```sh
clusterai-download-checkpoint
```

The downloader finds the newest successful, unexpired `Native-only Cluster AI training` run, downloads its `cluster-ai-native-training` artifact, extracts the best SFT checkpoint and installs it as `$HOME/.clusterai/cluster_ai.pt`. No manual artifact ZIP download or extraction is needed. If GitHub requests authentication, set `GH_TOKEN` to a token with Actions read permission and retry.

## 4. Launch

```sh
Cluster-AI
```

Optional diagnostics and CPU mode:

```sh
clusterai --doctor
Cluster-AI --cpu
```

Type `/exit` to quit. CPU speed and memory use depend on the Android device.

## Install from the signed APT repository (after publication)

Once the owner has configured the signing secret and the repository is published, the Termux setup is:

```sh
pkg update
pkg install curl
mkdir -p "$PREFIX/etc/apt/keyrings" "$PREFIX/etc/apt/sources.list.d"
curl -fsSL https://nodescaleai.github.io/Cluster-ai/apt/nodescaleai-termux-repo.asc -o "$PREFIX/etc/apt/keyrings/nodescaleai-termux-repo.asc"
echo "deb [arch=aarch64 signed-by=$PREFIX/etc/apt/keyrings/nodescaleai-termux-repo.asc] https://nodescaleai.github.io/Cluster-ai/apt stable main" > "$PREFIX/etc/apt/sources.list.d/nodescaleai.list"
pkg update
pkg install cluster-ai
clusterai-download-checkpoint
Cluster-AI
```

Do not run this repository setup until the public key and signed `InRelease` file are live. The APT publisher intentionally skips publishing when the signing secret is absent.

## Current limitations

- The checkpoint is experimental and is not ChatGPT-level; responses may be incoherent.
- This installer does not train the model.
- `pkg install cluster-ai` requires a signed Termux APT repository, a published signing key and a configured source entry. Those release steps are not complete. The repository currently builds a `.deb` artifact through GitHub Actions; the source installer remains the usable path.
- Install only code and checkpoints from the official NodescaleAi repository.
