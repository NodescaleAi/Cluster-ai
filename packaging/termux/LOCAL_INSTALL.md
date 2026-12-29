# Termux installation

This repository now contains a Termux `.deb` package definition and a GitHub Actions build workflow. The signed public Termux APT repository is still not published, so `pkg install cluster-ai` is not available yet. The `.deb` build artifact is a packaging milestone, not an APT repository. Do not add unofficial or untrusted package sources claiming to provide it.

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

## Current limitations

- The checkpoint is experimental and is not ChatGPT-level; responses may be incoherent.
- This installer does not train the model.
- `pkg install cluster-ai` requires a signed Termux APT repository, a published signing key and a configured source entry. Those release steps are not complete. The repository currently builds a `.deb` artifact through GitHub Actions; the source installer remains the usable path.
- Install only code and checkpoints from the official NodescaleAi repository.
