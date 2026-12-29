# Local Termux installation

This source-runtime path installs Cluster AI and can automatically fetch the latest successful native SFT checkpoint from this public GitHub repository. It is separate from the unpublished `pkg install clusterai` APT package repository.

## 1. Install prerequisites

```sh
pkg update
pkg install git python
pkg install python-torch
```

The `python-torch` package must exist in the configured Termux repository and import successfully. If unavailable, stop here; do not use random PyTorch wheels or untrusted repositories.

## 2. Install the runtime

```sh
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai
bash packaging/termux/install-local.sh
```

## 3. Automatically download model weights

No manual Actions-artifact download or ZIP extraction is needed:

```sh
clusterai-download-checkpoint
```

The downloader finds the newest successful, unexpired `Native-only Cluster AI training` run, downloads its `cluster-ai-native-training` artifact, extracts the best SFT checkpoint and installs it as:

```text
$HOME/.clusterai/cluster_ai.pt
```

It uses Python's standard library. Since GitHub Actions artifacts expire, a fresh successful training run is required if no unexpired artifact is available. Public-repository artifact access may be rate-limited; if GitHub requests authentication, set `GH_TOKEN` to a token with Actions read permission and retry.

## 4. Run Cluster Flash

```sh
clusterai --doctor
clusterai --cpu
```

Type `/exit` to quit. CPU speed and memory use depend on the Android device.

## Important limitations

- The downloader fetches an existing experimental checkpoint; it does not train the model.
- The current checkpoint is not ChatGPT-level and may generate incoherent answers.
- This does not publish a signed Termux APT repository or enable `pkg install clusterai`.
- Use only checkpoints from the official NodescaleAi repository and inspect release/workflow provenance.
