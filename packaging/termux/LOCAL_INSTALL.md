# Local Termux installation

This is a source-runtime installation path for a Termux device. It is separate from the unpublished `pkg install clusterai` package repository.

## 1. Install prerequisites

In Termux:

```sh
pkg update
pkg install git python
pkg install python-torch
```

The `python-torch` package must exist in the configured Termux repository and import successfully on the device. If it is unavailable, stop here; do not use random PyTorch wheels or untrusted repositories.

## 2. Clone and install

```sh
git clone https://github.com/NodescaleAi/Cluster-ai.git
cd Cluster-ai
bash packaging/termux/install-local.sh
```

The installer copies the model runtime to Termux's shared application directory and installs the `clusterai` command. It checks that PyTorch imports, but it does not download model weights.

## 3. Check the runtime

```sh
clusterai --doctor
```

The default checkpoint path is:

```text
$HOME/.clusterai/cluster_ai.pt
```

If your authorized checkpoint is stored elsewhere, set its path before launching:

```sh
export CLUSTERAI_CHECKPOINT="$HOME/path/to/cluster_ai.pt"
clusterai --doctor
clusterai --cpu
```

The checkpoint must match this repository's model configuration and tokenizer. Do not rename an unrelated checkpoint to make it appear compatible.

## 4. Start chatting

```sh
clusterai --cpu
```

Type `/exit` to quit. CPU speed and memory use depend on the Android device.

## What this installer does not do

- It does not train Cluster Flash.
- It does not include or download a checkpoint.
- It does not make the current experimental model coherent or ChatGPT-level.
- It does not publish a signed Termux APT repository or make `pkg install clusterai` available.

The current model's answer quality is not established. Treat this as an inference/runtime setup for an authorized experimental checkpoint, not a finished assistant.
