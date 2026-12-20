# Termux packaging status

Target interface:

```sh
pkg install clusterai
clusterai
```

This repository contains an initial Termux package recipe and CLI wrapper. It is **not yet installable via `pkg install clusterai`**. That requires a built and signed .deb in a Termux-compatible APT repository, plus repository configuration.

The model uses PyTorch. A supported Android/aarch64 PyTorch build must be identified and tested before real inference can be advertised. The wrapper checks `import torch` and reports the missing dependency instead of pretending to run.

Next: validate the recipe with the Termux package build system, establish a reproducible PyTorch dependency, build the .deb, sign repository metadata, publish it, and test installation on a clean Termux setup. Do not add an untrusted APT source or install unsigned packages.
