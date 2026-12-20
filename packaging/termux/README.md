# Termux packaging and release status

## Intended command

```sh
pkg install clusterai
clusterai
```

This is the desired end-user interface, **not a currently published package**. No signed APT repository or tested Android ARM64 .deb is published.

## PyTorch runtime decision

PyTorch is not mathematically required to define a Transformer, but the current Cluster AI model, training code, checkpoint format, and chat runtime are implemented with PyTorch. Keeping it avoids an unverified rewrite of the model and training stack.

The package recipe now declares Termux's `python-torch` package as a dependency and pins the Cluster AI source to a full Git commit. The official Termux package repository currently has a `python-torch` build recipe. Actual availability still depends on the user's configured Termux repository/mirror and package index; verify on-device with:

```sh
pkg update
pkg search python-torch
```

If it is not listed, do not install a random wheel or add an untrusted APT source. Report the output so repository configuration and compatibility can be diagnosed.

## Milestones 17–20

### 17 — Runtime doctor and checkpoint contract

Run:

```sh
clusterai --doctor
```

The diagnostic checks required app files, whether PyTorch can actually be imported, and whether a local checkpoint exists. It is read-only and exits non-zero if inference is blocked. The checkpoint is intentionally not bundled with the app package; the default location is `~/.clusterai/cluster_ai.pt`, or set `CLUSTERAI_CHECKPOINT`.

### 18 — Package integrity gate

`scripts/audit_termux_package.py` checks required recipe metadata, requires a full immutable Git commit and expected commit date, checks the canonical source URL, verifies the PyTorch dependency, and checks that the wrapper and doctor exist. Termux's Git-source checkout validates the requested commit. This is a static gate only.

### 19 — Automated packaging checks

The standard test workflow checks the shell wrapper with `sh -n` and runs the unit tests, including doctor behavior and the pinned-recipe audit. These checks do not replace building and installing the package on a clean Android/Termux device.

### 20 — Release-readiness and publishing gate

Before publishing, a maintainer must:
1. Build the package using the official Termux package build system for aarch64.
2. Resolve and test the declared PyTorch dependency on the target Termux/Android version.
3. Install the .deb in a clean Termux environment and run `clusterai --doctor` plus a real checkpoint inference smoke test.
4. Generate APT metadata and sign it with a protected repository key. Never use `[trusted=yes]` for a public release.
5. Publish repository metadata and packages, then verify installation from a clean client.

No signing key, package repository, release artifact, or device-test result is fabricated by this project. Until all checks pass, do not claim `pkg install clusterai` works.

## Current blockers

- The pinned recipe has not yet been built into an Android ARM64 .deb.
- A working `python-torch` import on the user's exact Termux environment has not been demonstrated.
- No signed APT repository is configured.

Useful upstream references:
- [Termux package build guide](https://github.com/termux/termux-packages/wiki/Building-packages)
- [Termux new package guide](https://github.com/termux/termux-packages/wiki/Creating-new-package)
- [Termux APT repository tooling](https://github.com/termux/termux-apt-repo)
