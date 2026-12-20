# Termux packaging and release status

## Intended command

```sh
pkg install clusterai
clusterai
```

This is the desired end-user interface, **not a currently published package**. The repository recipe is a draft and no signed APT repository or tested Android ARM64 .deb is published.

## Milestones 17–20

### 17 — Runtime doctor and checkpoint contract

Run:

```sh
clusterai --doctor
```

The diagnostic checks required app files, whether PyTorch can actually be imported, and whether a local checkpoint exists. It is read-only and exits non-zero if inference is blocked. The checkpoint is intentionally not bundled with the app package; the default location is `~/.clusterai/cluster_ai.pt`, or set `CLUSTERAI_CHECKPOINT`.

### 18 — Package integrity gate

`scripts/audit_termux_package.py` checks required recipe metadata, rejects disabled checksum verification and moving branch URLs, and verifies that the wrapper and doctor exist. This is a static gate only. It intentionally reports **BLOCKED** until the recipe points to an immutable release and includes a verified SHA-256.

### 19 — Automated packaging checks

The standard test workflow checks the shell wrapper with `sh -n` and runs the unit tests, including doctor behavior and a test proving that the current unsafe draft recipe remains blocked. These checks do not replace building and installing the package on a clean Android/Termux device.

### 20 — Release-readiness and publishing gate

Before publishing, a maintainer must:
1. Create a versioned source release and verify its archive SHA-256.
2. Build the package using the official Termux package build system for aarch64.
3. Resolve and test a supported PyTorch runtime on the target Termux/Android version.
4. Install the .deb in a clean Termux environment and run `clusterai --doctor` plus a real checkpoint inference smoke test.
5. Generate APT metadata and sign it with a protected repository key. Never use `[trusted=yes]` for a public release.
6. Publish repository metadata and packages, then verify installation from a clean client.

No signing key, package repository, release artifact, or device-test result is fabricated by this project. Until all checks pass, do not claim `pkg install clusterai` works.

## Current blockers

- The current build recipe is still a draft and uses an unpinned branch source / skipped checksum; the audit intentionally fails closed until that is corrected.
- A working PyTorch import on the user's exact Termux environment has not been demonstrated.
- No signed APT repository is configured.

Useful upstream references:
- [Termux package build guide](https://github.com/termux/termux-packages/wiki/Building-packages)
- [Termux new package guide](https://github.com/termux/termux-packages/wiki/Creating-new-package)
- [Termux APT repository tooling](https://github.com/termux/termux-apt-repo)
