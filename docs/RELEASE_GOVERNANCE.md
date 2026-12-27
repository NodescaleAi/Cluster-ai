# Release and issue governance

## Signing plan

A future published package repository should sign repository metadata with a dedicated offline or hardware-backed maintainer key. Keep the private key outside this repository and CI logs. Publish the public key fingerprint and rotation/revocation procedure alongside repository instructions. Do not use `[trusted=yes]` or embed signing secrets in the package recipe. This is a plan; no repository key or signed APT repository currently exists.

## Versioning and changelog

`VERSION` is the release version source. Use semantic versioning after the first public release and add user-visible changes to `CHANGELOG.md`. Do not increment a release version for an unverified draft or claim release readiness from a CLI wrapper alone.

## Release candidate checklist

Before publishing, require a clean checkout, passing latest-commit CI, full dependency and asset inventory, license notices, rights/privacy review, benchmark provenance and limitations, clean Termux build/install/inference checks, signed repository metadata, and a tested upgrade/uninstall path. Training remains separately gated by human review of every included record.

## Issue triage

File reproducible bug reports with the project version, OS/Python/PyTorch versions, command, and redacted error text. Never attach datasets, private conversations, checkpoints, access tokens, or signing keys. Report suspected vulnerabilities privately to maintainers rather than publishing exploit details; maintainers should acknowledge, reproduce, assess impact, prepare a fix, and coordinate disclosure. No post-release support or response-time guarantee is currently offered.

## License and notices status

The package recipe currently declares MIT, but the repository does not yet contain a reviewed project license file or a complete third-party notice set. Treat this as a release blocker. Resolve the project license and verify dependency/data rights before publishing notices or artifacts. See `docs/LICENSE_COMPATIBILITY.md` for the review matrix. For records using explicit informed consent, keep evidence private and record only an opaque evidence reference, scope, type, and UTC capture time in the dataset.

## Safety review status

Synthetic safety cases in `tests/fixtures/safety_cases_v1.jsonl` are pending human review. They are not training data and cannot pass the approved-case gate until reviewers verify the request category, expected response, rationale, and wording.
