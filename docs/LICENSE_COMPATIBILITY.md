# License and rights inventory

This is a review worksheet, not a legal determination. Do not publish or train from assets whose status is pending.

| Asset | Current evidence | Status | Required decision |
|---|---|---|---|
| Cluster AI source code | Package recipe declares MIT; no reviewed root `LICENSE` file is present | **Unresolved** | Maintainer must choose and add the project license, then align package metadata |
| PyTorch runtime | Declared in `requirements.txt` and Termux recipe | **Review required** | Record exact installed/upstream license notices for each supported distribution |
| Native conversation records | Per-record `license`, `permission_basis`, source notes, review checklist, and audit trail fields | **Pending for current seed records** | Human review must verify rights and any private consent evidence before approval |
| Benchmark prompts and references | Per-record source, license, attribution, and reviewer fields | **Per-record review required** | Confirm rights and keep held-out files separate from training |
| Generated checkpoints and reports | Derived from the model and the exact training/benchmark hashes | **Not a substitute for source rights** | Rebuild or invalidate after source deletion or rights changes |
| Other third-party data/models | No third-party training corpus or pretrained weights are part of the training flow | **Prohibited until reviewed** | Record provenance and license before adding any asset |

Before release, add license texts/notices for the project and every packaged dependency or asset, then verify the package contains them. A metadata string or package recipe alone does not establish compatibility.
