# License and rights inventory

This is a project review worksheet, not a legal determination. Do not publish or train from assets whose data rights are pending.

| Asset | Current evidence | Status | Required decision |
|---|---|---|---|
| Cluster AI source code | Root `LICENSE` and `COPYRIGHT` identify AGPL-3.0-only for covered project software | **Declared** | Keep notices aligned in packaging and distribution |
| PyTorch runtime | Declared in `requirements.txt` and Termux package recipe | **Review required** | Inventory exact notices for each supported distribution |
| Native conversation records | Per-record content approval, rights metadata, and separate rights-evidence registry | **Pending for current records** | Human review must verify rights and any private consent evidence before use |
| Benchmark prompts and references | Per-record source, license, attribution, and reviewer fields | **Per-record review required** | Confirm rights and keep held-out files separate from training |
| Generated checkpoints and reports | Derived from a model and exact dataset/benchmark hashes | **Not a substitute for source rights** | Rebuild or invalidate after source deletion or rights changes |
| Other third-party data/models | Not part of the native training flow | **Prohibited until reviewed** | Record provenance and license before adding an asset |

The AGPL project-software license does not automatically license datasets, model weights, generated outputs, trademarks, or third-party dependencies. Before release, ship license texts/notices for every packaged dependency or asset and verify the package contains them.
