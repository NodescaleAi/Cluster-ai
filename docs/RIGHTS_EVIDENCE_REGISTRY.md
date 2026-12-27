# Rights Evidence Registry

The registry records per-example source, evidence references, permitted use scopes, and review decisions. It does not prove that evidence is authentic or provide a legal opinion.

## Original project-owner seeds: internal training only

For `cluster_native_v1.jsonl`, the repository contains a project-owner approval and an explicit internal-training-only restriction. `prepare_owner_authorized_training.py` maps that existing approval into a separate local training copy and registry. The registry accepts this owner authorization only for exact original Cluster AI seed records and the `internal_training` scope. It does not authorize redistribution of the source dataset or release of model weights. Contributor, third-party, and AI-generated candidate records continue to require independent evidence review.

## Create a registry

~~~bash
python rights_evidence_registry.py init --dataset data/native/cluster_native_v1.jsonl --output artifacts/rights_registry_v1.json
~~~

Repeat for v2, v3, and v4 using their corresponding JSONL paths and distinct output names. Keep the generated JSON as a review template; do not fill missing evidence with guesses.

## Evidence to collect

- **Original owner-authored content:** original source files, drafts, version history, or other provenance showing who created it; record the owner's declared permission scope.
- **Contributor submissions:** contributor identity/contact held securely, dated written permission or contributor agreement, exact content covered, permitted purposes, modification and redistribution terms.
- **Third-party datasets or text:** canonical source URL, exact dataset/version, license text and version, attribution requirements, restrictions, and any separate permission needed.
- **AI-generated drafts:** generation provenance and the applicable service/tool terms for the relevant date and use. AI generation alone is not treated as proof of rights or public redistribution permission.
- **Public-domain claims:** authoritative source establishing public-domain status in the relevant jurisdiction and the reason it applies.

Do not commit private identity documents, addresses, signatures, access tokens, or confidential contracts into a public repository. Store sensitive evidence securely and put only a stable, access-controlled evidence reference in the registry.

## Review and scope

Each entry has a rights state. 'owner_declared' records the owner's statement; it is not independent clearance. 'cleared_internal_training' and 'cleared_public_distribution' require an actual independent reviewer, evidence references inspected, UTC date, role, rationale, and the exact scope. Dataset publication and model-weight publication must be reviewed as separate artifacts/scopes. Use 'public_dataset_distribution' and 'model_weights_distribution' as distinct permitted_scopes values; a generic public clearance must not be reused for both. Commercial use, modification, redistribution, and attribution requirements should be stated explicitly where relevant.

The registry's structural audit cannot verify a reviewer's identity, qualifications, evidence authenticity, or legal conclusions. For legal/licensing decisions, involve a responsible adult and a qualified reviewer.

## Audit

~~~bash
python rights_evidence_registry.py audit --dataset data/native/cluster_native_v1.jsonl --registry artifacts/rights_registry_v1.json

python rights_evidence_registry.py audit --dataset data/native/cluster_native_v1.jsonl --registry artifacts/rights_registry_v1.json --require-scope internal_training
~~~

The second command fails closed until every record has matching evidence, independent review, and the requested scope. Any change to a dataset record invalidates its SHA-256 fingerprint and requires the registry entry to be reconciled and reviewed again.

Create separate registries and run separate audits for every dataset. Never copy a clearance decision from one dataset or scope to another.


For separate public-scope checks, use the same audit command with one scope at a time:

~~~bash
python rights_evidence_registry.py audit --dataset data/native/cluster_native_v1.jsonl --registry artifacts/rights_registry_v1.json --require-scope public_dataset_distribution
python rights_evidence_registry.py audit --dataset data/native/cluster_native_v1.jsonl --registry artifacts/rights_registry_v1.json --require-scope model_weights_distribution
~~~


## Training preflight integration

The native training preflight now requires a rights registry and checks that every record has independent evidence review for internal training. The default path is 'artifacts/rights_registry_v1.json'; use the explicit flag when the registry is stored elsewhere:

~~~bash
python native_training_preflight.py --dataset data/native/cluster_native_v1.jsonl --config configs/native_cpu.json --rights-registry artifacts/rights_registry_v1.json --require-ready
~~~

A missing registry, changed record fingerprint, missing evidence reference, owner-only declaration, or absent internal-training scope blocks the preflight. The registry must be separately reviewed for each dataset.
