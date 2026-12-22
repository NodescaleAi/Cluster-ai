# Rights, training, and public-release gates

**Policy status:** engineering governance policy; not a legal opinion or independent rights verification.  
**Applies to:** native datasets, derived training corpora, checkpoints, model weights, generated artifacts, and public documentation.

## 1. Separate ownership of the repository from rights in its contents

Creating or owning this Git repository establishes control over the repository and its original source-code contributions. It does not, by itself, establish ownership or redistribution authority for every dataset record, dependency, copied excerpt, contributor submission, generated draft, checkpoint input, or third-party asset stored in or used by the project.

The project-owner declaration is retained as an authorization statement for material the owner actually owns or is authorized to use. It must not be relabeled as independent legal verification.

## 2. Required record-level rights states

Use explicit, non-interchangeable states:

- `not_reviewed`: no rights review has been recorded.
- `owner_declared`: the project owner has declared authority for a stated scope; evidence has not been independently verified.
- `evidence_pending`: supporting source, license, permission, or scope evidence is incomplete.
- `independent_review_pending`: evidence is ready for review but no independent reviewer decision exists.
- `cleared_internal_training`: an appropriately independent reviewer has checked the evidence and confirmed internal-training scope only.
- `cleared_public_distribution`: an appropriately independent reviewer has checked evidence for the exact public distribution scope, including dataset and/or model artifacts as applicable.
- `excluded`: the record must not enter training or distribution.

Never infer one state from another. In particular, `owner_declared` is not `cleared_internal_training` or `cleared_public_distribution`.

## 3. What counts as independent review

An independent review must be performed by an actual person other than the project owner and other than an AI assistant that prepared or processed the material. The reviewer must inspect the underlying evidence, not merely approve a metadata flag.

Record at least:

- reviewer name or accountable organization and role;
- review date in UTC;
- exact records or dataset version reviewed;
- evidence references actually inspected;
- source/author and applicable license or written permission;
- exact permitted purpose and scope (internal training, publication of dataset, publication of weights, commercial use, modification, redistribution, etc.);
- decision, rationale, and any restrictions.

Do not invent reviewer identities, signatures, evidence references, legal opinions, or timestamps. If no qualified independent reviewer is available, keep the independent-review state pending. For a minor project owner, involve a parent/guardian and an appropriately qualified reviewer for legal or licensing decisions.

## 4. Training gate

A record is eligible for a particular training run only if all technical/content checks pass and the rights evidence covers that exact training purpose. Eligibility must be computed from source metadata and review evidence, never manually asserted.

- Internal-training authorization does not authorize publication of the dataset or model weights.
- A record with unknown origin, unresolved license, third-party restrictions, missing permission, or pending review is excluded.
- AI-generated draft status alone does not prove that all rights or redistribution questions are resolved.
- The training manifest must identify the exact dataset files, record IDs, hashes, review states, and intended use.

## 5. Public-release gate

Dataset release and model-artifact release are separate decisions. Before publishing any dataset, checkpoint, or weights, verify rights for the exact artifact and intended distribution scope, including relevant source data and applicable third-party terms.

The release pipeline must fail closed if any included record or dependency lacks the required scope. A source-code license such as AGPL-3.0-only does not automatically license datasets, checkpoints, model weights, generated outputs, or third-party content.

## 6. Current project handling

Until the evidence and independent review described above exist:

- preserve the project-owner declaration as a declaration only;
- preserve the existing v1 internal-training-only scope and do not broaden it;
- keep v2/v3/v4 candidate records out of training unless their own gates pass;
- do not mark any record or artifact independently legally cleared;
- do not publicly redistribute the native datasets or model weights;
- continue safe engineering, tests, documentation, and evaluation that do not require blocked data.

## 7. Auditability

Every review change must be append-only or otherwise preserve the prior decision, reviewer, timestamp, evidence references, and scope. Automated audits may validate that fields are present and internally consistent; they cannot establish that evidence is authentic, that a reviewer is qualified, or that a legal conclusion is correct.

**No automated check, repository ownership claim, or project-owner declaration is a substitute for an actual independent review.**
