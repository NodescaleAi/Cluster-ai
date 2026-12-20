# Cluster AI native data registry

## Cluster Native Dataset v1

- Path: `data/native/cluster_native_v1.jsonl`
- Origin: original seed conversations authored specifically for the Cluster AI project in this repository.
- Third-party datasets: none used to create this seed.
- Languages represented: English, Hindi, and Hinglish.
- Size: 30 conversation records.
- Rights metadata: project-authored contribution; redistribution license is not yet finalized.
- Review state: every record is `pending_human_review`.
- Training state: not yet approved for supervised fine-tuning.

This is a small bootstrap set, not a complete pretraining corpus. Do not describe it as broad multilingual coverage. Before training, a project maintainer must review every record for factual correctness, safety, privacy, language quality, and rights, then explicitly approve it. Keep held-out benchmark items separate.

## Legacy data note

Earlier development included a Multilingual Open Text (MOT) text-import/pretraining path and an OpenAssistant conversation importer. Those third-party dataset paths have been removed from the active project. Historical Git commits and already-produced checkpoints are not rewritten by deleting importer code; any checkpoint trained using external text must be treated as legacy. To meet a strict native-data-only requirement, train a fresh model from random initialization using an approved native corpus.
