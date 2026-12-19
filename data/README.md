# Training and evaluation data

Keep training and evaluation corpora separate. Never evaluate on the same text used to optimize model weights.

## Dataset manifest

Copy `manifest.example.json` to a new manifest for each dataset and replace every placeholder. Record the source, license, collection date, languages, and preprocessing steps. Set `approved_for_training` to true only after checking that the source and license permit the intended use.

## Preparing a corpus

```bash
python prepare_data.py --input /path/to/authorized_training.txt --output data/train.txt
```

The checked-in `train.txt` is a tiny smoke-test sample only. It is not a meaningful training dataset.

## Evaluating a checkpoint

Keep held-out evaluation text outside the training corpus, then run:

```bash
python evaluate.py --checkpoint artifacts/cluster_ai.pt --text-file /path/to/held_out.txt
```

The command writes a JSON report under `artifacts/evaluation.json`. Perplexity depends on tokenizer and dataset; compare runs only when the evaluation corpus and tokenization are identical.
