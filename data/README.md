# Training and evaluation data

Training corpora, raw downloads, and evaluation text are intentionally excluded from Git. Keep authorized datasets on your own machine or in access-controlled storage. Do not commit private data, credentials, or model checkpoints.

## Multilingual corpora

The current tokenizer encodes UTF-8 bytes, so it can represent text in any Unicode writing system without an unknown-character vocabulary. This does **not** mean the model already understands every language. It must be trained on substantial, high-quality examples for each language and script.

Prepare one UTF-8 plain-text file per language, using a language tag as the filename:

```text
my_language_data/
  en.txt
  hi.txt
  ur.txt
  ar.txt
  bn.txt
  ta.txt
  fr.txt
  es.txt
```

Use valid BCP-47 or ISO-style language tags where possible (for example `en`, `hi`, `ur`, `ar`, `bn`, `ta`). Include native-script material where applicable. Each file should contain clean paragraphs, not just a few sample sentences.

Mix the files into a single corpus:

```bash
python prepare_multilingual_data.py --input-dir /path/to/my_language_data --output data/train.txt
```

The script interleaves paragraphs from the language files and adds language labels. It does not translate text, verify language quality, or guarantee equal token counts. Review corpus size and balance before training. Include regional variants and scripts only when you have suitable data.

## Dataset manifest

Keep a private copy of `manifest.example.json` for each dataset and record source, license, collection date, languages, and preprocessing. Set `approved_for_training` to true only after verifying that the source and license permit the intended use. Do not commit manifests that reveal private sources or sensitive collection details.

## Preparing a single-language corpus

```bash
python prepare_data.py --input /path/to/authorized_training.txt --output data/train.txt
```

## Evaluating a checkpoint

Keep held-out evaluation text separate from training text:

```bash
python evaluate.py --checkpoint artifacts/cluster_ai.pt --text-file /path/to/held_out.txt
```

Perplexity depends on tokenizer and dataset; compare runs only when evaluation text and tokenization are identical.
