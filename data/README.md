# Training data

Place a UTF-8 plain-text corpus at `data/train.txt`.

For a separate source file, run:

```bash
python prepare_data.py --input /path/to/authorized_corpus.txt --output data/train.txt
```

Use only text you are authorized to use (for example, your own writing or appropriately licensed/public-domain material). Keep a note of each dataset's source, license, collection date, and preprocessing steps in your experiment notes. Do not commit private, confidential, or personal data.

The checked-in `train.txt` is a tiny smoke-test sample, not a meaningful language-model training dataset. The training script keeps the final portion of the corpus for validation and stops with an error if either split is too small for the configured context length.
