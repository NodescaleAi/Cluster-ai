# Multilingual evaluation: encoding integrity

Run a lightweight audit over a JSONL file whose records contain `metadata.language` and a `messages` array:

```bash
python audit_multilingual_encoding.py \
  --input data/native/cluster_native_v1.jsonl \
  --output artifacts/multilingual_encoding_audit.json
```

The report counts declared language labels and message roles, measures Unicode characters and UTF-8 bytes, and checks exact encode/decode round-trips using Cluster AI's current byte tokenizer.

## What a pass means

A pass means the text survives the tokenizer's UTF-8 byte encoding and decoding without change, for every inspected message. It does **not** mean the model understands English, Hindi, or Hinglish. It does not test grammar, translation, factuality, reasoning, or safety. It does not load a model checkpoint or train anything.

For real multilingual capability evaluation, create a separate held-out benchmark with original prompts and human-written scoring rubrics, reviewed by fluent speakers. Keep it out of SFT training, record permission/rights for every item, and report human scores separately by language. Never infer proficiency from tokenizer coverage or training loss.
