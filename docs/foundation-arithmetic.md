# Foundational arithmetic data seed (प्रारम्भिक गणित)

This generator is a narrow, deterministic experiment, not a broad language corpus or a trained model. It creates original integer-arithmetic examples in Hindi, Sanskrit and English. All labels are calculated, not supplied by a teacher model. It exercises add/subtract/multiply/exact division, Devanagari/ASCII numeral forms, and simple prompt wording.

Generate locally, with no remote access:
```sh
python tools/foundation_arithmetic.py --output ./foundation-arithmetic-v1
python -m unittest discover -s tests -v
```

The three partitions are 720 training, 120 validation, 120 test, balanced by four operations and three languages. Each inverse relation has one group (e.g. 8+9 and 17−9 share a group), no group occurs twice. The generated files include source, operands, exact expected integer, language, group and manifest SHA-256 for provenance. This guarantees partition isolation **within this generated seed**, not that mistakes or questions are absent from pre-existing checkpoint training data.

Only `train/train.jsonl` may be used as training input. Do not mix `evaluation/` into training or upload the whole folder under a bucket prefix automatically consumed as training data. Use validation for model selection and test only for final comparison. This seed intentionally uses a small number of templates; it must not be duplicated, oversampled indiscriminately, or mistaken for diverse natural language data.

Before an experiment, verify exact tokenizer round-trip on every question/answer and that prompt plus completion and EOS fit actual model context. The legacy tokenizer silently drops certain bytes. Use a separately versioned lossless tokenizer candidate and verified embedding alignment before training; the new embeddings are initially untrained. Do not present this seed as a completed checkpoint or a quality guarantee.
