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

## Local numeric benchmark

The evaluator verifies the generated manifest hash, will not load a training split, requires an explicit prompt style, and reads only standard local Llama safetensors checkpoints. It compares whole-number answers exactly after ASCII/Devanagari digit normalization. Extra words, incorrect numbers and responses reaching the token cap without configured EOS or known END fail; a limited sample is only a diagnostic.

```sh
python tools/evaluate_foundation.py --checkpoint /path/to/model/final-model \
  --manifest ./foundation-arithmetic-v1/manifest.json --split validation \
  --style saved-chat-template --output ./validation-report.json
```

The five historical checkpoints have no saved template; for reproducibility use the **actual** verified training format where available. `--style legacy-v6 --system-prompt-file /path/to/exact-system-prompt.txt` uses that explicit file. Other styles are intentionally labelled hypotheses; never infer that one was used to train a historical version merely because it produces output. The evaluator refuses lossy input encoding and over-context prompts rather than hiding truncation. `--per-cell 1` runs 12 total balanced diagnostic questions, not the full test. It does not train or upload any model.

On the supplied v2.1 and v6.1 checkpoints, a 12-question one-per-cell diagnostic using the verified v6 training system prompt, greedy generation, 32 new tokens and repetition penalty 1.1 produced **0/12 exact number-only answers for each**. This is a bounded baseline, not a full benchmark; historical checkpoint training-corpus overlap is unknown and the exact v2.1 training prompt is not independently verified. It establishes the need for training and regression testing, not a production model recommendation.
