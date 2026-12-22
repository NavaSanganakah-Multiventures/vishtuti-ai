# Local tokenizer-only migration (untrained candidate)

This tool is a **local inspection/dry-run by default**, for the five audited
32,000-vocabulary, 12-layer Llama Vishtuti checkpoint families. It does not
use the internet, run inference or training, resize weights, upload anything,
or modify the checkpoint.

Run from the repository root with a previously extracted checkpoint directory:

```sh
python tools/migrate_tokenizer.py --checkpoint /path/to/extracted-checkpoint
```

The directory must contain `config.json`, `tokenizer.json`,
`tokenizer_config.json` and `model.safetensors`. The tool reads only the
safetensors header, validates model configuration, exact parameter count
124,668,672, both 32,000 × 768 matrices and every tensor's contiguous, non-overlapping file extent, and the known
special IDs/BPE vocabulary. It refuses mismatched lineage rather than guessing.
No weight bytes are loaded or hashed; the report labels the header hash scope.

The proposed tokenizer appends exactly 52 missing ByteLevel characters in
raw-byte order after ID 31,999. All original IDs and merges remain unchanged.
The decoder is ByteLevel, the explicit tokenizer context limit is 1,024,
and serialized backend truncation is removed so the caller must reject
overlong inputs rather than silently clip them. All five audited checkpoints
were successfully inspected by this dry-run without any file writes.

If explicitly requested, write the two tokenizer JSON files and an
incompatibility manifest in a new, separate directory:

```sh
python tools/migrate_tokenizer.py --checkpoint /path/to/extracted-checkpoint \
  --output /path/to/new-tokenizer-candidate --write-tokenizer
```

The output must not already exist and cannot be within or replace the input
checkpoint. The manifest is written last. No model config or weights are copied.
The new tokenizer vocabulary is 32,052: **do not load it with the old 32,000-row
input/output weights.** This is untrained and not a deployable model.

Next, under a separately approved and versioned experiment, expand both
embedding and output matrices to 32,052 rows, preserve all old rows and
IDs exactly, initialize *only* new rows, and train/evaluate them with
appropriate multilingual/coding coverage. Validate model output and old
behavior regressions, and do not publish until tests demonstrate quality.
The prior tokenizer-only and in-memory compatibility tests do not establish
answer quality.

Offline fixture tests:

```sh
python -m unittest discover -s tests -p 'test_tokenizer_migration.py' -v
```

The fixtures verify shape/ID checks, append-only semantics, malformed headers,
path safeguards, malformed tokenizer metadata, full data extents and no-write default. They do not train or evaluate model
answers.
