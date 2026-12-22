# Local embedding-alignment candidate (UNTRAINED)

After reviewing the [tokenizer-only migration](TOKENIZER-MIGRATION.md), this
separate optional tool aligns the original 32,000-row input and output
matrices with the 32,052-entry tokenizer. It requires locally installed
PyTorch, Transformers, tokenizers and safetensors; it uses CPU and explicit
offline/local-only loading. It performs **no training or model publication**.

Default inspection performs an in-memory alignment and validation, no output
files:

```sh
python tools/align_embeddings.py --checkpoint /path/to/extracted-checkpoint
```

Before alignment the source safetensors tensor bytes are fingerprinted and
compared against all loaded tensors, including dtype and shape. The exact
same old token IDs from two representable probe texts are used before and
after resizing; both original vocabulary logits must match bit-for-bit.
Both original input/output matrix slices and every other tensor must retain
their exact source bytes. Only appended rows are assigned the mean of the
corresponding original matrix. The context remains 1024. A mismatch aborts
the operation rather than falling back to an unverified conversion.

To explicitly save a local candidate after the checks pass, first use the
separate tokenizer tool to write the matching tokenizer-only candidate:

```sh
python tools/migrate_tokenizer.py --checkpoint /path/to/extracted-checkpoint \
  --output /path/to/new-tokenizer-only --write-tokenizer
python tools/align_embeddings.py --checkpoint /path/to/extracted-checkpoint \
  --tokenizer-candidate /path/to/new-tokenizer-only \
  --output /path/to/new-aligned-model --write-weights
```

Both output directories must be new and separate from the original. The
candidate tokenizer files and lineage manifest must match the freshly
inspected source exactly. Saving is safetensors-only; the tool rereads and
checks every saved tensor's bytes before writing the final
`UNTRAINED_ALIGNED_CANDIDATE.json` manifest. Neither the new token behavior
nor model answer quality is verified by these compatibility checks.

The aligned weights are **untrained**, new token rows are only initialized,
and the candidate must not be deployed or published as a production model.
Train/evaluate in a separately approved experiment; use independent held-out
and multilingual/coding evaluations, not merely repeated old probe logits.

Offline contract checks (no model downloads/dependencies):

```sh
python -m unittest discover -s tests -p 'test_embedding_alignment.py' -v
```
