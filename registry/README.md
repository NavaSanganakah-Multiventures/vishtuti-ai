# विष्टुति प्रशिक्षण रजिस्टर — dataset और model lineage

**Prepared, presented, learned** are three different states:
1. A dataset is prepared and versioned. Its source file, canonical record IDs and manifest are hashed.
2. A trainer actually presents some records. Its instrumentation must log record ID and count after a batch is consumed; the immutable JSONL log has its own SHA-256 and counts. Do not infer actual presentations from an epoch setting, a loader scan, or what a candidate intended to use.
3. Learning is assessed by independent evaluation on a versioned split, and never proven by a dataset hash or low training loss.

Historical checkpoints without training manifests/logs remain **historical_unknown**. Missing data is unknown, not zero. Do not infer their dataset contents from model responses or invent an old run. Keep model cards with checkpoint/tokenizer/code/dataset hashes, architecture and limitation/metrics separately, linking evaluation reports.

## What stays in Git, and what stays out

This directory is a small control index. `foundation-arithmetic-v1.json` is a reproducibly generated **prepared, not trained** data index; it is not a model run. Preserve full record manifests securely in local storage or a private, versioned object store (R2/DVC), including immutable source and log hashes. Publish only approved, non-sensitive metadata. Even a content hash of short sensitive text can be susceptible to guessing; never put private chats, identifiable records, tokens, credentials, raw copyrighted books or restricted metadata in a public Git repository. A source-use declaration is supplied by the operator; it does not validate that source's license or authorize public redistribution.

Suggested later open-source integration: DVC for Git-linked data/model versions with an S3-compatible private R2 remote, DataTrove for large-scale fuzzy/near-duplicate detection, MLflow for training experiments, and GitHub Actions for small offline data-quality checks. None is installed, configured or enabled by this ledger. GitHub Actions are not a substitute for GPU training; do not upload cloud credentials or automatically publish candidate weights.

## Build and verify locally

```sh
python tools/foundation_arithmetic.py --output ./foundation-data-v1
mkdir ./foundation-manifests
python tools/data_ledger.py build \
  --input ./foundation-data-v1/train/train.jsonl \
  --output ./foundation-manifests/train.json \
  --dataset-id foundation-arithmetic --version v1-seed-20261222 \
  --split train --source-ref 'Repository tools/foundation_arithmetic.py (seed 20261222)' \
  --license-label 'Owner-generated; internal training use declared for train, publication license not established' \
  --group-namespace foundation-arithmetic-v1 --training-use-declared
```

Repeat for validation/test using their `evaluation/` file and split flags, omitting `--training-use-declared`. Never combine the generated evaluation directory into training. Then:
```sh
python tools/data_ledger.py audit --manifest ./foundation-manifests/train.json ./foundation-manifests/validation.json ./foundation-manifests/test.json
```

This fails closed for duplicate canonical records or repeated/conflicting canonical Q&A questions across selected manifests, overlapping group hashes across splits, multiple snapshots per dataset/split, and mixed dataset versions or group namespaces. Canonical normalization uses Unicode NFC and CRLF normalization only, retaining case and code whitespace. Exact hashing cannot find paraphrases or all near duplicates; use an additional documented near-duplicate process when the corpus grows. Compare the actual active manifest set, not two superseded versions of the same dataset. If intentionally rehearsing old data to avoid forgetting, reuse the original manifest reference and record actual presentation counts; do not duplicate the same row in a new manifest. Train/validation/test membership must never cross.

## Training-run record

A `vishtuti-training-run-v1` JSON record has:
- `run_id`, `phase` (pretraining/midtraining/instruction/alignment/experiment), `status`, exact full `code_commit`, `base_checkpoint_sha256`, `tokenizer_sha256`, list of selected immutable `dataset_manifest_sha256`.
- For a scratch model, set `base_checkpoint_sha256: null` with `initialization: {"type":"random","seed":42,"config_sha256":"...","initial_weights_sha256":null}`. An actual completed scratch run requires the hash of measured initialized tensor bytes; planned runs may leave it null. Never use a fictional base checkpoint digest.
- planned: `consumption: {"status":"not_run"}`, no output checkpoint.
- completed: actual trainer JSONL log (`{"record_id":"<canonical ID>","count":1}` per consumed presentation or aggregate event), its SHA-256 and presentation totals per unique ID under `consumption: {"status":"recorded","log_sha256":"...","presentations":[...]}`; exact `output_checkpoint_sha256`.
- historical_unknown: `consumption: {"status":"unknown","reason":"..."}`, unknown hashes may be null; if no dataset manifests are known, empty refs and null record counts. Never write unsupported historical rows.

Run audit:
```sh
python tools/data_ledger.py audit --manifest ./foundation-manifests/train.json ./foundation-manifests/validation.json ./foundation-manifests/test.json --run planned-run.json
# completed only, add --consumption-log actual-trainer-events.jsonl
```

A completed run audit checks actual log SHA and aggregated counts against declared consumption and refuses any validation/test record as consumed training. This validates recorded data, not the truthfulness of trainer instrumentation; that needs code review. The current legacy training script does not yet emit this per-presentation log. Before any future real training integrate instrumentation at the consumed batch, validate the manifest and tokenizer, then version a separate model artifact. Keep test metrics and evidence; do not label a planned run or aligned UNTRAINED checkpoint as learned.

## Scratch checkpoint archive registry

[`scratch-checkpoints.json`](scratch-checkpoints.json) indexes independently verified private R2 backup receipts, not planned or failed jobs. It starts empty. Register each completed part through a reviewed PR using the tool documented in [checkpoint archive operations](../kaggle/scratch/CHECKPOINT-ARCHIVE.md); it stores only model identity, immutable hashes and actual aggregate training counters, not record IDs, model bytes or secrets. Part status in private operational logs is distinct from a verified archive. CI audits the lineage, cursor and immutability of entries; the local trainer still verifies actual bytes and source manifests before training.
