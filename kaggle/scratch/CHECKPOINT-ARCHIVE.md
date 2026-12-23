# Private model checkpoints: Kaggle → R2 → verified continuation

The owner chose the ~100M starter profile (one shared Hindi/English/Sanskrit model, 200,000 configured positions). Keep **all large artifacts private** in R2, separate from Git. A completed bounded training part is not a production model or proof of learning. The historical public ZIPs are not modified.

## Configuration (one private bucket)

In the protected `kaggle-control` GitHub environment:

- `KAGGLE_API_TOKEN`
- `R2_ACCOUNT_ID`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET` (optional when not configured as a Variable)

Repository Variables: `R2_BUCKET` (exact lowercase name of the one private bucket, not its URL) and `KAGGLE_OWNER` (owner username). `R2_BUCKET` may alternatively be a Secret in the protected environment. If the same name is both a variable and secret, the variable takes precedence. Use Object Read & Write access restricted to that bucket, not whole-account admin. A shared credential works for all operations; optional separate read-only corpus credentials are supported in the corpus workflow. Never log or put secret values in Git, Kaggle notebook code, model artifacts, or chat. Set private bucket permissions and consider lock rules for the checkpoint prefix; no public bucket access is required. Data stays under `scratch-corpus/`, model snapshots under `scratch-checkpoints/v1/<resume-manifest-sha256>/`. This differs from model release publishing.

## Parts and exact state

1. Start with a small GPU benchmark; measure throughput, actual memory, full validation/save time and remaining quota. Choose a bounded part, e.g. 500 **successful optimizer steps**, or fewer if the estimated time or remaining unique segments is smaller. The workflows currently allow 1–1000 steps; the default small test budget is not a claim 500 steps always fit. Keep an explicit margin before Kaggle's session timeout. Do not let a session hit the platform deadline in the middle of its save.
2. A successful part ends with the original trainer's complete `RESUME_CHECKPOINT.json` and all payloads: model weights, optimizer/scaler/RNG, tokenizer, model config, planned/completed run records, actual record consumption log, validation and candidate marker. The exact output digest is recorded by the status/collect workflow. Failed or interrupted parts are not completed; fall back to the latest already verified archived part, and explicitly review any repeated lost work before resubmitting. No mid-part automatic cloud checkpointing is implemented; each successful bounded session is one durable part. Kaggle GPU API sessions do not keep running or automatically restart forever.
3. In Actions → **Vishtuti private checkpoint archive**, first use `check` (read-only endpoint checks with no data transfer or GPU). This confirms that the R2 bucket and Kaggle read API respond, not that GPU/quota or R2 writes work. For `archive`, provide the owned scratch kernel ref, external verified resume-manifest digest and confirm one private transfer. The bounded checkpoint files are downloaded from private Kaggle output into ephemeral Actions storage, checked and sent to R2 under immutable content-addressed keys; conditional creation prevents overwrite. Each object receives checksum readback; the archive index is written last. The tool caps individual payloads at 2 GiB and aggregate at 4 GiB.
4. The workflow generates `checkpoint-receipt.json` and a `checkpoint-registry-proposal.json` when parent lineage is already registered. Review and add the proposal to [registry/scratch-checkpoints.json](../../registry/scratch-checkpoints.json) in a PR. A proposal is not a committed registry record. The registry must include parents first and refuses conflicts, malformed counters, missing ancestry and silent same-stage replay. It contains per-part successful and cumulative steps, session supervised tokens, cursor, configured stage, source/tokenizer/model/dataset hashes, parent digest and archive index digest. Sum session tokens across a verified ancestry to obtain actual cumulative exposure; do not infer unique learned knowledge. No raw record IDs or weights are stored in Git. The private run logs retain failure/partial evidence, and active jobs remain in `runs.json`; failed jobs never fabricate archived receipts.
5. Do not launch the next part before the previous backup is verified and its metadata recorded. A failed archive may be retried only after examining the remote object state and with a fresh confirmed dispatch; the code never overwrites conflicting bytes. Nothing runs automatically on pushes or review events.

## Restore an archived part

The original Kaggle-output continuation remains supported. If it is no longer available, use archive operation `restore-private` with the source kernel ref and both independently pinned manifest and archive-index digests from the registry, plus a fresh transfer confirmation. It verifies every file before creating a **new private** Kaggle Dataset, not an inference release or a GPU job. The metadata report states creation was requested; check the actual dataset is finished and private in Kaggle before use.

In **Vishtuti verified Kaggle continuation**, keep the original `parent_kernel_ref`, `parent_manifest_sha256`, original approved corpus and identical data/optimizer/model settings. Supply the new `parent_restore_dataset_ref` and `parent_archive_index_sha256` from the restore receipt. The package mounts the checkpoint dataset separately from the corpus, verifies the archive-index digest and original Kaggle metadata, then the existing trainer verifies actual payload hashes, original implementation/config/tokenizer/optimizer identity and training cursor before any tensor deserialization. Continue at the saved cursor with additional successful steps or separately authorized immediate next stage; the new checkpoint is distinct. Never copy weights into a random fresh model as a fallback.

For a local restore using separate private credentials in the shell environment, set `R2_ACCOUNT_ID` to the same account ID and internal `R2_MODEL_BUCKET` to the value of `R2_BUCKET`, and AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY to the same bucket-scoped pair via secure environment configuration; never paste values into source or terminal history. Run:

```sh
python tools/checkpoint_store.py restore-local --owner <owner> --kernel-ref <owner/vishtuti-scratch-ID> \
  --manifest-sha <trusted-resume-sha256> --index-sha <trusted-index-sha256> --output /private/new-restore
```

Local output is flat for continuation with the existing --resume-from option. Offline tests verify fake-store round trips and tampering, not live R2 or Kaggle behavior. Until the first real connection, approved corpus and bounded GPU part complete, the registry remains empty and no trained model is claimed.

References: [R2 conditional operations](https://developers.cloudflare.com/r2/api/s3/conditional-operations/), [Kaggle kernel output](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [Kaggle datasets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md), [Kaggle GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage).
