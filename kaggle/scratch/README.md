# Scratch training orchestration on GitHub Actions + Kaggle

The public Git repository holds code, small manifests/rules, reproducible tests and run metadata; do not include raw private corpora, tokens or model ZIPs in Git or Actions artifacts.

## One-time owner setup

1. In [Kaggle Settings → API](https://www.kaggle.com/settings/api), generate a new API token (revoke older exposed credentials, if applicable). Do not send the token by chat.
2. In this repository Settings → Environments create `kaggle-control`, restrict deployments to protected/reviewed `main`, then add its secret `KAGGLE_API_TOKEN`. Optionally set repository variable `KAGGLE_OWNER` to your Kaggle username (existing project default `navasanganakah`).
3. Upload a private, authorized, sufficiently varied **pretraining text** corpus to a Kaggle Dataset through its owner-approved workflow. Its layout must be:
   - `train/train.jsonl` and `train/manifest.json`
   - `validation/validation.jsonl` and `validation/manifest.json`
   - `test/manifest.json` (audit-only metadata; never training source)
   Manifests are from `tools/data_ledger.py`. Only use data with appropriate source rights. The dataset slug and manifest hash are workflow inputs visible to users able to view runs; do not put private identifiers or secrets in a public repository.
4. Compute the exact manifest-bundle SHA-256 locally from that layout:
   `python tools/manage_kaggle_scratch.py bundle-hash --dataset-root /path/to/dataset`.
   Verify Kaggle dataset access, quota and GPU availability; workflow will fail if the actual mounted manifests differ or trainer source-data checks fail.

## Operations under Actions → Vishtuti scratch Kaggle control

- **plan** (default, starter ~100M profile, Adafactor, 512 actual tokens): no token, no GPU, no network to Kaggle. Preflight selected profile + actual training length and build downloadable source package from reviewed commit.
- **stage**: publish a private **dry-run** kernel via `kaggle kernels push --no-run`. GitHub carries no data or weights. No training requested.
- **submit**: only with dataset reference+manifest-bundle SHA, optimizer step limit and explicit confirmation. Bounded per-run timeout (repository variable `KAGGLE_TIMEOUT_SECONDS`, default 3600); fresh manual dispatch, no automated retry or training in scheduled/PR workflows. Starter (~100M) is the owner-approved initial target; medium/large are explicit future experiments. Factored Adafactor may reduce optimizer memory but actual free-device check can refuse the run. It packages source as exact hash-checked bytes and launches a private Kaggle kernel on one available T4 budget, with Kaggle Internet off and no runtime repo token. Model runner checks actual GPU and context limits. Inspect the resulting kernel ref and quota. GitHub concurrency serializes management requests, **not** already running remote Kaggle jobs; check no prior run is active before submitting.
- **status**: checked owner/scratch-kernel ref.
- **collect**: collect only the tiny request/status JSON files in a workflow artifact; verify source commit/kernel ref. No automatic model downloads/uploads. Candidate weights and training logs remain in private Kaggle working output; inspect/download them privately and register validated output digests.
- Schedule: monitor every six hours only for explicitly registered active refs in `kaggle/scratch/runs.json` (empty initially). Add/remove references via reviewed PR when a run begins/ends. Status never starts training. Schedules can be delayed; cancel a job or check quota on Kaggle itself if needed.

Workflow artifacts have bounded retention. Keep durable versioned metadata in the registry and private dataset/model storage. A successful submission does not mean training or evaluation passed. A successful candidate is not production-approved. Kaggle access and actual remote GPU execution still require the owner-configured token and one authorized run; this repo setup does not claim a live run.

See [official CLI auth documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md), [kernels commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [GitHub Actions concurrency](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency) and [artifacts](https://docs.github.com/en/actions/concepts/workflows-and-actions/workflow-artifacts).

## Continue a completed candidate (not another random initialization)

Use **Vishtuti verified Kaggle continuation** in Actions after the previous private notebook finished successfully. Collect its status through the original workflow. The verified status report includes the expected `resume_checkpoint_manifest_sha256` for new-format candidates; the resume trainer checks actual bytes again, including weights, optimizer/RNG, tokenizer, config, dataset identity and cursor. Older checkpoints lacking the complete resume manifest/state cannot be resumed by this workflow.

- Set `parent_kernel_ref` to your own completed `owner/vishtuti-scratch-<run-id>`, `parent_manifest_sha256` to that approved SHA, and supply the same corpus reference and manifest digest.
- Set strict JSON `resume_settings`, for example:

```json
{"profile":"starter","max_length":512,"max_steps":10,"memory_budget_gib":15,"timeout_seconds":3600,"optimizer":"adafactor","resume_next_stage":false}
```

The optimizer, profile and stage must match the previous run. `max_steps` is **additional** successful optimizer steps (1–1000). To progress to the immediately following curriculum stage, explicitly set `resume_next_stage` true and `max_length` to that next stage. Review the actual available sequence lengths, compute budget and stage policy before doing so. Never claim that a configured 200000-position limit is proven long-context learning.

Start with **plan** (offline estimate, no token or GPU), then optionally **stage** (private and no-run). Only a fresh **submit** with explicit confirmation may consume GPU quota. It attaches the owner-controlled parent notebook output via the documented Kaggle `kernel_sources` property, attaches the same corpus, checks expected mount location and prior request/status identity, pins the actual resume manifest SHA, and passes explicit resume flags. It fails closed rather than silently restarting, uses a new kernel/run/output, and keeps Internet off and weights private. The original status/collect and approved monitoring operations also work on the new kernel. A mount layout or unavailable/incomplete notebook can refuse the run; this orchestration does not prove remote Kaggle access. Neither workflow automatically submits another job or promotes a model.

Official [Kaggle notebook outputs](https://www.kaggle.com/docs/notebooks) and [kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).

## Durable checkpoint backup and restore

Use the [private R2 checkpoint archive and registry](CHECKPOINT-ARCHIVE.md) after every successful bounded part. The original status/collect workflow only retrieves metadata; archive transfer is a separate explicitly confirmed operation. A restored private checkpoint dataset can be mounted by the continuation workflow without requiring the original Kaggle output. No automatic training, transfer, publication or model promotion is enabled.
