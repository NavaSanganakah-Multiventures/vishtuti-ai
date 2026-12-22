---
name: vishtuti-checkpoint-auditor
description: Inspect local Vishtuti checkpoints and compare tokenizer, context, tensor shapes, lineage, and held-out model behavior; verify candidate migration without changing the original artifacts. Use for an artifact audit or model compatibility check, not automatic training.
---

# Vishtuti checkpoint auditor

Start with [artifact audit](../../../vishtuti-rules/ARTIFACT-AUDIT-2026-12-22.md)
and [workflow architecture](../../../docs/WORKFLOW-ARCHITECTURE.md).

- Identify the exact checkpoint revision and parent; hash relevant artifacts
  and record evidence scope. Report observed config, parameter count, tensor
  shapes/dtypes, vocabulary, special IDs, context and chat template. Do not
  infer context from a tokenizer's large sentinel or training format from a
  newer script.
- Test exact text roundtrip, original IDs, END/EOS, and unsupported input.
  Use the local [tokenizer migration tool](../../../tools/TOKENIZER-MIGRATION.md)
  for the audited checkpoint family; its default is dry-run. Expanded
  tokenizer IDs are incompatible with original 32k weights.
- For alignment, use the separate [embedding alignment tool](../../../tools/EMBEDDING-ALIGNMENT.md)
  only within the requested scope. Prefer verified in-memory dry-run. If
  explicit local write is authorized, use a fresh separate directory and
  preserve the original; check unchanged original tensors, rows and old-ID
  probe logits, record UNTRAINED status.
- A structurally compatible checkpoint is not necessarily accurate. Distinguish
  tokenizer roundtrip, old-logit compatibility, held-out behavioral score and
  actual usability. Record sample size, generation settings, incomplete/failed
  responses and unchanged comparison baselines. Never use unseen claims based
  on replay prompts or a few successful probes.

Report observed results, failures and tests not performed. Never silently
overwrite checkpoints or publish/promote an untrained or failed candidate;
do not start cloud training or upload from this audit.
