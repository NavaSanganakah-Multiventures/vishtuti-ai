---
name: vishtuti-review-gate
description: Review Vishtuti pull requests, training/data changes and candidate release evidence using actual tests, source provenance and current AI-review feedback. Use when preparing or accepting changes; not for unrestricted merge or deployment.
---

# Vishtuti review gate

Read [workflow architecture](../../../docs/WORKFLOW-ARCHITECTURE.md),
[master checklist](../../../vishtuti-rules/MASTER-CHECKLIST.md) and the relevant
source-specific rules.

1. Scope the changed source, data, manifests, tests and dependency paths.
   Check model lineage and any claims against actual evidence; a successful
   offline unit test is not a trained model or answer-quality score.
2. Run the repository's offline regression entrypoint:
   `python -m unittest discover -s tests -v`. For data changes, include
   deterministic generation, duplicate/split/provenance checks. For model
   tooling, include real supported artifact dry-run when available and report
   exactly what was not executed.
3. Check CI results on the PR's actual latest commit and inspect current review
   findings. Independently verify reviewer claims before code changes;
   add a regression for genuine bugs. Recheck after fixing. A queued/skipped
   optional bot is not a successful review.
4. Before merging, ensure authorized scope, expected head, mergeability,
   genuine findings addressed and meaningful current AI review + relevant
   actual CI green. Recheck main after merge. Never merge unverified fixes or
   use fabricated test outputs; explicitly disclose uncertainty.
5. For a release request, require matching immutable dataset/run/checkpoint
   manifests, independent evaluation, actual quality evidence and explicit
   release authorization. A candidate marked UNTRAINED is not deployable.

Keep credentials, private data and raw sensitive logs out of commits. Repo
skills do not independently confer permission to publish, incur spend, run
cloud training, or make unrelated changes.
