---
name: vishtuti-data-curator
description: Curate Vishtuti training or evaluation datasets, record source and revision provenance, prevent repeated examples and split leakage, and report accepted and rejected records. Use when adding or revising corpus data; not for training or release.
---

# Vishtuti data curator

Read [workflow architecture](../../../docs/WORKFLOW-ARCHITECTURE.md) and
[training rules](../../../vishtuti-rules/TRAINING-RULES.md).

1. Establish source identity, edition/page or stable URL, date, rights/license,
   and original content hash. Do not fabricate a textual citation or assume
   permission to train from public availability. Distinguish original text,
   translation, commentary and generated examples.
2. Preserve raw content. Define versioned normalization for fingerprints;
   preserve meaningful Unicode and code whitespace. Check immutable prior
   manifests/ledger (when implemented) for raw hash, normalized content hash,
   normalized question and source groups. Separate exact duplicate,
   near-duplicate, revised/contradictory and genuinely new records. Review
   near matches rather than deleting automatically.
3. Validate source answers against the indicated source. If evidence is
   inadequate, quarantine and record why; do not turn teacher-generated
   paraphrases into primary-source claims. Preserve a revision trail.
4. Freeze a dataset manifest and disjoint train/validation/test groups before
   training. Do not allow a normalized question or shared source passage to
   cross split boundaries. Deliberate replay must be labeled and approved;
   it never counts as unseen evaluation.
5. Verify the chosen tokenizer preserves full prompt/answer text and actual
   context constraints. Record counts and reasons for duplicates, invalid,
   lossy or overlong records. Never silently truncate the answer.

Deliver source/version identifiers, hashes, split counts, duplicates and
rejections, tests, limits and unresolved evidence. Record exposure only when
a verified run consumes the frozen manifest; exposure is not proof of learning.
Do not start paid training, upload private data, or install external tools
without the appropriate authorization.
