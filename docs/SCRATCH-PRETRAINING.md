# विष्टुति-प्रज्ञा: पूर्णतः नया आधार मॉडल (प्रायोगिक)

यह पुराने v1/v2/v6 checkpoints की fine-tuning या embedding migration नहीं है।
नई vocabulary और सभी model weights नये सिरे से initialize होते हैं।
उत्पादन checkpoint, पुराने नियम और सुरक्षित ऐतिहासिक artifacts अलग रहते हैं।

## Architecture: configured 200,000-token position capacity

`configs/scratch_profiles.json` शुरू से **200,000 positions** और fixed RoPE
theta 1,000,000 रखता है। Causal decoder में RMSNorm, SwiGLU, grouped-query
attention, tied token embedding/output projection और cyclic dilated local
attention हैं। Query blocks और phase groups छोटे रखे जाते हैं: हर layer में
position को केवल अपने dilation phase के वर्तमान और सीमित पिछले tokens मिलते
हैं। पूरी 200K × 200K attention mask कभी नहीं बनती।

PyTorch scaled dot product attention ([official API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html))
का उपयोग bounded rectangular masks पर है। GQA की K/V repetition केवल छोटे
blocks पर होती है। Backend math fallback भी संभव है; FlashAttention या
विशेष GPU kernel की उपलब्धता का अनुमान नहीं लगाया जाता। Activation
checkpointing और chunked next-token loss base training में पूर्ण
sequence × vocabulary logits रखने से बचाते हैं।

यह हमारा **प्रायोगिक** attention pattern है, कोई pretrained standard
Llama/Mistral checkpoint नहीं। Tied weights और config custom
`tools/scratch_model.py` से load करने होंगे; generic Transformers
`from_pretrained` compatibility या ready chat interface का दावा नहीं।

| Profile | Requested vocab upper bound | Parameter estimate | Theoretical maximum backward span |
|---|---:|---:|---:|
| smoke | 512 | 106,816 | 46 |
| starter | 32,000 | 100,092,672 | 264,699 |
| medium | 32,000 | 385,076,480 | 268,276 |
| large | 48,000 | 1,161,660,416 | 390,916 |

Max span is `1 + (window - 1) × sum(dilations)`. It is a graph-distance
bound, not proof of global attention, recall or 200K context usability.
Smoke is tiny for testing only and deliberately limited to 64 actual tokens.
Actual fresh vocabulary can be smaller than its requested bound on small corpora.

**Starter (~100M / 10 crore) is the owner-approved primary starting target.** Smoke is infrastructure-only. Medium and large profiles stay available for separately reviewed future experiments; their weights cannot be created by merely changing the starter config. The configured 200,000-position goal remains unchanged.

## Memory and progressive stages

The initial CPU-only smoke or explicit CUDA run uses FP32 parameters,
explicit AdamW (default) or PyTorch Adafactor, and optional FP16 autocast. Planning estimates count weights, gradients, optimizer
moments/transients, checkpointed hidden states, a conservative math-attention
layer, loss blocks and safety margin. This is **not measured VRAM**. For one
16 GiB device budget, example estimates from the configuration:

| Profile | 512 | 1,024 | 2,048 | 8,192 | 200,000 |
|---|---:|---:|---:|---:|---:|
| starter | 2.993 GiB | 3.121 | 3.354 | 4.753 | 48.426 |
| medium | 9.724 GiB | 9.961 | 10.399 | 13.029 | 95.115 |
| large | 27.973 GiB | 28.373 | 29.112 | 33.551 | 172.115 |

The table uses AdamW. In particular the large profile does **not** fit the assumed single-device
budget even at a short length. Distributed/sharded training, more efficient
kernels and actual resource measurements are future work, not implemented
here. The host-memory budget and source-file size are bounded too. Explicit [PyTorch Adafactor](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adafactor.html)
uses factored second moments and no first-moment accumulator; a conservative
single-matrix working-set estimate gives large 512 = 14.497 GiB without AMP
(17.201 GiB with estimated AMP cache), 1024 = 14.896 GiB, and 2048 = 15.635 GiB.
PyTorch Adafactor uses the supplied `--learning-rate` as a cap on its
relative step size, unlike AdamW's learning-rate semantics; this is not the
Transformers optimizer's `relative_step` API. The run records optimizer defaults
and LR semantics explicitly. These are **unverified planning estimates, not a claim that a T4 fits or trains
stably**. Actual free-device memory is checked before model allocation. If the
optimizer is unavailable, the runner fails rather than silently changing
optimizer/model. No resource estimate authorizes paid/cloud compute.

Configured curriculum: **512 → 1,024 → 2,048 → 4,096 → 8,192 → 16,384 →
32,768 → 65,536 → 131,072 → 200,000**. Initial new-weight runs are deliberately
limited to the first three stages. Longer stages require explicitly approved continuation preserving the same
model/optimizer/lineage across stages, with resource checks still enforced. Do not repeatedly
reinitialize a random model and call it progressive context training.
At each future continuation stage, evaluate prior short-context regression,
long-passage retrieval and causal validity with independently held-out text.
A configured maximum position or graph span alone is never a release claim.

## Corpus and new tokenizer

Only versioned **TEXT** pretraining records are accepted (no instruction
Q&A at this phase). Register three immutable split manifests with the
[training data ledger](../registry/README.md); supply only train and validation
JSONL. The test manifest is required for leakage audit but no test file is
opened. Source hash and each record ID, line, source/group/split are verified
from the same opened bytes before training.

A fresh BPE tokenizer is trained only from verified train text, with all 256
ByteLevel alphabet entries and explicit BOS/EOS/PAD/role special IDs (role
format reserved for later instruction phase). See the [official tokenizer
training reference](https://huggingface.co/docs/tokenizers/python/latest/tutorials/python/training_from_memory.html).
Every train/validation text must roundtrip exactly; reserved literals and
lossy input are refused. No prior tokenizer, weights or external model
downloads are used.

Documents get BOS/EOS once, then contiguous stage-sized chunks with one
context-token overlap. Each next-token target is supervised once; no silent
truncation or repetition. The logged record ID count is a successful
**segment presentation**, with exact token start/end and supervised count,
not a claim that an entire source document was learned.

## Local/Kaggle entrypoint (manual only)

Resource dry-run, no model allocation, no tokenizer training, no output:

```sh
python tools/train_scratch.py --profile starter --max-length 200000 --memory-budget-gib 16
python tools/train_scratch.py --profile starter --max-length 512 --optimizer adafactor --memory-budget-gib 16
```

For a manually approved initial starter experiment with local authorized inputs
(the runner refuses incompatible actual resources):

```sh
python tools/train_scratch.py --profile starter --max-length 512 --optimizer adafactor \
  --train-data /local/data/train/train.jsonl --train-manifest /local/data/train/manifest.json \
  --validation-data /local/data/validation/validation.jsonl --validation-manifest /local/data/validation/manifest.json \
  --test-manifest /local/data/test/manifest.json --memory-budget-gib 16 \
  --train --max-steps 100 --output /local/new-scratch-candidate \
  --code-commit <FULL_SOURCE_COMMIT> --device cuda
```

A tiny CPU fixture can use `--profile smoke --max-length 32 --max-steps 1 --device cpu`.
Real training requires an explicit flag, approved local TEXT data, known code
commit, a new directory, resource checks, and bounded steps no more than one
pass over segments. Substantial training runs on Kaggle only after manual
authorization and proper resource/data setup; this entrypoint itself does
not trigger Kaggle or upload to R2. The local loader is intentionally bounded
and not a billion-token distributed streaming loader.

Each successful optimizer step appends and fsyncs actual consumed record
segment events. Planned random initialization contains a real initial
tensor fingerprint/config hash/seed, not an invented base checkpoint.
The configured stage length is a cap, not a claim that all sequences reached it.
The run records the actual longest successful training segment and total supervised
tokens. Validation uses separate records and reports actual sampled segment/token
counts, longest observed segment and next-token loss; no test data is read. Outputs are local safetensors,
tokenizer/config/ledger artifacts and an explicit CANDIDATE_NOT_PRODUCTION
manifest. Only a final atomic completed-run record confirms full successful
training+validation+save+ledger verification; failed/partial output is not
a completed run. Low loss is not proof of learned knowledge or chat quality.

Offline tests: `python -m unittest discover -s tests -v`; tiny actual
PyTorch reference/causality/backward checks run when local CPU PyTorch is
available (skipped if unavailable). Base pretraining, later instruction
training and release evaluation are separate phases.


## Bounded-session continuation (explicit; no automatic repetition)

New runs produce `RESUME_CHECKPOINT.json` **after** the verified completed run.
It pins all candidate payload hashes, including model safetensors,
tokenizer/config, optimizer-state.pt, actual consumption log and run/validation
records. Keep the exact externally trusted SHA-256 printed as
`RESUME_MANIFEST_SHA256=...` independently of the mounted candidate. A
self-reported checksum from an untrusted replacement directory alone is
insufficient. Preserve the previous directory without edits.

To continue the same stage with additional successful optimizer steps, pass
the same corpus and manifests, profile, stage length, device, seed, CPU
threads, precision, optimizer and learning rate. Example add these flags to
the original command (fresh output and new run ID):

```sh
--resume-from /local/previous-candidate \
--resume-manifest-sha256 <TRUSTED_PARENT_MANIFEST_SHA256> \
--train --max-steps 100 --output /local/new-session-candidate --run-id next-session
```

The default dry-run verifies the parent manifest and every payload digest,
data manifests, settings and available same-stage cursor before model allocation.
Actual training loads only local safetensors and checksum-verified
`torch.load(..., weights_only=True)` optimizer/scaler/RNG state. The
reconstructed deterministic segment order must exactly match the prior
session log spans, and the same-stage run starts from the saved next cursor.
Requested steps are **additional**, not total; exceeding the remaining
segments is refused. Session consumption logs contain only new successful
step events; cumulative optimizer steps and parent-manifest digest preserve
chain lineage. No test corpus file is opened.

For a separately approved next curriculum stage, add `--resume-next-stage`
and the immediate next `--max-length`. This explicitly starts the verified
corpus order at cursor zero using the **same trained model and optimizer state**
with new chunk lengths; the replay policy is recorded rather than hidden.
Resource preflight still applies. It does not establish 200K quality or
authorize long/cloud/paid training. Smoke length advancement is only a fixture.

If a session is interrupted or fails before the final resume manifest, its
partial output is not a safe continuation checkpoint. Return to the most
recent previously verified bounded session and rerun the remaining slice
with that parent's externally trusted hash. Old candidates without optimizer
state and a resume manifest cannot be safely continued by this tool. Model,
tokenizer, implementation/profile hashes and ML library versions must match.
This initial continuation contract supports one local device, not cross-GPU
bit-exact determinism or distributed optimizer state.

The real CPU resume test compares two uninterrupted steps against one step
plus one resumed step: model tensor digest, exact ordered consumption events,
parent lineage and cumulative optimizer counters must agree. It also checks
explicit next-stage reprocessing and refusal of a tampered payload or
incorrect externally supplied manifest hash. See
`tests/test_scratch_resume.py`; CI runs the tiny fixture only when the
required local ML dependencies are present.
