# विष्टुति AI — नया scratch मॉडल, 200,000-token लक्ष्य

यह **अलग model lineage** है। v1.x–v6.x और v2.1 aligned UNTRAINED candidate सुरक्षित रहें; नया scratch model उनसे weights copy, layer duplication या fine-tuning करके आरम्भ नहीं होगा। नई initialization, नई lossless multilingual tokenizer और exact corpus/run ledger के साथ नियंत्रित pretraining करें। 200,000 का अर्थ ठीक दो लाख tokens है, 200,000 शब्द नहीं।

## Architecture + context
- Target positional context **200,000** from model configuration; no silent context changes between checkpoints.
- Actual training lengths use explicit resource-gated curriculum. Start 512/1024/2048 as resources permit, then 4K, 8K, 16K, 32K, 64K, 128K stage (131072), finally 200000. Each stage requires valid checkpoint lineage and long-context retrieval/regression evidence; adding a config value or theoretical receptive field does not establish quality.
- Standard causal decoder, tested attention implementation, RoPE and GQA. Large profile is a target, not a claim it fits a single Kaggle T4. A naïve 200,000×200,000 FP16 attention score matrix alone is ~80 GB per head, before activations/weights; use bounded/sparse or efficient supported attention and resource estimates. Fail conservatively before CUDA OOM. Do not sum separate T4 VRAM as one device unless validated distributed/sharding code exists.
- Do not publish 200K capability unless retrieval, generation, correctness, context and memory tests at 200K actually complete. Existing 1024-position weights are not evidence for this lineage.
- Large ~1.16B is the primary target; a smaller smoke/starter run does not silently replace it. FP32 AdamW static optimizer memory is too high for one T4 at this scale; explicitly select memory-efficient factored Adafactor where the verified PyTorch version supports it, and require actual preflight/free memory. Do not infer long-stage fit from a 512-token estimate.
- Different profiles are different random-init experiments, not artificial layer copying. Select the largest defensibly trainable profile within verified compute, data and memory; never decrease the declared target context just to report success.

## Tokenization/data
- **Hindi, English and Sanskrit are mandatory first-class languages** for the same scratch lineage. Follow [the three-language corpus and release requirements](SCRATCH-DATA-SOURCES.md#three-core-languages-owner-requirement) for per-language corpus coverage, frozen-tokenizer efficiency, actual token exposure and independent evaluation. Sanskrit and Hindi must not be conflated by script. Production training and release require documented per-language gates; pilot smoke tests alone cannot satisfy them.
- Train fresh ByteLevel BPE using complete 256 byte alphabet, known special ID definitions, round-trip tests of Devanagari, English, Sanskrit, code punctuation and whitespace; no silent deletion or padding/truncation. Tokenizer is frozen and hash-pinned for a model lineage.
- Approved source/licence metadata, exact/near duplicate controls and separate train/validation/test manifests; text-corpus pretraining first, instruction/Q&A stages later. Foundational 960 arithmetic seed is useful for later instruction/evaluation, not a sufficient pretraining corpus. Log actual presented train records, not just planned manifest membership.
- Current in-memory runner and corpus staging limit each training/validation TEXT partition to 64 MiB. This is a development constraint, not sufficient for full-scale large-model pretraining; a reviewed streaming/sharded loader, larger approved corpus and evaluation are required before scale.
- No inference from a model's output that it definitely saw a source. Uncertain historical training-data details remain unknown. Follow constitution and model/data card rules.

## GitHub and Kaggle
- GitHub Actions manages offline CI, reviewed source bundles, resource preflight, explicit Kaggle job staging/submission, status and collection; **never** launches training on ordinary pushes, PRs or scheduled status checks. One manually confirmed submission consumes Kaggle quota. Do not leave overlapping jobs, retry an uncertain push automatically, enable paid cloud, or publish weights automatically.
- Kaggle kernels private, internet disabled, source packaged from verified main commit. No repository credentials embedded. Mounted approved dataset must match three-manifest bundle digest; trainer must verify exact source hashes independently.
- Kaggle API token is an environment secret, not a source file or notebook parameter. Review security and actual quota before training. GitHub Actions jobs do not claim to be the Kaggle GPU execution.
- Training artifacts stay candidate-only until independently tested, reviewed, and explicitly promoted. No auto R2 writes.
- Resume stages must pin previous scratch checkpoint/tokenizer/config/corpus/optimizer lineage. Use the approved continuation workflow only after a completed, checksummed scratch session, exact parent manifest digest, same source/tokenizer/config/optimizer and explicit additional-step budget. A next-stage change is an explicit reviewed reprocessing policy, not silent repetition or reinitialization. See [operations](../kaggle/scratch/README.md). Old incomplete sessions without a resume manifest cannot continue. No training stage bypasses the actual memory gate.

## Primary references
- [Kaggle CLI kernels](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) and [kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
- [Kaggle notebook/GPU guide](https://www.kaggle.com/docs/efficient-gpu-usage).
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention), [Transformers RoPE utilities](https://huggingface.co/docs/transformers/en/internal/rope_utils).
- [Llama 3 technical report](https://arxiv.org/abs/2407.21783), [OLMo open training artifacts](https://allenai.org/olmo2). These demonstrate the distinction between pretraining, long-context extension and post-training.
