# Scratch corpus approval and data recipe

No inherited weights, unlicensed/private conversations, or automatic corpus ingestion. A source being open to download does not by itself grant all training/redistribution rights. Review the precise dataset version and upstream source permissions, register attributable authors/source URL/edition/license, checksum and selected language. Store raw/processed corpus privately on approved storage, with GitHub ledger metadata only.

## Three core languages (owner requirement)

Hindi (hi), English (en), and Sanskrit (sa) are all first-class languages for the same scratch model, from tokenizer development and base pretraining through instruction tuning and release evaluation. Sanskrit is not a subset of Hindi simply because both use Devanagari. No language may be omitted or treated as a translation-only add-on.

| Language | Corpus and held-out capabilities |
|---|---|
| Hindi | Native contemporary/formal prose, grammar, reasoning, mathematics and instruction/dialogue. |
| English | Native general prose, technical/scientific material, reasoning, mathematics and instruction/dialogue. |
| Sanskrit | Independently verified classical and modern Sanskrit prose/verse, व्याकरण (including संधि, समास, विभक्ति and धातु), correct edition/source references, comprehension and generation. Preserve meaningful vowel marks and Vedic accents where present; keep Vedic and classical source categories distinct. |

- Assign reviewed language labels to source/document groups; use a separate mixed-language category when warranted. Script alone must not determine Hindi versus Sanskrit. Record native, translated and mixed text separately; translated or parallel variants of one source belong to the same leakage group.
- Before accepting a production-scale corpus, report approved document counts, UTF-8 byte counts and actual tokenizer token counts separately by language and split. Require nonempty, meaningful train/validation/test coverage for each language; a few examples are not enough. Set and review language sampling targets based on available licensed data, tokenization quality and independent learning results. Do not assume equal record counts imply equal token exposure. Log any deliberate resampling.
- One frozen lossless tokenizer must preserve all three languages. Test exact roundtrips, punctuation, combining marks, Sanskrit accents, whitespace, and mixed-script input. Report token efficiency per language (tokens per Unicode character and per word on a fixed independent sample) and investigate excessive fragmentation before freezing the vocabulary.
- Maintain separate held-out language-specific evaluation suites with native questions, grammar, reasoning and response-language adherence, as well as Hindi↔English, Sanskrit↔Hindi and Sanskrit↔English translation/comprehension. Include code and mixed-language requests where appropriate. Use independently reviewed reference answers for all three languages and each translation direction, not unverified generated text as ground truth; for Sanskrit, include a reviewer competent in the relevant classical/Vedic source or grammar.
- Publish separate language scores, worst-language scores and multilingual/long-context regression results. A high aggregate score cannot compensate for a missing language or a failed per-language release gate. Decide and record quantitative thresholds before evaluating release candidates. Never label a checkpoint trilingual or 200K-capable without measured evidence.
### Blocking gates and ownership

The **data/evaluation maintainer** prepares a versioned, owner-reviewed language acceptance report and threshold manifest before a production-scale run. It must pin source, tokenizer and suite hashes, define numerical minimum document/group and token counts for each of hi/en/sa in each of train/validation/test, actual training token exposure targets, held-out suite size (number of independently reviewed items) and per-language/per-direction score floors. Zero or absent counts, missing thresholds, missing suites, unreviewed references, or any language missing from any split are automatic failures; the absolute minima must be positive and justified for the run's scale, not guessed from document counts. The pipeline must block production training when pretraining corpus/tokenizer gates fail or the report is missing, and block promotion when observed exposure or independent evaluation is below the frozen thresholds. A maintainer must review the report before either transition; thresholds cannot be relaxed after seeing candidate results without a new version and new held-out evaluation. Pilot-only jobs remain clearly labelled and cannot satisfy these gates.

- These are corpus/release requirements; the existing tiny smoke fixtures and bounded pilot loader test infrastructure only. They do not establish multilingual data coverage, quality, or automated enforcement of these production gates. Implement and test the language manifest/reporting and evaluation gates before a production-scale run.

## Candidate public data sources to evaluate (not pre-approved or downloaded)

| Candidate | Role | Documented license / caution |
|---|---|---|
| [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha/blob/main/README.md) | Candidate verified Hindi/Sanskrit/English text subsets | Dataset card states CC BY 4.0; check exact revision, underlying source permissions, attribution and OCR correctness; filter mixed-language/noisy material. |
| [AI4Bharat IndicCorpV2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) | Alternative Hindi/Indic broad text | README states CC0 release intention; verify the exact asset/license and upstream rights before admitting it. |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Candidate broad multilingual web-language data | Dataset card ODC-By 1.0; database attribution licence is not blanket clearance for every original web page. Perform privacy and legal/source review. |
| Owner-authored/licensed Sanskrit and Hindi grammar, approved original classical editions | Core Sanskrit/शास्त्र text and separate knowledge retrieval index | Record exact edition/source/translation rights, page/chapter/shloka. Classical original and modern commentary/edition may have different rights. |
| Repository deterministic arithmetic seed | Later instruction tuning and diagnostic evaluation | Owner-generated, exact arithmetic, 720 train/120 val/120 test. Not an adequate base pretraining corpus; not trained yet. |

Do not ingest a source simply because it appears here. Begin with small vetted samples to test corpus and tokenizer, then expand approved versions. For a large scratch model one needs very substantial and diverse token volume, not a few hundred Q&A; determine actual token counts, language balance, storage/compute budget and model loss baselines before scaling. Do not fabricate a corpus size or promise training on a 1.16B model from limited free GPU quota.

## Data preparation gates

1. Collect original text, approved rights/attribution, document identities; separate OCR errors from original evidence. Preserve code punctuation and Devanagari/Sanskrit distinctions.
2. Filter garbled or low-quality text, sensitive personal data, credentials and unlicensed files; record accepted/rejected counts. Run exact hash dedup and near-duplicate detection; use document/group rather than row-only split. Audit overlapping content with validation and final test.
3. Produce text JSONL train/validation and audit-only test manifests using the ledger, hash exact raw bytes. Never mix evaluation data into training. Train fresh ByteLevel BPE only on the training text, preserve all byte mappings, record tokenizer digest and held-out roundtrip; no tokenizer change mid-lineage without a new verified migration.
4. Assign staged training sequence lengths and document packing; training and evaluation use approved same tokenizer/checkpoint and precise run identity. Keep language/document type/long-document distributions; actual 200K support requires long-document retrieval/quality tests.
5. Instruction fine-tuning, tool use, RAG, uncertainty calibration and independent quality/safety/regression testing occur after the base training. Stop if actual data/compute/evaluation evidence is missing. Treat intentionally repeated rehearsal as explicitly logged, not duplicate corpus ingestion.
