# Scratch corpus approval and data recipe

No inherited weights, unlicensed/private conversations, or automatic corpus ingestion. A source being open to download does not by itself grant all training/redistribution rights. Review the precise dataset version and upstream source permissions, register attributable authors/source URL/edition/license, checksum and selected language. Store raw/processed corpus privately on approved storage, with GitHub ledger metadata only.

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
