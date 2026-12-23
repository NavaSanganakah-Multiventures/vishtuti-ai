# Sangraha sample corpus — preparation record (2026-12-23)

पहला real corpus sample scratch lineage के लिए तैयार किया गया।
**स्थिति: prepared, not trained, not uploaded.** Raw text ZIP repo में नहीं है।

## Source (operator-reviewed candidate)

- Dataset: `ai4bharat/sangraha`, config **verified**, revision
  `8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8`
- License (dataset card): **CC-BY-4.0**। अंतर्निहित per-source अधिकार
  भिन्न हो सकते हैं; आंतरिक training उपयोग operator-declared है,
  redistribution से पहले attribution व per-source समीक्षा ज़रूरी।
- Shards उपयोग (सबसे छोटे एक-एक प्रति भाषा):
  `verified/hin/data-31.parquet`, `verified/san/data-8.parquet`,
  `verified/eng/data-1.parquet` — features: `doc_id, type, text`।
- Builder: `tools/build_sangraha_sample.py` (DuckDB CLI से स्थानीय parquet पढ़ता है)।

## Filtering व selection

- SQL pool: length 300–30000 chars, प्रति भाषा 40,000 rows तक
- Reject: reserved special-token spellings, replacement/control chars,
  alpha-ratio < 0.30, script-dominance fail
  (hin/san: Devanagari ≥40% letters; eng: ASCII ≥80% letters),
  exact duplicate (NFC-normalized), common-prefix (240 chars) duplicate
- Selection: filtered pool पर deterministic evenly-stride, 1200 docs/भाषा
- `group_id` = Sangraha `doc_id`; `source_ref` =
  `ai4bharat-sangraha-verified-<lang>-8b813c3`

परिणाम (per भाषा): hin fetched 40000 → pool 39131 → selected 1200
(2,480,671 chars); san 40000 → 39746 → 1200 (4,633,032 chars);
eng 40000 → 39545 → 1200 (3,137,159 chars)। कुल **3600 rows**।

## Prepared archive (local, private)

`tools/prepare_text_corpus.py` से group-wise SHA-256 80/10/10 splits:

| Split | Records | Partition bytes |
|---|---|---|
| train | 2864 | 18,349,846 |
| validation | 385 | 2,343,434 |
| test (audit-only, text archive में नहीं) | 351 | 1,956,350 |

- Source JSONL SHA-256:
  `67896e6757adb615f6b8d1507a027aae2dde1c59b9bb029f72ec6fc60d6f7fec`
- Corpus ZIP SHA-256:
  `f322ee99892a5621f557f813208b2faf43b25603830557d30df97feaf6f31db3`
- Manifest bundle SHA-256:
  `49be8fa09b9ccbbbc044119c398ec6f80b116cd63a82ee26fe28e8c26abbc49e`
- ZIP entries ठीक पाँच: `train/train.jsonl`, `train/manifest.json`,
  `validation/validation.jsonl`, `validation/manifest.json`, `test/manifest.json`
- `tools/data_ledger.py audit` तीनों manifests पर pass।

## सीमाएँ (छिपाई नहीं गईं)

- एक shard प्रति भाषा: shard-क्रम का selection bias संभव है।
- Dedup exact + prefix-आधारित है; semantic near-duplicate जाँच नहीं हुई।
- Script-dominance heuristic है; मानव-स्तरीय quality review नहीं हुई।
- यह sample ~10.25M अक्षरों का है — tokenizer व starter training की
  शुरुआत के लिए, 1.16B-scale pretraining के लिए पर्याप्त नहीं।

## अगला चरण — dataset बन गया (2026-12-23)

R2 route के बजाय उसी `stage_zip` validated folder से सीधे
`kaggle datasets create` किया गया (private dataset):

- Ref: `nasven/vishtuti-scratch-corpus-v1`, version **1, ready**
- Server से manifests दोबारा download करके bundle hash पुनः गणना की:
  `49be8fa09b9ccbbbc044119c398ec6f80b116cd63a82ee26fe28e8c26abbc49e` ✅ match
- Flat layout: `train.jsonl`, `train-manifest.json`,
  `validation.jsonl`, `validation-manifest.json`, `test-manifest.json`
  (raw test text dataset में नहीं है)

## उसके बाद (अलग approval के साथ)

Training submit अलग explicit confirmation से ही होगा
(`kaggle/scratch/README.md` का plan → stage → submit क्रम;
dataset ref + bundle hash ऊपर दिए हैं)।
