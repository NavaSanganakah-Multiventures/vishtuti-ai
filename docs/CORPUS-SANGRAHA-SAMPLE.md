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

## Corpus v2 — बड़ा sample (2026-12-24)

Part33 generation test ने दिखाया कि bottleneck data scale है
(greedy loops, sampled output अर्थहीन; देखिए `GEN-TEST-PART33.md`)।
इसलिए उसी तीन shards से reservoir sampling (seed 42, पूरे shard
पर) के साथ बड़ा sample बनाया गया — builder में `--reservoir` mode:

- प्रति भाषा 3600 docs (कुल **10800**): hin 7,750,181 chars,
  san 13,194,093 chars, eng 9,587,878 chars (~30.5M अक्षर, 64 MB JSONL)
- Splits: train **8599** (53,538,392 bytes — 64 MiB cap के अंदर),
  validation 1114, test 1087 (audit-only)
- Source JSONL SHA-256:
  `83e015d5a7f2bb6c1c6d552910c92151361ea063a8ea17cf29e1fb67d5690940`
- Corpus ZIP SHA-256:
  `97abf1d3056555e095f0909c0fc9e63c31ab91d0b61c9cb755853b07a660ab84`
- Bundle SHA-256:
  `0e01053eab2cfc8bffafb94b7fde23335e5c1d99d41548a7a028878ea6b5a705`
- Dataset: `nasven/vishtuti-scratch-corpus-v2` version 1 **ready**
  (private, सीधे `kaggle datasets create` से; server manifests से
  bundle hash पुनः verify — match ✅)
- स्थिति: **prepared_not_trained** — v2 नई lineage है; v1 candidate
  से resume नहीं होगा (tokenizer/corpus अलग)।

## Corpus v3 — expanded sample (2026-12-27)

Streaming trainer (PR #27) के बाद caps बढ़ाए गए
(source ≤512 MiB, split ≤256 MiB; host multiplier 64→8)। उसी तीन
shards से reservoir sampling (seed 42, प्रति shard 80,000 rows)
के साथ बड़ा sample:

- प्रति भाषा **13,000 docs** (कुल **39,000**): hin 27,236,526 chars,
  san 49,889,038 chars, eng 33,189,720 chars (~110M अक्षर, 233 MB JSONL)
- Splits: train **31,242** (196,327,877 bytes),
  validation 3942, test 3816 (audit-only)
- Source SHA-256:
  `35aef965b02231829876b1a03a20f165135285c3cfdf8cb49032918337e63ad6`
- Corpus ZIP SHA-256:
  `17658533649b50799895e526c83675b8c684e8ff59c7f1aa01495e020e397277`
- Bundle SHA-256:
  `6f77591dfbba3d8872c87fb297e7a125f0fd527a829e3ce4fd95bfcc658ba374`
- Dataset: `nasven/vishtuti-scratch-corpus-v3` version 1 **ready**
  (private; server manifests से bundle पुनः verify — match ✅)
- स्थिति: **prepared_not_trained** — v3 नई lineage है (नया tokenizer
  इसी corpus के train split से बनेगा); v2 candidate से resume नहीं होगा।

## उसके बाद (अलग approval के साथ)

Training submit अलग explicit confirmation से ही होगा
(`kaggle/scratch/README.md` का plan → stage → submit क्रम;
dataset ref + bundle hash ऊपर दिए हैं)।
