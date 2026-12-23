# Model Audit — सभी trained models की decode जाँच

तारीख़: 2026-12-23 · जाँच: config.json, tokenizer.json (vocab/merges),
generation_config, safetensors header + embed stats, असली BPE encode test।
स्रोत: R2 public zips (सभी 200 OK, sizes HEAD से match)।

## एक नज़र में तुलना

| Model | Zip | Weights | Params | Layers/Hidden | Vocab | MaxPos | Dtype |
|---|---|---|---|---|---|---|---|
| v1.0-base | 462 MB | 498.7 MB | 124.67M | 12 / 768 | 32000 | 1024 | F32 |
| v1.1-trilingual | 197 MB | 249.3 MB | 124.67M | 12 / 768 | 32000 | 1024 | BF16 |
| v1.2-master | 197 MB | 249.3 MB | 124.67M | 12 / 768 | 32000 | 1024 | BF16 |
| v2.1-pure | 417 MB | 498.7 MB | 124.67M | 12 / 768 | 32000 | 1024 | F32 |
| v6.1-pure | 417 MB | 498.7 MB | 124.67M | 12 / 768 | 32000 | 1024 | F32 |

- **Architecture पाँचों में एक समान** (Llama, 12 layers, 12 heads, 4 KV heads,
  intermediate 2048, rope_theta 10000). कोई layer-copy नहीं मिली —
  architecture health ठीक है।
- **Tokenizer vocab + merges पाँचों में byte-identical** (CRC/size अंतर
  सिर्फ़ decoder field आदि metadata का है)। यानी tokenizer कभी बदला ही नहीं।
- Weights के CRC सब अलग — कोई exact copy नहीं; lineage असली है
  (v1.1 embed stats = v1.2 = v2.1, यानी embeddings lineage में लगभग स्थिर)।
- v1.0 के tokenizer.json में **ByteLevel decoder ग़ायब** है (बाक़ियों में है) —
  इसीलिए training scripts में `tokenizer.backend_tokenizer.decoder = ByteLevel()`
  वाली line ज़रूरी थी। बाक़ी models में वह workaround अब भी harmless है।

## ⚠️ TOKENIZER PROBLEM — हाँ, है (सबसे बड़ा निष्कर्ष)

Tokenizer *टूटा हुआ* नहीं है, लेकिन **Hindi के लिए बना ही नहीं**:

- BPE vocab शब्दशः English/code पर trained है (पहले merges: `Ġt`, `Ġa`, `he`…).
- Vocab में Devanagari अक्षर वाले पूरे tokens सिर्फ़ **14** हैं
  (जैसे ` क`, `र`, `त`) — बाक़ी सब byte-fragments हैं।
- **Fertility test** (असली BPE encode, roundtrip perfect):
  - Hindi वाक्य: 89 chars → 101 tokens (**0.88 char/token**)
  - English वाक्य: 69 chars → 16 tokens (**4.31 char/token**)
  - `विदुर` = 5 chars → 8 tokens · `राजगढ़` = 6 → 10 · `विष्टुति` = 8 → 12 · `है` = 2 → 4
- मतलब Hindi text, English के मुक़ाबले **~5 गुना ज़्यादा tokens** खाता है।
  1024 positions में ≈ 900 Hindi अक्षर ही आते हैं (3-4 वाक्य)।
  Model को हर Hindi शब्द byte-टुकड़ों से जोड़कर पहचानना पड़ता है —
  124M model + कम training data में यह repetition-loops की
  एक बड़ी वजह है।

> नोट: पहली जाँच में audit script के GPT-2 byte-map में बग था
> (range ग़लत), इसलिए "Hindi encode ही नहीं होती" जैसा ग़लत नतीजा आया था।
> Correct mapping से दोबारा जाँच में roundtrip_ok=True आया — ऊपर के
> नंबर्स corrected जाँच के हैं।

## अन्य छोटी समस्याएँ

- `chat_template` किसी model में नहीं है (हमारे prompt manually बनते हैं — ठीक है)।
- `bos_token_id = eos_token_id = 0` (एक ही token दोनों काम करता है) — generation stop अस्पष्ट।
- Config में `max_position_embeddings: 1024`, लेकिन training script 2048 पर
  train करती है — 1024 के आगे के positions कभी properly train नहीं हुए।
- `use_cache: False` config में (generation_config में True है) — minor।
- `model_max_length` tokenizer_config में absurdly बड़ी संख्या — cosmetic।

## "नए सिरे से train करना होगा क्या?" — नहीं, लेकिन रास्ता बदलना होगा

1. **Scratch pretrain दोबारा करना समाधान नहीं** — वही tokenizer,
   वही कम data दोबारा मिलेगा। 124M model को scratch से सही
   train करना hardware/data दोनों से बहुत बड़ा काम है।
2. **असली fix: tokenizer पहले।** Hindi/संस्कृत corpus पर नया BPE
   tokenizer (32k, लक्ष्य Hindi fertility ≥ 2.5 char/token) बनाकर
   embeddings resize/re-train करने होंगे, फिर layers को उस नए
   tokenizer पर काफ़ी मात्रा में स्वच्छ curated data से train करना होगा।
   यह एक नया lineage (v3-नया) होगा, scratch pretrain नहीं।
3. **सबसे तेज़ रास्ता (विकल्प):** मज़बूत Hindi tokenizer वाले
   open base (Qwen2.5 / Sarvam — हमारी TRAINING-RULES में भी दर्ज)
   पर identity + ज्ञान की fine-tuning। गुणवत्ता तुरंत आएगी,
   पर "scratch से बना" दावा नहीं रहेगा — यह निर्णय आपका है।
4. मौजूदा tokenizer पर और training वही byte-fragment समस्या
   दोहराएगी — v6.0/v6.1 के नतीजे इसका प्रमाण हैं (2/8 और 0/8)।
