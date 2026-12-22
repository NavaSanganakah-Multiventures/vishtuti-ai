# विष्टुति-प्रज्ञा: artifact जाँच (22 दिसम्बर 2026)

यह जाँच पाँच उपलब्ध ZIPs के model configuration, safetensors metadata
और tokenizer assets पर आधारित है:

- `vishtuti-v1.0-base`
- `vishtuti-v1.1-trilingual`
- `vishtuti-v1.2-master`
- `vishtuti-v2.1-pure`
- `vishtuti-v6.1-pure`

## सत्यापित संरचना

| मान | पाँचों ZIPs |
|---|---|
| Parameters (tensor shape गणना) | 124,668,672 |
| Layers | 12 |
| Configured context | 1,024 tokens |
| BPE vocab | 32,000 |
| BPE vocab/merges | पाँचों में समान |
| Special IDs | EOS 0, PAD 1, USER 2, ASSISTANT 3 |
| Saved chat template | उपलब्ध नहीं |

`tokenizer.model_max_length` में बहुत बड़ा sentinel है; इसे वास्तविक
context क्षमता न मानें। Serialized backend tokenizer truncation limits क्रमशः
v1.0 = 1024, v1.1 = 1024, v1.2 = 896, v2.1 = 512, v6.1 = 2048 हैं।
अर्थात पुराने tokenizer की सीमा वास्तविक 1024 context से कम या अधिक भी हो सकती है।
नए candidate में implicit truncation बंद करके सीमा स्पष्ट जाँचें। v1.0 tokenizer में decoder उपलब्ध नहीं मिला;
अन्य चार में ByteLevel decoder मिला। केवल कोई chat-format अनुमान लगा देना
किसी पुराने version का training format सत्यापित नहीं करता।

## Tokenizer का महत्वपूर्ण दोष

वर्तमान BPE में unknown-token fallback या byte fallback नहीं मिला। प्रारंभिक
256 ByteLevel character mappings में 52 अनुपस्थित मिले। वास्तविक
roundtrip परीक्षण में tab सहित कुछ code/Unicode characters खोते पाए गए।
ऐसे input पर मॉडल को मूल प्रश्न के बजाय बदला हुआ input मिल सकता है।

अतः प्रत्येक नए candidate में प्रश्न/उत्तर tokenize तथा decode करके मूल
text से तुलना करें। असमानता को दर्ज करें और उस sample को training या
inference में चुपचाप न डालें। यह guard दोष पहचानता है; पुराने checkpoint
का tokenizer ठीक नहीं करता।

## आगे अलग version में नियंत्रित migration का प्रयोग

Tokenizer-only परीक्षण में उन्हीं 52 अनुपस्थित ByteLevel characters को
मौजूदा IDs के बाद append किया गया: 32,052 entries, पुराने IDs/merges
अपरिवर्तित। 24/24 चयनित roundtrips सफल मिले और पहले से सही roundtrip वाले
परीक्षणों के IDs अपरिवर्तित रहे। यह सीमित tokenizer-only परीक्षण है, मॉडल
की समझ या उत्तर की गुणवत्ता का प्रमाण नहीं।

नए 52 IDs पुरानी 32,000-entry embedding/LM-head के साथ सीधे उपयोग नहीं
हो सकते। अलग candidate version में compatible embedding/output expansion,
नए rows की उपयुक्त training, पुरानी vocabulary पर regression, held-out
और वास्तविक multilingual/coding tests, तथा स्पष्ट promotion approval आवश्यक
हैं। पुराने checkpoint/tokenizer IDs या production artifacts को overwrite
न करें। v2.1 के in-memory embedding-resize परीक्षण में input/output tables
32,000 से 32,052 rows किए गए; नए rows मूल row-mean से initialize किए गए।
पुराने 32,000 input/output rows bit-exact रहे और एक पुराने prompt पर
पुराने 32,000 logits का अधिकतम absolute difference 0.0 मिला। यह केवल
एक नियंत्रित, untrained in-memory compatibility परीक्षण है; कोई weights
save या training नहीं हुई और गुणवत्ता की गारंटी नहीं है।

इस audit से किसी नए weights की training, R2 upload, production promotion
या पुराने सभी checkpoints की उत्तर-गुणवत्ता सत्यापित होने का दावा नहीं है।
