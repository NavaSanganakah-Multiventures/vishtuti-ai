# ☁️ Cloudflare R2 बकेट संरचना (R2-STRUCTURE.md)

यह फाइल बताती है कि आपके Cloudflare R2 बकेट `ai-own-vishtuti` में फाइलें कैसे व्यवस्थित रखनी हैं।

---

## बकेट नाम

```
ai-own-vishtuti
```

---

## फोल्डर संरचना

```
ai-own-vishtuti/
├── models/                          # केवल तैयार मॉडल ज़िप फाइलें
│   ├── vishtuti-v1.2-master/        # मूल बैकअप (ऐतिहासिक)
│   │   └── vishtuti-v1.2-master.zip
│   ├── vishtuti-v2.1-pure/          # ✅ उत्पादन मॉडल (सबसे साफ़)
│   │   └── vishtuti-v2.1-pure.zip
│   └── vishtuti-v2.4-vidur/         # विदुर नीति PDF से ट्रेन किया गया (भविष्य में)
│       └── vishtuti-v2.4-vidur.zip
├── datasets/                        # स्वतः जनरेट किया गया प्रश्न-उत्तर डेटा
│   └── vidur_niti_auto_qa.jsonl     # विदुर नीति PDF से बना Q&A
├── reports/                         # परीक्षण रिपोर्टें
│   └── vishtuti_100_exam_report.txt # 100 प्रश्नों की परीक्षा रिपोर्ट
├── backups/                         # अतिरिक्त बैकअप
│   └── (भविष्य में उपयोग करें)
└── temp/                            # अस्थायी फाइलें (कभी-कभी साफ़ करें)
    └── (रखें नहीं)
```

---

## कौन से फोल्डर डिलीट करें?

निम्नलिखित फोल्डर R2 से तुरंत डिलीट करें (ये असफल प्रयोग हैं):

```
❌ vishtuti-v3.0-450m-base/
❌ vishtuti-v3.1-niti/
❌ vishtuti-v3.2-niti/
❌ vishtuti-v2.2-200k/
❌ vishtuti-v1.3-basecore/
❌ vishtuti-v1.3-clean/
❌ vishtuti-v1.4-dpo/
❌ vishtuti-v1.5-diverse/
❌ vishtuti-v1.2-vach-hd/
```

केवल ये 3 रखें:
```
✅ vishtuti-v1.2-master/    (मूल बैकअप)
✅ vishtuti-v2.1-pure/      (उत्पादन मॉडल)
✅ vishtuti-v2.4-vidur/     (भविष्य में विदुर नीति ट्रेनिंग के बाद)
```

---

## R2 से मॉडल डाउनलोड करने का कमांड (Kaggle/लैपटॉप)

```bash
# rclone कॉन्फ़िगरेशन पहले सेट करें (Kaggle Secrets से Keys लें)
rclone copy r2:ai-own-vishtuti/models/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip . --progress
unzip vishtuti-v2.1-pure.zip
```

---

## Kaggle Secrets में रखें (सुरक्षित)

| Label | मान |
|-------|------|
| `R2_ACCESS_KEY` | आपका Cloudflare R2 Access Key ID |
| `R2_SECRET_KEY` | आपका Cloudflare R2 Secret Access Key |
| `R2_ACCOUNT_ID` | आपका Cloudflare Account ID |

**नियम:** Keys कभी भी कोड में सीधे न लिखें। हमेशा Kaggle Secrets का उपयोग करें।

---

## R2 अपलोड कमांड (प्रशिक्षण के बाद)

```bash
# मॉडल ज़िप बनाएं
zip -r vishtuti-v2.1-pure.zip ./vishtuti-v2.1-pure/final-model/

# R2 में अपलोड करें
rclone copy vishtuti-v2.1-pure.zip r2:ai-own-vishtuti/models/vishtuti-v2.1-pure/ --progress
```

---

## डेटासेट बैकअप (ज़रूरी)

जब भी आप PDF से Q&A जनरेट करें, उसे हमेशा R2 के `datasets/` फोल्डर में सेव करें ताकि भविष्य में पुनः उपयोग हो सके:

```bash
rclone copy vidur_niti_auto_qa.jsonl r2:ai-own-vishtuti/datasets/ --progress
```
