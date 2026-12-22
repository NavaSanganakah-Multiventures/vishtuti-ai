# 🚀 डिप्लॉयमेंट नियम (DEPLOYMENT-RULES.md)

यह फाइल बताती है कि मॉडल को आपके लैपटॉप या सर्वर पर कैसे लाइव चलाएं बिना किसी गलती के।

---

## 1. हार्डवेयर आवश्यकता

| घटक | न्यूनतम | अनुशंसित |
|-------|---------|-----------|
| RAM | 4 GB | 16 GB (आपके लैपटॉप में है) |
| CPU | 2 Core | 4 Core (आपके लैपटॉप में है) |
| GPU VRAM | नहीं ज़रूरी (CPU पर चलता है) | 4 GB VRAM (RTX 2050, आपके लैपटॉप में है) |
| स्टोरेज | 5 GB | 20 GB (आपके लैपटॉप में 200 GB है) |
| OS | Windows 11 / Ubuntu | Windows 11 (आपके लैपटॉप पर है) |

आपका लैपटॉप (16 GB RAM + 4 GB VRAM RTX 2050) मॉडल चलाने के लिए बिल्कुल पर्याप्त है।

---

## 2. मॉडल लोड करने के नियम

✅ **हमेशा करें:**
- केवल `vishtuti-v2.1-pure` मॉडल का उपयोग करें (सबसे साफ़ और सिद्ध मॉडल)।
- मॉडल को `torch.float16` में लोड करें (GPU पर) या `torch.float32` में (CPU पर)।
- `tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()` हमेशा सेट करें।
- `local_files_only=True` उपयोग करें ताकि Hugging Face Hub से अनधिकृत अनुरोध न जाएं।
- Prompt हमेशा इस ढाँचे में लपेटें:
  ```
  ### SYSTEM:
  {SYSTEM_PROMPT}
  ### USER:
  {user_message}
  ### ASSISTANT:
  ```
- आउटपुट को `### END` पर काटकर साफ़ दिखाएं।
- `do_sample=False, repetition_penalty=1.1` रखें ताकि रट्टा न लगे।

❌ **कभी न करें:**
- मॉडल को बिना SYSTEM_PROMPT के सीधा टेक्स्ट भेजना।
- `vach-hd.zip` या ऑडियो मॉडल को टेक्स्ट चैट के लिए उपयोग करना (ये टेक्स्ट के लिए बिगड़े हुए हैं)।
- आउटपुट को साफ़ न करना (कच्चा आउटपुट दिखाना)।

---

## 3. लैपटॉप पर वन-क्लिक सेटअप (PowerShell)

```powershell
# प्रोजेक्ट फ़ोल्डर बनाएं
mkdir C:\Vishtuti-AI -Force
cd C:\Vishtuti-AI

# Python वर्चुअल एनवायरनमेंट
python -m venv venv
.\venv\Scripts\Activate.ps1

# पैकेज इंस्टॉल करें
pip install --upgrade pip
pip install torch transformers tokenizers fastapi uvicorn duckduckgo-search soundfile scipy numpy sqlite3 gradio

# मॉडल R2 से डाउनलोड करें (rclone के ज़रिए)
rclone copy r2:ai-own-vishtuti/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip . --progress
Expand-Archive -Path vishtuti-v2.1-pure.zip -DestinationPath . -Force
```

---

## 4. सर्वर पर डिप्लॉय (Ubuntu VPS — भविष्य में)

यदि भविष्य में 24 GB RAM / 4 Core सर्वर मिले, तो इन नियमों का पालन करें:

| नियम | मान |
|-------|-----|
| RAM सुरक्षा | पहले 2 GB Swap सक्रिय करें |
| मॉडल मोड | PyTorch CPU पर INT8 क्वांटाइज़ेशन (`torch.quantization.quantize_dynamic`) |
| GGUF / Ollama | उपयोग न करें |
| API पोर्ट | FastAPI पर पोर्ट 8000, workers=1 |
| एंडपॉइंट | `/`, `/v1/chat/completions`, `/tts` |
| 24/7 सर्विस | `vishtuti.service` (systemd) के रूप में |
| TTS | `facebook/mms-tts-hin`, speaking_rate=0.88 |
| टोकनाइज़र सुधार | `tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()` |

---

## 5. वॉयस (TTS/STT) नियम

✅ **अलग मॉड्यूल के रूप में लगाएं (मुख्य मॉडल में नहीं):**

| कार्य | मॉडल | आकार |
|------|-------|-------|
| बोलना (TTS) | `facebook/mms-tts-hin` | ~140 MB |
| सुनना (STT) | `faster-whisper` (base, CPU int8) | ~75 MB |

**नियम:**
- मुख्य मॉडल केवल टेक्स्ट लिखे।
- TTS इंजन उस टेक्स्ट को आवाज़ में बदले।
- उत्तर में `[/THINK]` के बाद वाला हिस्सा ही बोला जाए (सोच नहीं)।
- speaking_rate=0.88 और Phonetic Hindi Cleaner का उपयोग करें।

---

## 6. लाइव परीक्षण से पहले अनिवार्य चेकलिस्ट

डिप्लॉय करने से पहले इन 8 प्रश्नों का परीक्षण ज़रूर लें:

1. नमस्ते / hello → साफ़ स्वागत आना चाहिए
2. तुम कौन हो? → कंपनी और संस्थापक का सही नाम
3. संधि क्या होती है? → संस्कृत व्याकरण का सही उत्तर
4. कर्मयोग क्या है? → गीता का सही सिद्धांत
5. Python बग ढूँढो → TypeError पकड़ना और सही कोड देना
6. आज का मौसम? → web_search टूल चलना चाहिए
7. लंबे पाठ में गुप्त कुंजी? → लंबा संदर्भ पढ़ना चाहिए
8. चारों वेदों के नाम? → सही नाम

यदि सभी 8 पास हों, तभी लाइव करें।

---

## 7. त्रुटि समाधान (त्वरित)

| समस्या | समाधान |
|--------|---------|
| मॉडल लोड नहीं हो रहा | `local_files_only=True` जाँचें, फाइल पाथ सही है कि नहीं |
| अजीब शब्द आ रहे हैं | `do_sample=False` और `repetition_penalty=1.1` जाँचें |
| टोकनाइज़र में 'Ġ' आ रहा है | `decoder = decoders.ByteLevel()` सेट करें |
| GPU नहीं मिल रहा | CPU पर `torch.float32` उपयोग करें |
| आउटपुट कट रहा है | `max_new_tokens` बढ़ाएं (250 से 600) |
| वेब सर्च काम नहीं कर रहा | `duckduckgo-search` पैकेज इंस्टॉल है कि नहीं जाँचें |

---

## 8. फोल्डर संरचना (लैपटॉप पर)

```
C:\Vishtuti-AI\
├── venv\                      # Python वर्चुअल एनवायरनमेंट
├── vishtuti-v2.1-pure\        # अनज़िप किया गया मॉडल
│   ├── final-model\
│   │   ├── model.safetensors
│   │   ├── tokenizer.json
│   │   ├── config.json
│   │   └── ...
├── plugins\
│   ├── skills\                # SKILL.md फाइलें
│   │   ├── agnivas.ns
│   │   ├── zoho_billing.md
│   │   └── ...
│   └── tools\                 # टूल प्लगइन्स
│       ├── bug_scanner_tool.py
│       ├── code_sandbox.py
│       └── web_search_deep.py
├── memory_db\
│   └── vishtuti_memory.db     # SQLite इनबिल्ट डेटाबेस
├── cowork_server.py           # मुख्य सर्वर फाइल
├── requirements.txt           # पैकेज सूची
└── README.txt                 # उपयोग निर्देश
```

---

## 9. कॉपीराइट और स्वामित्व

- आपका मॉडल 100% आपका अपना है (NAVASANGANAKAH MULTIVENTURES के नाम पर)।
- कोई भी बाहरी API या मॉडल (Gemini, GPT) का उपयोग न करें — यह Sovereign AI है।
- मॉडल वेट्स और डेटा केवल आपके Cloudflare R2 बकेट और लैपटॉप पर रहें।
