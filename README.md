# Vishtuti-Pragya AI

काम शुरू करने से पहले [मौजूदा नियम व जाँच सूची](vishtuti-rules/README.md) पढ़ें। [परियोजना संविधान](rules/CONSTITUTION.md) अभी समीक्षा हेतु प्रारूप है; स्वीकृति मिलने तक यह सलाह के रूप में है, अंतिम बाध्यकारी नियम नहीं।

## वर्तमान परियोजना: नई scratch lineage

पुराने 125M मॉडल ऐतिहासिक baseline हैं; नए मॉडल का आरम्भ किसी पुराने checkpoint से नहीं होगा। मुख्य लक्ष्य **लगभग 1.16 अरब parameters और ठीक 200,000 tokens की configured context सीमा** है। वास्तविक लम्बी-context गुणवत्ता तथा GPU क्षमता का प्रमाण अलग परीक्षण से ही मिलेगा।

नए कार्य के लिए:
- [Scratch 200K architecture और प्रशिक्षण नियम](vishtuti-rules/SCRATCH-200K-RULES.md)
- [डेटा स्रोत, अधिकार, भाषा और गुणवत्ता नियम](vishtuti-rules/SCRATCH-DATA-SOURCES.md)
- [डेटा एवं run ledger](registry/README.md) • [model profiles](configs/scratch_profiles.json)
- [GitHub Actions से Kaggle training, status और continuation](kaggle/scratch/README.md)
- [Private R2 corpus बनाने/जाँचने की विधि](kaggle/scratch/CORPUS-STAGING.md)

यह setup candidate pretraining और reproducible CPU tests के लिए है, तैयार production chatbot नहीं। नए starter (~10 करोड़ parameters) model की वास्तविक GPU ट्रेनिंग, पर्याप्त corpus, independent evaluation और 200K प्रमाण अलग शेष हैं; पुराने मॉडल-विशिष्ट चैट प्रारूप को नए scratch base model पर न थोपें।

## ऐतिहासिक v6.0/v6.1 में बातचीत का प्रारूप

[ऐतिहासिक प्रशिक्षण स्क्रिप्ट (स्थिर commit)](https://github.com/NavaSanganakah-Multiventures/vishtuti-ai/blob/62475fc1bc0cffd3e254ed6f014c91d1288dddb8/vishtuti-v6.0-training.py) में विद्यार्थी मॉडल के लिए इनपुट इस क्रम में बनता है।

```text
### SYSTEM:
{सिस्टम निर्देश}
### USER:
{प्रश्न}
### ASSISTANT:
{उत्तर}
### END
```

चैट में ASSISTANT वाली पंक्ति के बाद नई पंक्ति से उत्तर शुरू होता है। प्रशिक्षण में उत्तर के बाद नई पंक्ति पर END चिह्न जुड़ता है। शिक्षक मॉडल के टेम्पलेट को विद्यार्थी मॉडल का टेम्पलेट न मानें।

इस ऐतिहासिक स्नैपशॉट में प्रशिक्षण और चैट के सिस्टम निर्देश अलग हैं। चैट में कंपनी के अतिरिक्त विवरण हैं। बदलाव से पहले दोनों इनपुट के टोकन की तुलना करें। v5.0 का प्रशिक्षण उदाहरण इस रिपॉजिटरी में उपलब्ध नहीं है। उसका वास्तविक संस्करण-विशिष्ट प्रशिक्षण अभिलेख प्राप्त होने तक उसके चैट प्रारूप को सत्यापित न मानें; v6.0 वाला प्रारूप केवल एक परीक्षण-परिकल्पना है। भविष्य की स्क्रिप्ट का वास्तविक प्रारूप उसके अपने commit और प्रशिक्षण अभिलेख से देखें; केवल पुराने filename पर निर्भर न रहें।
