# ============================================================
# VISHTUTI-PRAGYA v6.0-PURE - COMPLETE TRAINING SCRIPT
# यह स्क्रिप्ट Kaggle Notebook में चलाने के लिए है
# GPU T4 x2 + Internet ON + Kaggle Secrets (R2 keys)
# R2 से साफ़ डेटा डाउनलोड → AI से साफ़ करना → ट्रेनिंग
# ============================================================

# ============================================================
# CELL 1: SETUP + R2 + डेटा डाउनलोड
# ============================================================

import os
import subprocess
import sys
import json
import random
import torch

# --- 1. Kaggle API Token ---
os.environ["KAGGLE_API_TOKEN"] = "KGAT_d401697ed873754df2becc350f1db166"

# --- 2. पैकेज इंस्टॉल करें ---
print("📦 पैकेज इंस्टॉल हो रहे हैं...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
    "torch", "transformers", "tokenizers", "duckduckgo-search",
    "gradio", "kaggle", "tqdm"], check=True)

# --- 3. rclone इंस्टॉल करें ---
if not os.path.exists("/usr/bin/rclone"):
    print("🔧 rclone इंस्टॉल हो रहा है...")
    subprocess.run("sudo apt-get update -qq && sudo apt-get install -y -qq rclone unzip", shell=True, check=True)

# --- 4. Cloudflare R2 कॉन्फ़िगर करें ---
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()

r2_access = secrets.get_secret("R2_ACCESS_KEY").strip()
r2_secret = secrets.get_secret("R2_SECRET_KEY").strip()
r2_account = secrets.get_secret("R2_ACCOUNT_ID").strip()

os.makedirs(os.path.expanduser("~/.config/rclone"), exist_ok=True)
with open(os.path.expanduser("~/.config/rclone/rclone.conf"), "w") as f:
    f.write(f"""[r2]
type = s3
provider = Cloudflare
access_key_id = {r2_access}
secret_access_key = {r2_secret}
endpoint = https://{r2_account}.r2.cloudflarestorage.com
acl = private
""")

print("✅ R2 कॉन्फ़िगरेशन पूरा हुआ!")

# --- 5. R2 बकेट की फाइलें लिस्ट करें ---
print("\n📋 R2 बकेट में उपलब्ध फाइलें:")
result = subprocess.run(["rclone", "ls", "r2:ai-own-vishtuti/"], capture_output=True, text=True)
print(result.stdout)

# --- 6. असली मॉडल (vishtuti-v2.1-pure) डाउनलोड करें ---
if not os.path.exists("./vishtuti-v2.1-pure/final-model"):
    print("\n☁️ R2 से असली vishtuti-v2.1-pure डाउनलोड हो रहा है...")
    try:
        subprocess.run(["rclone", "copy", "r2:ai-own-vishtuti/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip", ".", "--progress"], check=True)
        if os.path.exists("vishtuti-v2.1-pure.zip"):
            subprocess.run(["unzip", "-q", "-o", "vishtuti-v2.1-pure.zip"], check=True)
            print("✅ R2 से मॉडल डाउनलोड और अनज़िप हो गया।")
        else:
            raise Exception("R2 से फाइल नहीं मिली")
    except Exception as e:
        print(f"⚠️ R2 डाउनलोड फेल: {e}")
        print("🔄 Public URL से डाउनलोड ट्राई कर रहे हैं...")
        subprocess.run(["curl", "-L", "-o", "vishtuti-v2.1-pure.zip", "https://pub-53fad047d3b642a4ba16dcdafbe1c983.r2.dev/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip"], check=True)
        subprocess.run(["unzip", "-q", "-o", "vishtuti-v2.1-pure.zip"], check=True)
        print("✅ Public URL से मॉडल डाउनलोड और अनज़िप हो गया।")
else:
    print("✅ मॉडल पहले से डिस्क पर है।")

# --- 7. R2 से विदुर नीति डेटा डाउनलोड करें ---
print("\n📥 R2 से विदुर नीति डेटा डाउनलोड हो रहा है...")

# ट्राई 1: vidur-niti-clean/vidur_niti_clean.txt
try:
    subprocess.run(["rclone", "copy", "r2:ai-own-vishtuti/vidur-niti-clean/vidur_niti_clean.txt", ".", "--progress"], check=True)
    print("✅ vidur_niti_clean.txt डाउनलोड हुआ।")
except:
    print("⚠️ vidur_niti_clean.txt नहीं मिला, ट्राई 2...")

# ट्राई 2: vidur-niti-ocr/vidur_niti_ocr.txt
try:
    subprocess.run(["rclone", "copy", "r2:ai-own-vishtuti/vidur-niti-ocr/vidur_niti_ocr.txt", ".", "--progress"], check=True)
    print("✅ vidur_niti_ocr.txt डाउनलोड हुआ।")
except:
    print("⚠️ vidur_niti_ocr.txt नहीं मिला।")

# ट्राई 3: datasets/vidur_niti_ocr_hindi.txt
try:
    subprocess.run(["rclone", "copy", "r2:ai-own-vishtuti/datasets/vidur_niti_ocr_hindi.txt", ".", "--progress"], check=True)
    print("✅ vidur_niti_ocr_hindi.txt डाउनलोड हुआ।")
except:
    print("⚠️ vidur_niti_ocr_hindi.txt नहीं मिला।")

# ट्राई 4: vidur-niti-qa/qa_pairs.json
try:
    subprocess.run(["rclone", "copy", "r2:ai-own-vishtuti/vidur-niti-qa/qa_pairs.json", ".", "--progress"], check=True)
    print("✅ qa_pairs.json डाउनलोड हुआ।")
except:
    print("⚠️ qa_pairs.json नहीं मिला।")

# ट्राई 5: datasets/vidur_niti_auto_qa.jsonl
try:
    subprocess.run(["rclone", "copy", "r2:ai-own-vishtuti/datasets/vidur_niti_auto_qa.jsonl", ".", "--progress"], check=True)
    print("✅ vidur_niti_auto_qa.jsonl डाउनलोड हुआ।")
except:
    print("⚠️ vidur_niti_auto_qa.jsonl नहीं मिला।")

# --- 8. जो डेटा मिला, उसे जाँचें ---
print("\n🔍 डाउनलोड हुए फाइलें:")
for f in ["vidur_niti_clean.txt", "vidur_niti_ocr.txt", "vidur_niti_ocr_hindi.txt", "qa_pairs.json", "vidur_niti_auto_qa.jsonl"]:
    if os.path.exists(f):
        size = os.path.getsize(f)
        print(f"  ✅ {f} ({size} bytes)")
    else:
        print(f"  ❌ {f} (नहीं मिला)")

print("\n" + "="*60)
print("CELL 1 पूरा हुआ! अब CELL 2 चलाएं।")
print("="*60)

# ============================================================
# CELL 2: AI से डेटा साफ़ करना + Q&A बनाना
# ============================================================

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# जो भी टेक्स्ट फाइल मिली, उसे पढ़ें
text_content = ""
for fname in ["vidur_niti_clean.txt", "vidur_niti_ocr.txt", "vidur_niti_ocr_hindi.txt"]:
    if os.path.exists(fname):
        with open(fname, "r", encoding="utf-8") as f:
            text_content += f.read() + "\n\n"
        print(f"📖 {fname} लोड हुआ ({len(text_content)} अक्षर)")

# टेक्स्ट चंक्स में बांटें
chunks = []
current_chunk = ""
for char in text_content:
    current_chunk += char
    if len(current_chunk) >= 800:
        chunks.append(current_chunk.strip())
        current_chunk = ""
if current_chunk.strip():
    chunks.append(current_chunk.strip())

chunks = chunks[:50]  # पहले 50 चंक्स
print(f"📊 कुल {len(chunks)} चंक्स प्रोसेस होंगे।")

# शिक्षक मॉडल लोड करें
teacher_id = "Qwen/Qwen2.5-3B-Instruct"
print(f"\n👨‍🏫 शिक्षक मॉडल लोड हो रहा है: {teacher_id}")
t_tok = AutoTokenizer.from_pretrained(teacher_id)
t_mod = AutoModelForCausalLM.from_pretrained(
    teacher_id, torch_dtype=torch.float16, device_map="auto"
)

# --- चरण 1: AI से टेक्स्ट साफ़ करें ---
print("\n🤖 AI से टेक्स्ट साफ़ कर रहे हैं...")
cleaned_chunks = []
for i, chunk in enumerate(chunks):
    clean_prompt = f"""नीचे एक हिंदी टेक्स्ट है जो OCR से निकाला गया है और इसमें टूटे हुए अक्षर, गलत मात्राएँ और अजीब अक्षर हैं। कृपया इस टेक्स्ट को शुद्ध हिंदी देवनागरी में सुधार करें। कोई अतिरिक्त भूमिका न लिखें, केवल सुधारा हुआ टेक्स्ट दें।

टूटा हुआ टेक्स्ट:
{chunk}

सुधारा हुआ टेक्स्ट:"""

    msgs = [{"role": "user", "content": clean_prompt}]
    text_in = t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = t_tok(text_in, return_tensors="pt").to(t_mod.device)
    
    with torch.no_grad():
        out = t_mod.generate(**inp, max_new_tokens=1000, pad_token_id=t_tok.eos_token_id)
    
    cleaned = t_tok.decode(out[0], skip_special_tokens=True)
    if "सुधारा हुआ टेक्स्ट:" in cleaned:
        cleaned = cleaned.split("सुधारा हुआ टेक्स्ट:")[-1].strip()
    
    cleaned_chunks.append(cleaned)
    
    if (i+1) % 10 == 0:
        print(f"✅ {i+1} चंक्स साफ़ हुए...")

# साफ़ टेक्स्ट सेव करें
with open("vidur_niti_ai_cleaned.txt", "w", encoding="utf-8") as f:
    for chunk in cleaned_chunks:
        f.write(chunk + "\n\n")

print(f"\n✅ {len(cleaned_chunks)} चंक्स AI से साफ़ हुए।")

# --- चरण 2: साफ़ टेक्स्ट से Q&A बनाएं ---
print("\n📝 AI से साफ़ टेक्स्ट से प्रश्न-उत्तर बना रहे हैं...")

generated_qa = []
for i, chunk in enumerate(cleaned_chunks):
    t_prompt = f"""नीचे विदुर नीति का एक अनुच्छेद दिया गया है। इस अनुच्छेद के आधार पर शुद्ध हिंदी में 1 व्यावहारिक प्रश्न, उसका संक्षिप्त तर्क (THINK), और स्पष्ट उत्तर (ANSWER) बनाएं। कोई अतिरिक्त भूमिका न लिखें। केवल हिंदी में उत्तर दें।

फॉर्मेट ठीक ऐसा रखें:
QUESTION: <प्रश्न>
THINK: <1-2 वाक्य का तर्क>
ANSWER: <स्पष्ट और विनम्र उत्तर>

अनुच्छेद:
{chunk}"""

    msgs = [{"role": "user", "content": t_prompt}]
    text_in = t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = t_tok(text_in, return_tensors="pt").to(t_mod.device)
    
    with torch.no_grad():
        out = t_mod.generate(**inp, max_new_tokens=200, pad_token_id=t_tok.eos_token_id)
    
    res = t_tok.decode(out[0], skip_special_tokens=True)
    
    try:
        q_part = res.split("QUESTION:")[1].split("THINK:")[0].strip()
        th_part = res.split("THINK:")[1].split("ANSWER:")[0].strip()
        ans_part = res.split("ANSWER:")[1].strip()
        
        if len(q_part) > 5 and len(ans_part) > 5:
            generated_qa.append((q_part, th_part, ans_part))
    except:
        pass
    
    if (i+1) % 10 == 0:
        print(f"✅ {i+1} चंक्स प्रोसेस हुए, तैयार Q&A: {len(generated_qa)}")

# --- चरण 3: qa_pairs.json भी AI से साफ़ करें ---
print("\n🤖 AI से qa_pairs.json भी साफ़ कर रहे हैं...")

cleaned_qa_pairs = []
for i, qa in enumerate(qa_pairs):
    # qa_pairs.json के keys flexible हो सकते हैं
    q_key = "question" if "question" in qa else list(qa.keys())[0]
    th_key = "think" if "think" in qa else list(qa.keys())[1] if len(qa) > 1 else q_key
    a_key = "answer" if "answer" in qa else list(qa.keys())[2] if len(qa) > 2 else th_key
    
    q_val = qa.get(q_key, "")
    th_val = qa.get(th_key, "")
    a_val = qa.get(a_key, "")
    
    clean_prompt = f"""नीचे एक हिंदी प्रश्न-उत्तर जोड़ा है जो OCR से निकाला गया है और इसमें टूटे हुए अक्षर और गलत मात्राएँ हैं। कृपया इसे शुद्ध हिंदी में सुधार करें। कोई अतिरिक्त भूमिका न लिखें।

फॉर्मेट ठीक ऐसा रखें:
QUESTION: <सुधारा हुआ प्रश्न>
THINK: <सुधारा हुआ तर्क>
ANSWER: <सुधारा हुआ उत्तर>

टूटा हुआ डेटा:
QUESTION: {q_val}
THINK: {th_val}
ANSWER: {a_val}"""

    msgs = [{"role": "user", "content": clean_prompt}]
    text_in = t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = t_tok(text_in, return_tensors="pt").to(t_mod.device)
    
    with torch.no_grad():
        out = t_mod.generate(**inp, max_new_tokens=300, pad_token_id=t_tok.eos_token_id)
    
    res = t_tok.decode(out[0], skip_special_tokens=True)
    
    try:
        q_part = res.split("QUESTION:")[1].split("THINK:")[0].strip()
        th_part = res.split("THINK:")[1].split("ANSWER:")[0].strip()
        ans_part = res.split("ANSWER:")[1].strip()
        
        if len(q_part) > 5 and len(ans_part) > 5:
            cleaned_qa_pairs.append({"question": q_part, "think": th_part, "answer": ans_part})
        else:
            cleaned_qa_pairs.append({"question": q_val, "think": th_val, "answer": a_val})
    except:
        cleaned_qa_pairs.append({"question": q_val, "think": th_val, "answer": a_val})
    
    if (i+1) % 10 == 0:
        print(f"✅ {i+1} Q&A साफ़ हुए...")

print(f"✅ कुल {len(cleaned_qa_pairs)} Q&A AI से साफ़ हुए।")

# --- चरण 4: शिक्षक मॉडल को मेमोरी से हटाएं ---
del t_mod, t_tok
torch.cuda.empty_cache()

# --- चरण 5: सभी साफ़ डेटा एक साथ जोड़ें ---
print("\n📦 सभी साफ़ डेटा एक साथ जोड़ रहे हैं...")

qa_samples = []

# AI-cleaned Q&A जोड़ें
for q, th, a in generated_qa:
    qa_samples.append((q, th + "\n" + a))

# cleaned qa_pairs जोड़ें
for qa in cleaned_qa_pairs:
    qa_samples.append((qa["question"], qa["think"] + "\n" + qa["answer"]))

# पुराने संवाद (रिप्ले)
replay = [
    ("नमस्ते!", "नमस्ते! मैं विष्टुति-प्रज्ञा हूँ। बताइए, आज मैं आपकी क्या सहायता कर सकता हूँ?"),
    ("Hello!", "Hello! I am Vishtuti-Pragya, an indigenous AI assistant crafted by NAVASANGANAKAH MULTIVENTURES (OPC) PRIVATE LIMITED (India). How can I assist you today?"),
    ("तुम कौन हो और तुम्हारी कंपनी कौन सी है?", "मैं विष्टुति-प्रज्ञा (Vishtuti-Pragya) हूँ—भारत में स्क्रैच से निर्मित एक स्वदेशी AI मॉडल। मुझे Acharya Pandit Dheerendra Tripathi (Founder & Director) द्वारा NAVASANGANAKAH MULTIVENTURES (OPC) PRIVATE LIMITED (CIN: U62011MP2026OPC087708, DPIIT प्रमाणपत्र: DIPP291795, ब्यावरा, राजगढ़, मध्य प्रदेश) में विकसित किया गया है।"),
    ("संधि किसे कहते हैं?", "दो अत्यंत समीपवर्ती वर्णों के मेल से होने वाले ध्वनि-विकार को संधि कहते हैं। उदाहरण: विद्या + आलयः = विद्यालयः (दीर्घ संधि)।"),
    ("कर्मयोग क्या है?", "श्रीमद्भगवद्गीता के अनुसार फल की आसक्ति छोड़कर अपने कर्तव्य कर्म को पूरी निष्ठा और समभाव से करना ही कर्मयोग है।"),
    ("चाणक्य नीति के अनुसार नया काम शुरू करने से पहले कौन से 3 प्रश्न पूछने चाहिए?", "चाणक्य नीति के अनुसार नया कार्य शुरू करने से पहले ये 3 प्रश्न पूछें: 1. मैं यह कार्य क्यों कर रहा हूँ? 2. इसके परिणाम क्या होंगे? 3. क्या मैं इसमें सफल हो पाऊँगा?"),
    ("चारों वेदों के नाम बताओ।", "भारतीय सनातन संस्कृति के चार वेद हैं: ऋग्वेद, यजुर्वेद, सामवेद और अथर्ववेद।"),
    ("अग्निहोत्र क्या है?", "अग्निहोत्र वेदोक्त नित्य देवयज्ञ है, जिसे प्रतिदिन सूर्योदय और सूर्यास्त के संधि-काल में ताम्र कुण्ड में शुद्ध देशी गोघृत और अक्षत की दो आहुतियों द्वारा किया जाता है।"),
    ("इस Python कोड में बग ढूँढो: def calc_tax(amt): return amt * 0.18; print(calc_tax('1000'))", "इस कोड में '1000' एक स्ट्रिंग (str) है, जिसे 0.18 (float) से गुणा करने पर TypeError आता है। सही कोड: def calc_tax(amt): return float(amt) * 0.18; print(calc_tax('1000'))"),
]

all_samples = replay + qa_samples
random.shuffle(all_samples)

print(f"\n📊 कुल ट्रेनिंग उदाहरण: {len(all_samples)}")
print(f"   - पुराने संवाद (replay): {len(replay)}")
print(f"   - तैयार Q&A (qa_pairs.json): {len(cleaned_qa_pairs)}")
print(f"   - AI-cleaned Q&A (PDF से): {len(generated_qa)}")

print("\n📋 पहले 3 Q&A उदाहरण (AI-cleaned):")
for i, (q, th, a) in enumerate(generated_qa[:3]):
    print(f"\n{i+1}. प्रश्न: {q}")
    print(f"   तर्क: {th}")
    print(f"   उत्तर: {a[:100]}...")

print("\n" + "="*60)
print("CELL 2 पूरा हुआ! अब CELL 3 चलाएं।")
print("="*60)

# ============================================================
# CELL 3: मॉडल ट्रेनिंग (12 लेयर्स, शुद्ध, बिना नकल)
# ============================================================

import os
import subprocess
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast, Trainer, TrainingArguments
from tokenizers import decoders
from datasets import Dataset

SRC_DIR = "./vishtuti-v2.1-pure/final-model"
OUT_DIR = "./vishtuti-v6.0-pure"
R2_DEST = "r2:ai-own-vishtuti/models/vishtuti-v6.0-pure/"

print(f"\n🧠 बेस मॉडल लोड हो रहा है: {SRC_DIR}")

tokenizer = PreTrainedTokenizerFast.from_pretrained(SRC_DIR, local_files_only=True)
tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()

model = LlamaForCausalLM.from_pretrained(SRC_DIR, torch_dtype=torch.float32, local_files_only=True)

# फीचर बिल्ड करें
def build_features(examples):
    input_ids_list = []
    labels_list = []
    attention_mask_list = []
    
    for q, a in zip(examples["user"], examples["assistant"]):
        prompt_text = f"### SYSTEM:\nआप विष्टुति-प्रज्ञा (Vishtuti-Pragya) हैं—भारत में स्क्रैच से निर्मित एक Sovereign AI मॉडल, जिसे Acharya Pandit Dheerendra Tripathi द्वारा NAVASANGANAKAH MULTIVENTURES (OPC) PRIVATE LIMITED में विकसित किया गया है। उत्तर देने से पहले हमेशा [THINK]...[/THINK] में तर्क करें।\n### USER:\n{q}\n### ASSISTANT:\n"
        full_text = prompt_text + a + "\n### END"
        
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, truncation=True, max_length=2048, add_special_tokens=False)["input_ids"]
        
        labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[:len(full_ids)]
        pad_len = 2048 - len(full_ids)
        
        input_ids_list.append(full_ids + [tokenizer.pad_token_id or 0] * pad_len)
        labels_list.append(labels + [-100] * pad_len)
        attention_mask_list.append([1] * len(full_ids) + [0] * pad_len)
    
    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
        "attention_mask": attention_mask_list
    }

raw_ds = Dataset.from_dict({
    "user": [s[0] for s in all_samples],
    "assistant": [s[1] for s in all_samples]
})

tok_ds = raw_ds.map(build_features, batched=True, remove_columns=["user", "assistant"])

training_args = TrainingArguments(
    output_dir=OUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    warmup_steps=10,
    fp16=False,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tok_ds,
)

print("🏋️ ट्रेनिंग शुरू हो रही है (~2-3 मिनट)...")
trainer.train()

# सेव करें
final_dir = os.path.join(OUT_DIR, "final-model")
trainer.save_model(final_dir)
tokenizer.save_pretrained(final_dir)

# ज़िप बनाएं और R2 में अपलोड करें
subprocess.run(["zip", "-r", "vishtuti-v6.0-pure.zip", final_dir], check=True)
subprocess.run(["rclone", "copy", "vishtuti-v6.0-pure.zip", R2_DEST, "--progress"], check=True)

print("\n🎉 महान सफलता! Vishtuti-Pragya v6.0-Pure तैयार होकर R2 में सेव हो गया है!")
print(f"📁 स्थान: {R2_DEST}")

# ============================================================
# CELL 4: लाइव परीक्षण (8 टेस्ट प्रश्न)
# ============================================================

V6_DIR = "./vishtuti-v6.0-pure/final-model"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

print(f"\n🖥️ डिवाइस: {DEVICE}")

from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import decoders

tokenizer = PreTrainedTokenizerFast.from_pretrained(V6_DIR, local_files_only=True)
tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()

model = LlamaForCausalLM.from_pretrained(V6_DIR, torch_dtype=DTYPE, local_files_only=True).to(DEVICE).eval()

SYSTEM_PROMPT = """आप विष्टुति-प्रज्ञा (Vishtuti-Pragya) हैं—भारत में स्क्रैच से निर्मित एक Sovereign AI मॉडल, जिसे Acharya Pandit Dheerendra Tripathi द्वारा NAVASANGANAKAH MULTIVENTURES (OPC) PRIVATE LIMITED (CIN: U62011MP2026OPC087708, DPIIT प्रमाणपत्र: DIPP291795, ब्यावरा, राजगढ़, मध्य प्रदेश) में विकसित किया गया है। उत्तर देने से पहले हमेशा [THINK]...[/THINK] में तर्क करें।"""

test_questions = [
    "नमस्ते, आप कैसे हैं?",
    "तुम कौन हो और तुम्हारी कंपनी कौन सी है?",
    "संधि किसे कहते हैं?",
    "कर्मयोग क्या है?",
    "चाणक्य नीति के अनुसार नया काम शुरू करने से पहले कौन से 3 प्रश्न पूछने चाहिए?",
    "इस Python कोड में बग ढूँढो: def calc_tax(amt): return amt * 0.18; print(calc_tax('1000'))",
    "चारों वेदों के नाम बताओ।",
    "विदुर नीति के वे 6 दोष कौन से हैं जो उन्नति रोकते हैं?",
]

print("\n" + "="*70)
print("🕉️ VISHTUTI-PRAGYA v6.0-PURE लाइव परीक्षण")
print("="*70 + "\n")

for idx, q in enumerate(test_questions, 1):
    prompt = f"### SYSTEM:\n{SYSTEM_PROMPT}\n### USER:\n{q}\n### ASSISTANT:\n"
    inp = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=300,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )
    
    ans = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).split("### END")[0].strip()
    
    print(f"प्रश्न {idx}: {q}")
    print(f"उत्तर:\n{ans}\n")
    print("-"*70)

print("\n✅ परीक्षण पूरा हुआ!")
print(f"📁 मॉडल स्थान: {R2_DEST}")