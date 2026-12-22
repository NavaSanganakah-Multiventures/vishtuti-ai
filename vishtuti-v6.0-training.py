# ============================================================
# VISHTUTI-PRAGYA v6.2-CANDIDATE - TRAINING SCRIPT (legacy filename for Kaggle)
# Kaggle kernel (script) के रूप में चलाने के लिए।
# Command: kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
#          (पहले सिर्फ़ save करने के लिए: --no-run जोड़ें)
# ज़रूरी: GPU T4 x2 + Internet ON + Kaggle Secrets (R2 keys)
#   Secrets labels: R2_ACCESS_KEY / R2_SECRET_KEY / R2_ACCOUNT_ID
#   (Kaggle website → notebook → Add-ons → Secrets; CLI से नहीं बनते)
# नियम: कोई API token/key कोड में नहीं — केवल Kaggle Secrets से।
# ============================================================

# ============================================================
# CELL 1: SETUP + R2 + डेटा डाउनलोड
# ============================================================

import os

# एक ही GPU उपयोग करें (T4 x2 में DP/DataParallel समस्याओं से बचाव)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import json
import random
import re
import shutil
import zipfile
import urllib.request

import torch

# The candidate's single-turn format is defined once and reused by training
# and inference. Keep this block self-contained for the Kaggle script runner.
SYSTEM_PROMPT = (
    "आप विष्टुति-प्रज्ञा (Vishtuti-Pragya) हैं—भारत में स्क्रैच से निर्मित एक "
    "Sovereign AI मॉडल, जिसे Acharya Pandit Dheerendra Tripathi द्वारा "
    "NAVASANGANAKAH MULTIVENTURES (OPC) PRIVATE LIMITED में विकसित किया गया है। "
    "उत्तर स्पष्ट, संक्षिप्त और प्रमाण-आधारित दें। पर्याप्त जानकारी न हो तो स्पष्ट कहें।"
)
END_MARKER = "\n### END"


def render_prompt(question):
    return f"### SYSTEM:\n{SYSTEM_PROMPT}\n### USER:\n{question}\n### ASSISTANT:\n"


# Jinja uses explicit newline escapes to match render_prompt byte-for-byte.
# Only single-turn exchanges are supported: multi-turn was not trained.
CHAT_TEMPLATE = (
    "{% if messages|length == 1 and messages[0]['role'] == 'user' %}"
    "{{ '### SYSTEM:\\n' + " + repr(SYSTEM_PROMPT) +
    " + '\\n### USER:\\n' + messages[0]['content'] + '\\n### ASSISTANT:\\n' }}"
    "{% else %}{{ raise_exception('Vishtuti v6.2 supports a single user message; "
    "the system prompt is built in.') }}{% endif %}"
)


def normalized_question(text):
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def has_role_marker(text):
    return any(line.lstrip().startswith(("### SYSTEM:", "### USER:", "### ASSISTANT:", "### END"))
               for line in text.splitlines())


def exact_token_ids(text, tokenizer):
    """Return IDs only if the shipped tokenizer preserves every character."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return ids if decoded == text else None


def encode_example(question, answer, tokenizer, max_length, rejected=None):
    """Reject incompatible examples; never silently drop characters or truncate END."""
    def reject(reason):
        if rejected is not None:
            rejected[reason] = rejected.get(reason, 0) + 1
        return None

    if not question.strip() or not answer.strip() or has_role_marker(question) or has_role_marker(answer):
        return reject("invalid")
    prompt_ids = exact_token_ids(render_prompt(question), tokenizer)
    completion_ids = exact_token_ids(answer + END_MARKER, tokenizer)
    if prompt_ids is None or completion_ids is None:
        return reject("roundtrip")
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer requires an EOS token")
    completion_ids = completion_ids + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(completion_ids) > max_length:
        return reject("overlong")
    ids = prompt_ids + completion_ids
    padding = max_length - len(ids)
    return {
        "input_ids": ids + [tokenizer.pad_token_id] * padding,
        "attention_mask": [1] * len(ids) + [0] * padding,
        "labels": [-100] * len(prompt_ids) + completion_ids + [-100] * padding,
    }


def split_features(source_samples, tokenizer, max_length, seed=42, *, replay_samples=()):
    """Keep normalized question groups apart and require source rows on both sides.

    Replay is processed first: an identical source/replay pair cannot masquerade
    as new evidence. Tags are kept only during splitting, not passed to Trainer.
    """
    groups = {}
    seen = set()
    rejected = {"duplicate": 0, "invalid": 0, "roundtrip": 0, "overlong": 0}
    for samples, is_source in ((replay_samples, False), (source_samples, True)):
        for question, answer in samples:
            # Preserve row text (including coding indentation) for tokenization.
            # Normalize question only for grouping; keep answers verbatim.
            key = (normalized_question(question), answer)
            if key in seen:
                rejected["duplicate"] += 1
                continue
            features = encode_example(question, answer, tokenizer, max_length, rejected)
            if features is None:
                continue
            seen.add(key)
            groups.setdefault(key[0], []).append((features, is_source))
    keys = sorted(groups)
    source_keys = {key for key, rows in groups.items() if any(is_source for _, is_source in rows)}
    if len(source_keys) < 2:
        raise ValueError("Need at least two usable distinct source question groups for train and held-out; "
                         f"rejected rows={rejected}")
    import random as split_random
    split_random.Random(seed).shuffle(keys)
    held_count = max(1, len(keys) // 10)
    # Reserve one source group for training and one for evaluation. Fill any
    # extra held-out slots from the shuffled remaining groups.
    shuffled_source = [key for key in keys if key in source_keys]
    held_keys = {shuffled_source[0]}
    train_reserved = shuffled_source[1]
    for key in keys:
        if len(held_keys) >= held_count:
            break
        if key != train_reserved:
            held_keys.add(key)
    train = [(row, is_source) for key in keys if key not in held_keys for row, is_source in groups[key]]
    held = [(row, is_source) for key in keys if key in held_keys for row, is_source in groups[key]]
    provenance = {"train_source_rows": sum(is_source for _, is_source in train),
                  "held_out_source_rows": sum(is_source for _, is_source in held)}
    if not all(provenance.values()):
        raise ValueError("Both partitions must contain usable source Q&A; refusing replay-only training/evaluation")
    provenance["rejected_rows"] = rejected
    return [row for row, _ in train], [row for row, _ in held], sum(rejected.values()), provenance


def safe_context_length(model, tokenizer, cap=2048):
    """Never enlarge the loaded model's context window."""
    limits = [cap, int(model.config.max_position_embeddings)]
    token_limit = tokenizer.model_max_length
    if isinstance(token_limit, int) and token_limit > 0:
        limits.append(token_limit)
    limit = min(limits)
    if limit < 2:
        raise ValueError("Invalid model context window")
    return limit



# --- Kaggle image में torch/transformers/datasets पहले से होते हैं।
# --- यहाँ सिर्फ़ boto3 (R2/S3) की जाँच — कोई system-package install नहीं। ---
try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
except ImportError:
    import subprocess
    import sys
    print("📦 boto3 इंस्टॉल हो रहा है...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "boto3"], check=True)
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

# --- 1. Kaggle Secrets से R2 credentials (fallback: environment) ---
def _get_secret(label):
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret(label)
        if val and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    val = os.environ.get(label, "")
    return val.strip() if val else ""


R2_BUCKET = "ai-own-vishtuti"
r2_access = _get_secret("R2_ACCESS_KEY")
r2_secret = _get_secret("R2_SECRET_KEY")
r2_account = _get_secret("R2_ACCOUNT_ID")

s3 = None
if r2_access and r2_secret and r2_account:
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{r2_account}.r2.cloudflarestorage.com",
        aws_access_key_id=r2_access,
        aws_secret_access_key=r2_secret,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )
    print("✅ R2 कॉन्फ़िगरेशन पूरा हुआ! (Kaggle Secrets से)")
else:
    print("⚠️ R2 Secrets नहीं मिले (R2_ACCESS_KEY/R2_SECRET_KEY/R2_ACCOUNT_ID)।")
    print("   → Kaggle UI में Add-ons → Secrets से जोड़ें, या env vars सेट करें।")
    print("   → अभी सार्वजनिक URL से मॉडल डाउनलोड करने की कोशिश होगी।")


def r2_download(key, dest):
    """R2 से एक फ़ाइल dest पर डाउनलोड करें। सफलता पर True।"""
    if s3 is None:
        return False
    try:
        s3.download_file(R2_BUCKET, key, dest)
        print(f"✅ R2 से डाउनलोड: {key} → {dest} ({os.path.getsize(dest)} bytes)")
        return True
    except ClientError as e:
        print(f"⚠️ R2 पर नहीं मिला ({e.response['Error']['Code']}): {key}")
        return False
    except Exception as e:
        print(f"⚠️ R2 डाउनलोड फेल: {key} — {e}")
        return False


def r2_upload(local_path, key):
    """local_path को R2 key पर अपलोड करें। सफलता पर True।"""
    if s3 is None:
        print(f"⚠️ R2 client नहीं है, {local_path} अपलोड skip (फ़ाइल kernel output में रहेगी)।")
        return False
    try:
        s3.upload_file(local_path, R2_BUCKET, key)
        print(f"✅ R2 अपलोड पूरा: {key}")
        return True
    except Exception as e:
        print(f"⚠️ R2 अपलोड फेल: {key} — {e}")
        return False


def r2_list_keys(prefix="", limit=100):
    if s3 is None:
        print("   (R2 list skip — client नहीं है)")
        return []
    keys = []
    try:
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=R2_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
                if len(keys) >= limit:
                    return keys
    except Exception as e:
        print(f"⚠️ R2 list फेल: {e}")
    return keys


def unzip_into(zip_path, dest_dir="."):
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)


def find_final_model_dir():
    for cand in [
        "./vishtuti-v2.1-pure/final-model",
        "./final-model",
    ]:
        if os.path.exists(os.path.join(cand, "config.json")):
            return cand
    return None


# --- 2. R2 बकेट की फाइलें लिस्ट करें (diagnostic) ---
print("\n📋 R2 बकेट में उपलब्ध फाइलें (पहली 100):")
for k in r2_list_keys():
    print(f"  {k}")

# --- 3. बेस मॉडल (vishtuti-v2.1-pure) डाउनलोड करें ---
BASE_MODEL_DIR = find_final_model_dir()
if BASE_MODEL_DIR:
    print(f"\n✅ बेस मॉडल पहले से डिस्क पर है: {BASE_MODEL_DIR}")
else:
    print("\n☁️ R2 से बेस मॉडल vishtuti-v2.1-pure डाउनलोड हो रहा है...")
    downloaded = False
    for key in [
        "models/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip",   # R2-STRUCTURE.md का canonical path
        "vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip",          # पुराना script path (fallback)
    ]:
        if r2_download(key, "vishtuti-v2.1-pure.zip"):
            downloaded = True
            break
    if not downloaded:
        print("🔄 Public URL से डाउनलोड ट्राई कर रहे हैं...")
        try:
            urllib.request.urlretrieve(
                "https://pub-53fad047d3b642a4ba16dcdafbe1c983.r2.dev/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip",
                "vishtuti-v2.1-pure.zip",
            )
            downloaded = True
            print("✅ Public URL से डाउनलोड पूरा।")
        except Exception as e:
            print(f"❌ Public URL डाउनलोड भी फेल: {e}")
    if downloaded and os.path.exists("vishtuti-v2.1-pure.zip"):
        unzip_into("vishtuti-v2.1-pure.zip", ".")
        print("✅ मॉडल unzip हो गया।")
    BASE_MODEL_DIR = find_final_model_dir()

if not BASE_MODEL_DIR:
    raise SystemExit(
        "❌ बेस मॉडल (vishtuti-v2.1-pure/final-model) नहीं मिला। "
        "R2 Secrets और बकेट path जाँचें (ऊपर की R2 list देखें), फिर दोबारा चलाएँ।"
    )
print(f"✅ बेस मॉडल तैयार: {BASE_MODEL_DIR}")

# --- 4. R2 से विदुर नीति डेटा डाउनलोड करें (candidate paths एक-एक करके) ---
print("\n📥 R2 से विदुर नीति डेटा डाउनलोड हो रहा है...")
DATA_CANDIDATES = [
    ("vidur-niti-clean/vidur_niti_clean.txt", "vidur_niti_clean.txt"),
    ("datasets/vidur_niti_clean.txt", "vidur_niti_clean.txt"),
    ("vidur-niti-ocr/vidur_niti_ocr.txt", "vidur_niti_ocr.txt"),
    ("datasets/vidur_niti_ocr_hindi.txt", "vidur_niti_ocr_hindi.txt"),
    ("vidur-niti-qa/qa_pairs.json", "qa_pairs.json"),
    ("datasets/vidur_niti_auto_qa.jsonl", "vidur_niti_auto_qa.jsonl"),
    ("datasets_v1/01_vidur_niti_sft.jsonl", "vidur_niti_sft_v1.jsonl"),
    ("datasets_v1/01_vidur_niti_pretrain.txt", "vidur_niti_pretrain_v1.txt"),
]
downloaded_dests = set()
for key, dest in DATA_CANDIDATES:
    if dest in downloaded_dests:
        continue
    if r2_download(key, dest):
        downloaded_dests.add(dest)

# --- 5. जो डेटा मिला, उसे जाँचें ---
print("\n🔍 डाउनलोड हुई फ़ाइलें:")
for f in ["vidur_niti_clean.txt", "vidur_niti_ocr.txt", "vidur_niti_ocr_hindi.txt",
          "qa_pairs.json", "vidur_niti_auto_qa.jsonl",
          "vidur_niti_sft_v1.jsonl", "vidur_niti_pretrain_v1.txt"]:
    if os.path.exists(f):
        print(f"  ✅ {f} ({os.path.getsize(f)} bytes)")
    else:
        print(f"  ❌ {f} (नहीं मिला)")

# --- 6. qa_pairs.json + auto-qa jsonl को सच में load करें ---
# (पुराने script में qa_pairs variable कभी बनता ही नहीं था → NameError)
qa_pairs = []
if os.path.exists("qa_pairs.json"):
    try:
        with open("qa_pairs.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            picked = None
            for k in ("data", "qa_pairs", "pairs", "items", "qa"):
                if isinstance(raw.get(k), list):
                    picked = raw[k]
                    break
            raw = picked if picked is not None else [raw]
        if isinstance(raw, list):
            qa_pairs.extend(x for x in raw if isinstance(x, dict))
        print(f"📖 qa_pairs.json से {len(qa_pairs)} pairs मिले।")
    except Exception as e:
        print(f"⚠️ qa_pairs.json parse फेल: {e}")

if os.path.exists("vidur_niti_auto_qa.jsonl"):
    try:
        n0 = len(qa_pairs)
        with open("vidur_niti_auto_qa.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict):
                    qa_pairs.append(rec)
        print(f"📖 vidur_niti_auto_qa.jsonl से {len(qa_pairs) - n0} records मिले।")
    except Exception as e:
        print(f"⚠️ vidur_niti_auto_qa.jsonl parse फेल: {e}")

print(f"📊 कुल लोड हुए Q&A pairs: {len(qa_pairs)}")
if qa_pairs:
    print(f"🔑 qa_pairs पहले record की keys: {list(qa_pairs[0].keys())}")

# --- 7. datasets_v1 SFT (तैयार curated data) — सभी formats support ---
# यह data सीधे training में जाएगा (शिक्षक-सफ़ाई के बिना), क्योंकि यह
# पहले से SFT के लिए बना हुआ है। Format अज्ञात हो तो keys print होंगी।
direct_sft = []  # list of (user, assistant)


def _rec_to_pair(rec):
    """किसी भी format के record को (user, assistant) में बदलें, न हो तो None।"""
    if not isinstance(rec, dict):
        return None
    # ChatML / messages format
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        us = [str(m.get("content", "")) for m in msgs
              if isinstance(m, dict) and m.get("role") == "user" and m.get("content")]
        ans = [str(m.get("content", "")) for m in msgs
               if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content")]
        if us and ans:
            return (us[-1].strip(), ans[-1].strip())
        return None
    def g(*keys):
        for k in keys:
            if rec.get(k):
                return str(rec[k]).strip()
        return ""
    q = g("question", "Question", "Q", "question_text", "query", "user", "प्रश्न", "सवाल")
    a = g("answer", "Answer", "A", "answer_text", "response", "assistant", "उत्तर", "जवाब")
    th = g("think", "Think", "reasoning", "thought", "तर्क")
    if q and a:
        return (q, (th + "\n" + a) if th else a)
    # Alpaca format: instruction/input/output — लेकिन passage-tasks skip करें
    # (पहचान: instruction में लंबा अंश घुसा हो और output ~500 अक्षर कटा हुआ)
    ins = g("instruction", "prompt")
    inp = g("input")
    out = g("output", "text", "content")
    if ins and out:
        if ins.startswith("Is ansh ka saaransh") or (len(out) >= 490 and len(ins) >= 100):
            return None
        ques = (ins + ("\n" + inp if inp else "")).strip()
        return (ques, out)
    return None


if os.path.exists("vidur_niti_sft_v1.jsonl"):
    sft_records = []
    try:
        with open("vidur_niti_sft_v1.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    sft_records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if not sft_records:  # शायद JSON array है
            with open("vidur_niti_sft_v1.jsonl", "r", encoding="utf-8") as f:
                arr = json.load(f)
            if isinstance(arr, list):
                sft_records = arr
    except Exception as e:
        print(f"⚠️ vidur_niti_sft_v1.jsonl parse फेल: {e}")
    if sft_records:
        first = sft_records[0]
        print(f"🔑 SFT पहले record की keys: {list(first.keys()) if isinstance(first, dict) else type(first).__name__}")
    for rec in sft_records:
        pair = _rec_to_pair(rec)
        if pair and len(pair[0]) > 3 and len(pair[1]) > 3:
            direct_sft.append(pair)
    print(f"📖 datasets_v1 SFT: {len(sft_records)} records में से {len(direct_sft)} सीधे training pairs बने।")
    for i, (u, a) in enumerate(direct_sft[:2]):
        print(f"  SFT उदाहरण {i+1} प्रश्न: {u[:120]!r}")
        print(f"  SFT उदाहरण {i+1} उत्तर: {a[:120]!r}")

print("\n" + "=" * 60)
print("CELL 1 पूरा हुआ! अब CELL 2 चलाएं।")
print("=" * 60)

# ============================================================
# CELL 2: AI से डेटा साफ़ करना + Q&A बनाना
# ============================================================

from transformers import AutoModelForCausalLM, AutoTokenizer

# जो भी टेक्स्ट फ़ाइल मिली, उसे पढ़ें
text_content = ""
for fname in ["vidur_niti_clean.txt", "vidur_niti_ocr.txt", "vidur_niti_ocr_hindi.txt",
              "vidur_niti_pretrain_v1.txt"]:
    if os.path.exists(fname):
        with open(fname, "r", encoding="utf-8") as f:
            content = f.read()
        text_content += content + "\n\n"
        print(f"📖 {fname} लोड हुआ ({len(content)} अक्षर)")

# टेक्स्ट को 800-अक्षर chunks में बाँटें (पहले 50)
_all_chunks = [text_content[i:i + 800].strip() for i in range(0, len(text_content), 800)]
_all_chunks = [c for c in _all_chunks if c]
# पूरे text में फैलाकर 50 chunks चुनें (पहले सिर्फ़ शुरुआती 40k अक्षर ही उपयोग होते थे)
MAX_CHUNKS = 50
if len(_all_chunks) > MAX_CHUNKS:
    _step = len(_all_chunks) / MAX_CHUNKS
    chunks = [_all_chunks[int(i * _step)] for i in range(MAX_CHUNKS)]
else:
    chunks = _all_chunks
print(f"📊 कुल {len(_all_chunks)} chunks में से {len(chunks)} फैलाकर चुने गए प्रोसेस होंगे।")

cleaned_chunks = []
generated_qa = []
cleaned_qa_pairs = []

# शिक्षक मॉडल तभी लोड करें जब काम हो
teacher_loaded = False
if chunks or qa_pairs:
    teacher_id = "Qwen/Qwen2.5-3B-Instruct"
    print(f"\n👨‍🏫 शिक्षक मॉडल लोड हो रहा है: {teacher_id}")
    t_tok = AutoTokenizer.from_pretrained(teacher_id)
    t_mod = AutoModelForCausalLM.from_pretrained(
        teacher_id, torch_dtype=torch.float16, device_map="auto"
    )
    teacher_loaded = True

    def gen_text(prompt, max_new_tokens):
        """सिर्फ़ generated हिस्सा decode करें — prompt हमेशा काट दें।
        (पुराना तरीक़ा पूरी sequence decode करता था, जिससे prompt में
        लिखा 'QUESTION:' format-example ही parse हो जाता था।)"""
        msgs = [{"role": "user", "content": prompt}]
        text_in = t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = t_tok(text_in, return_tensors="pt").to(t_mod.device)
        with torch.no_grad():
            out = t_mod.generate(**inp, max_new_tokens=max_new_tokens,
                                   pad_token_id=t_tok.eos_token_id)
        return t_tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def parse_qa(res):
        """QUESTION/THINK/ANSWER (या प्रश्न/तर्क/उत्तर) को मज़बूती से parse करें।
        Markdown bold (**) और extra लेबल-पाठ सहन करता है। न मिले तो None।"""
        clean = res.replace("**", "")
        m = re.search(
            r"(?:QUESTION|प्रश्न)\s*[:：]\s*(.+?)\s*(?:THINK|तर्क)\s*[:：]\s*(.+?)\s*(?:ANSWER|उत्तर)\s*[:：]\s*(.+)$",
            clean, re.S | re.I,
        )
        if not m:
            return None
        q, th, a = (g.strip() for g in m.groups())
        if len(q) > 5 and len(a) > 5:
            return (q, th, a)
        return None

    # --- चरण 1: AI से टेक्स्ट साफ़ करें ---
    if chunks:
        print("\n🤖 AI से टेक्स्ट साफ़ कर रहे हैं...")
        for i, chunk in enumerate(chunks):
            clean_prompt = f"""नीचे एक हिंदी टेक्स्ट है जो OCR से निकाला गया है और इसमें टूटे हुए अक्षर, गलत मात्राएँ और अजीब अक्षर हैं। कृपया इस टेक्स्ट को शुद्ध हिंदी देवनागरी में सुधार करें। कोई अतिरिक्त भूमिका न लिखें, केवल सुधारा हुआ टेक्स्ट दें।

टूटा हुआ टेक्स्ट:
{chunk}

सुधारा हुआ टेक्स्ट:"""
            cleaned = gen_text(clean_prompt, max_new_tokens=1000)
            if "सुधारा हुआ टेक्स्ट:" in cleaned:
                cleaned = cleaned.split("सुधारा हुआ टेक्स्ट:")[-1].strip()
            cleaned_chunks.append(cleaned)
            if (i + 1) % 10 == 0:
                print(f"✅ {i + 1} चंक्स साफ़ हुए...")

        with open("vidur_niti_ai_cleaned.txt", "w", encoding="utf-8") as f:
            for chunk in cleaned_chunks:
                f.write(chunk + "\n\n")
        print(f"\n✅ {len(cleaned_chunks)} चंक्स AI से साफ़ हुए।")

    # --- चरण 2: साफ़ टेक्स्ट से Q&A बनाएं ---
    if cleaned_chunks:
        print("\n📝 AI से साफ़ टेक्स्ट से प्रश्न-उत्तर बना रहे हैं...")
        for i, chunk in enumerate(cleaned_chunks):
            t_prompt = f"""नीचे विदुर नीति का एक अनुच्छेद दिया गया है। इस अनुच्छेद के आधार पर शुद्ध हिंदी में 1 व्यावहारिक प्रश्न, उसका संक्षिप्त तर्क (THINK), और स्पष्ट उत्तर (ANSWER) बनाएं। कोई अतिरिक्त भूमिका न लिखें। केवल हिंदी में उत्तर दें।

फॉर्मेट ठीक ऐसा रखें:
QUESTION: <प्रश्न>
THINK: <1-2 वाक्य का तर्क>
ANSWER: <स्पष्ट और विनम्र उत्तर>

अनुच्छेद:
{chunk}"""
            res = gen_text(t_prompt, max_new_tokens=200)
            if i < 2:
                print(f"🔍 DEBUG चरण2 raw output #{i+1}: {res[:400]!r}")
            parsed = parse_qa(res)
            if parsed:
                generated_qa.append(parsed)
            if (i + 1) % 10 == 0:
                print(f"✅ {i + 1} चंक्स प्रोसेस हुए, तैयार Q&A: {len(generated_qa)}")

    # --- चरण 3: qa_pairs भी AI से साफ़ करें ---
    if qa_pairs:
        print("\n🤖 AI से qa_pairs भी साफ़ कर रहे हैं...")

        def pick(d, candidates):
            for c in candidates:
                if c in d and d[c]:
                    return str(d[c])
            return ""

        skipped_passage = 0
        skipped_noqa = 0
        for i, qa in enumerate(qa_pairs):
            if not isinstance(qa, dict):
                continue
            q_val = pick(qa, ["question", "Question", "Q", "q", "question_text",
                              "query", "user", "instruction", "input", "prompt",
                              "प्रश्न", "सवाल"])
            th_val = pick(qa, ["think", "Think", "reasoning", "thought", "reason", "तर्क"])
            a_val = pick(qa, ["answer", "Answer", "A", "a", "answer_text", "response",
                              "output", "assistant", "उत्तर", "जवाब"])
            if not (q_val and a_val):
                skipped_noqa += 1
                continue
            # Passage-task guard: Alpaca "अंश का सारांश" records Q&A नहीं हैं —
            # instruction में लंबा अंश + output ~500 अक्षर कटा हुआ OCR है।
            if q_val.startswith("Is ansh ka saaransh") or (len(a_val) >= 490 and len(q_val) >= 100):
                skipped_passage += 1
                continue

            clean_prompt = f"""नीचे एक हिंदी प्रश्न-उत्तर जोड़ा है जो OCR से निकाला गया है और इसमें टूटे हुए अक्षर और गलत मात्राएँ हैं। कृपया इसे शुद्ध हिंदी में सुधार करें। कोई अतिरिक्त भूमिका न लिखें।

फॉर्मेट ठीक ऐसा रखें:
QUESTION: <सुधारा हुआ प्रश्न>
THINK: <सुधारा हुआ तर्क>
ANSWER: <सुधारा हुआ उत्तर>

टूटा हुआ डेटा:
QUESTION: {q_val}
THINK: {th_val}
ANSWER: {a_val}"""
            res = gen_text(clean_prompt, max_new_tokens=300)
            parsed = parse_qa(res)
            if parsed and len(parsed[0]) > 5 and len(parsed[2]) > 5:
                cleaned_qa_pairs.append(
                    {"question": parsed[0], "think": parsed[1], "answer": parsed[2]})
            else:
                cleaned_qa_pairs.append(
                    {"question": q_val, "think": th_val, "answer": a_val})
            if (i + 1) % 10 == 0:
                print(f"✅ {i + 1} Q&A साफ़ हुए...")
        print(f"✅ कुल {len(cleaned_qa_pairs)} Q&A AI से साफ़ हुए।")
        print(f"   (skip: passage-tasks={skipped_passage}, q/a नहीं मिला={skipped_noqa})")

    # --- चरण 4: शिक्षक मॉडल को मेमोरी से हटाएं ---
    del t_mod, t_tok
    teacher_loaded = False
    torch.cuda.empty_cache()
    import gc
    gc.collect()
else:
    print("\n⚠️ न text chunks मिले, न qa_pairs — शिक्षक चरण skip।")
    print("   (R2 पर datasets/ में फ़ाइले हैं या नहीं, ऊपर की R2 list में जाँचें)")

# --- चरण 5: सभी साफ़ डेटा एक साथ जोड़ें ---
print("\n📦 सभी साफ़ डेटा एक साथ जोड़ रहे हैं...")

qa_samples = []

# AI-cleaned Q&A जोड़ें
for q, th, a in generated_qa:
    qa_samples.append((q, th + "\n" + a))

# cleaned qa_pairs जोड़ें
for qa in cleaned_qa_pairs:
    qa_samples.append((qa["question"], qa["think"] + "\n" + qa["answer"]))

# datasets_v1 SFT (तैयार curated pairs — सीधे, बिना शिक्षक-सफ़ाई)
for u, a in direct_sft:
    qa_samples.append((u, a))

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

print(f"\n📊 कुल ट्रेनिंग उदाहरण: {len(all_samples)}")
print(f"   - पुराने संवाद (replay): {len(replay)}")
print(f"   - तैयार Q&A (qa_pairs): {len(cleaned_qa_pairs)}")
print(f"   - AI-cleaned Q&A (text से): {len(generated_qa)}")
print(f"   - datasets_v1 SFT (सीधे): {len(direct_sft)}")

print("\n📋 पहले 3 Q&A उदाहरण (AI-cleaned):")
for i, (q, th, a) in enumerate(generated_qa[:3]):
    print(f"\n{i + 1}. प्रश्न: {q}")
    print(f"   तर्क: {th}")
    print(f"   उत्तर: {a[:100]}...")

print("\n" + "=" * 60)
print("CELL 2 पूरा हुआ! अब CELL 3 चलाएं।")
print("=" * 60)

# ============================================================
# CELL 3: मॉडल ट्रेनिंग (12 लेयर्स, शुद्ध, बिना नकल — 1 Epoch)
# ============================================================

from transformers import LlamaForCausalLM, PreTrainedTokenizerFast, Trainer, TrainingArguments
from tokenizers import decoders
from datasets import Dataset

SRC_DIR = BASE_MODEL_DIR
OUT_DIR = "./vishtuti-v6.2-candidate"
if os.path.exists(OUT_DIR):
    raise SystemExit("Candidate output already exists; use a clean run to preserve earlier results.")
if not qa_samples:
    raise SystemExit("No usable source Q&A; refusing to train on replay-only data.")

print(f"\n🧠 बेस मॉडल लोड हो रहा है: {SRC_DIR}")

tokenizer = PreTrainedTokenizerFast.from_pretrained(SRC_DIR, local_files_only=True)
tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()
# Legacy tokenizer.json serializes a shorter truncation limit; apply our own context check.
tokenizer.backend_tokenizer.no_truncation()
# pad_token न हो तो eos को ही pad बनाएं ([]*pad में अजीब 0-index टोकन न जाए)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = LlamaForCausalLM.from_pretrained(SRC_DIR, torch_dtype=torch.float32, local_files_only=True)
if model.config.num_hidden_layers != 12:
    raise ValueError("Expected the original 12-layer base model")

max_length = safe_context_length(model, tokenizer)
# Persist the actual supported context instead of the tokenizer sentinel.
tokenizer.model_max_length = max_length
tokenizer.chat_template = CHAT_TEMPLATE
# Fail before training if the saved inference template is not identical to training.
if tokenizer.apply_chat_template(
    [{"role": "user", "content": "नमस्ते"}], tokenize=False, add_generation_prompt=True
) != render_prompt("नमस्ते"):
    raise ValueError("Chat template does not match the training prompt")
train_rows, eval_rows, skipped_rows, provenance = split_features(
    qa_samples, tokenizer, max_length, replay_samples=replay
)
print(f"Context={max_length}; training rows={len(train_rows)}; "
      f"held-out rows={len(eval_rows)}; skipped duplicate/invalid/overlong rows={skipped_rows}; "
      f"source provenance={provenance}")
tok_ds = Dataset.from_list(train_rows)
eval_ds = Dataset.from_list(eval_rows)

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
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tok_ds,
    eval_dataset=eval_ds,
)

print("🏋️ ट्रेनिंग शुरू हो रही है (~2-3 मिनट)...")
trainer.train()
eval_metrics = trainer.evaluate()
import math
if not math.isfinite(float(eval_metrics["eval_loss"])):
    raise ValueError("Held-out evaluation loss is not finite")
print(f"Held-out metrics (not a correctness score): {eval_metrics}")

# सेव करें
final_dir = os.path.join(OUT_DIR, "final-model")
trainer.save_model(final_dir)
tokenizer.save_pretrained(final_dir)

# Release is deliberately not automatic: keep experimental artifacts local
# until held-out metrics and human-reviewed smoke answers have been inspected.
with open(os.path.join(OUT_DIR, "evaluation.json"), "w", encoding="utf-8") as f:
    json.dump({"held_out_metrics": eval_metrics, "train_rows": len(train_rows),
               "held_out_rows": len(eval_rows), "skipped_rows": skipped_rows,
               "context_length": max_length, "status": "candidate_only", **provenance},
              f, ensure_ascii=False, indent=2)
print("Candidate saved locally; no R2 upload or production promotion.")

# ============================================================
# CELL 4: लाइव परीक्षण (8 टेस्ट प्रश्न)
# ============================================================

V6_DIR = final_dir
# Free the training model and optimizer before loading the inference candidate.
del trainer, model
import gc
gc.collect()
torch.cuda.empty_cache()
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

print(f"\n🖥️ डिवाइस: {DEVICE}")

from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import decoders

tokenizer = PreTrainedTokenizerFast.from_pretrained(V6_DIR, local_files_only=True)
tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()
# Legacy tokenizer.json serializes a shorter truncation limit; apply our own context check.
tokenizer.backend_tokenizer.no_truncation()
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = LlamaForCausalLM.from_pretrained(V6_DIR, torch_dtype=DTYPE, local_files_only=True).to(DEVICE).eval()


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

print("\n" + "=" * 70)
print("🕉️ VISHTUTI-PRAGYA v6.2-CANDIDATE smoke परीक्षण")
print("=" * 70 + "\n")

smoke_answers = []
for idx, q in enumerate(test_questions, 1):
    prompt = render_prompt(q)
    if exact_token_ids(prompt, tokenizer) is None:
        smoke_answers.append({"question": q, "status": "tokenizer_roundtrip_failed"})
        print(f"Tokenizer cannot preserve smoke question {idx}; not generating from corrupted input.")
        continue
    inp = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    budget = min(300, safe_context_length(model, tokenizer) - inp["input_ids"].shape[1])
    if budget < 1:
        raise ValueError("No context space left for generation")

    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=budget,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    ans = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).split("### END")[0].strip()

    smoke_answers.append({"question": q, "answer": ans})
    print(f"प्रश्न {idx}: {q}")
    print(f"उत्तर:\n{ans}\n")
    print("-" * 70)

with open(os.path.join(OUT_DIR, "smoke_answers.json"), "w", encoding="utf-8") as f:
    json.dump(smoke_answers, f, ensure_ascii=False, indent=2)
zip_path = shutil.make_archive("vishtuti-v6.2-candidate", "zip", root_dir=".", base_dir=OUT_DIR)
print(f"\nCandidate archive: {zip_path}. Human review required; never treat completion as a pass.")
print("No R2 upload performed.")
