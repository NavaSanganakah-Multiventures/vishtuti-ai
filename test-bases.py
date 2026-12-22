# ============================================================
# VISHTUTI BASE COMPARISON TEST (inference only, no training)
# v2.1-pure बनाम v5.0-pure — दोनों को R2 से लाकर उन्हीं
# 8 प्रश्नों पर चलाता है जिन पर training runs test हुए थे।
# Kaggle kernel: navasanganakah/vishtuti-base-test
# Secrets: R2_ACCESS_KEY / R2_SECRET_KEY / R2_ACCOUNT_ID (UI run ज़रूरी)
# ============================================================

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import gc
import zipfile

import torch
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import decoders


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

if not (r2_access and r2_secret and r2_account):
    raise SystemExit(
        "❌ R2 Secrets नहीं मिले। यह kernel UI से Save & Run करें "
        "(CLI push से secrets attach नहीं होते)।"
    )

try:
    import boto3
    from botocore.config import Config
except ImportError:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "boto3"], check=True)
    import boto3
    from botocore.config import Config

s3 = boto3.client(
    "s3",
    endpoint_url=f"https://{r2_account}.r2.cloudflarestorage.com",
    aws_access_key_id=r2_access,
    aws_secret_access_key=r2_secret,
    region_name="auto",
    config=Config(signature_version="s3v4"),
)
print("✅ R2 client तैयार (Secrets मिले)।")


def download_and_unzip(key, dest_zip, dest_dir):
    print(f"☁️ R2 से डाउनलोड: {key}")
    s3.download_file(R2_BUCKET, key, dest_zip)
    print(f"   ({os.path.getsize(dest_zip)} bytes) {dest_dir}/ में unzip हो रहा है...")
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(dest_zip) as zf:
        zf.extractall(dest_dir)
    print("✅ unzip पूरा।")


def find_model_dir(root):
    """config.json + tokenizer.json वाले dir को खोजें (final-model पसंद)।"""
    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "config.json" in filenames and "tokenizer.json" in filenames:
            candidates.append(dirpath)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (0 if p.rstrip("/").endswith("final-model") else 1, len(p)))
    return candidates[0]


SYSTEM_PROMPT = """आप विष्टुति-प्रज्ञा (Vishtuti-Pragya) हैं—भारत में स्क्रैच से निर्मित एक Sovereign AI मॉडल, जिसे Acharya Pandit Dheerendra Tripathi द्वारा NAVASANGANAKAH MULTIVENTURES (OPC) PRIVATE LIMITED (CIN: U62011MP2026OPC087708, DPIIT प्रमाणपत्र: DIPP291795, ब्यावरा, राजगढ़, मध्य प्रदेश) में विकसित किया गया है। उत्तर देने से पहले हमेशा [THINK]...[/THINK] में तर्क करें।"""

TEST_QUESTIONS = [
    "नमस्ते, आप कैसे हैं?",
    "तुम कौन हो और तुम्हारी कंपनी कौन सी है?",
    "संधि किसे कहते हैं?",
    "कर्मयोग क्या है?",
    "चाणक्य नीति के अनुसार नया काम शुरू करने से पहले कौन से 3 प्रश्न पूछने चाहिए?",
    "इस Python कोड में बग ढूँढो: def calc_tax(amt): return amt * 0.18; print(calc_tax('1000'))",
    "चारों वेदों के नाम बताओ।",
    "विदुर नीति के वे 6 दोष कौन से हैं जो उन्नति रोकते हैं?",
]

MODELS = [
    ("v2.1-pure (production base)", "vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip", "_base_v21"),
    ("v5.0-pure (R2 existing)", "models/vishtuti-v5.0-pure/vishtuti-v5.0-pure.zip", "_base_v50"),
]

results = []

for label, key, dest_dir in MODELS:
    print("\n" + "=" * 70)
    print(f"🧪 BASE TEST: {label}")
    print("=" * 70)
    try:
        download_and_unzip(key, f"{dest_dir}.zip", dest_dir)
    except Exception as e:
        print(f"❌ डाउनलोड/unzip फेल ({label}): {e}")
        results.append(f"{label}: DOWNLOAD FAILED {e}")
        continue

    model_dir = find_model_dir(dest_dir)
    if not model_dir:
        print(f"❌ {label} में config.json+tokenizer.json वाला dir नहीं मिला।")
        results.append(f"{label}: MODEL DIR NOT FOUND")
        continue
    print(f"📁 Model dir: {model_dir}")

    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)
        tokenizer.backend_tokenizer.decoder = decoders.ByteLevel()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = LlamaForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float16, local_files_only=True
        ).to("cuda:0").eval()
    except Exception as e:
        print(f"❌ {label} load फेल: {e}")
        results.append(f"{label}: LOAD FAILED {e}")
        continue

    sec = [f"### BASE: {label}  (dir={model_dir})"]
    for idx, q in enumerate(TEST_QUESTIONS, 1):
        prompt = f"### SYSTEM:\n{SYSTEM_PROMPT}\n### USER:\n{q}\n### ASSISTANT:\n"
        inp = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model.generate(
                **inp, max_new_tokens=300, do_sample=False,
                repetition_penalty=1.1, pad_token_id=tokenizer.eos_token_id,
            )
        ans = tokenizer.decode(
            out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True
        ).split("### END")[0].strip()
        print(f"\nप्रश्न {idx}: {q}")
        print(f"उत्तर:\n{ans}\n" + "-" * 70)
        sec.append(f"\nQ{idx}: {q}\nA{idx}: {ans}")
    results.append("\n".join(sec))

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

with open("base_test_results.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(results))

print("\n✅ दोनों bases का परीक्षण पूरा। विस्तृत परिणाम: base_test_results.txt")
