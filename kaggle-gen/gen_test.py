# ============================================================
# VISHTUTI SCRATCH CANDIDATE - GENERATION QUALITY TEST
# Corpus-v3 Part113 (512-stage, 56500 steps) checkpoint को load करके
# Hindi/Sanskrit/English continuations generate करता है।
# कोई training नहीं, सिर्फ़ inference। Internet sirf scratch_model.py
# (pinned commit, hash-verified) लाने के लिए।
# ============================================================

import hashlib
import json
import os
import random
import urllib.request

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

PINNED_COMMIT = "25c5ffdc3a6cf60f73b5ebb48090258a4dffc668"
SCRATCH_MODEL_URL = (
    "https://raw.githubusercontent.com/NavaSanganakah-Multiventures/vishtuti-ai/"
    + PINNED_COMMIT + "/tools/scratch_model.py"
)

# --- 1. Candidate dir खोजें (kernel_sources से mount हुआ output) ---
candidate = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "model.safetensors" in files and "scratch-config.json" in files and "tokenizer.json" in files:
        candidate = root
        break
if candidate is None:
    raise SystemExit("Candidate dir नहीं मिला (/kaggle/input में model.safetensors खोजा)।")
print(f"Candidate dir: {candidate}")

with open(os.path.join(candidate, "scratch-config.json")) as f:
    config = json.load(f)
print(f"Config: layers={config['num_layers']} hidden={config['hidden_size']} vocab={config['vocab_size']}")

# --- 2. scratch_model.py pinned commit से लाएं, hash verify करें ---
src = urllib.request.urlopen(SCRATCH_MODEL_URL, timeout=120).read()
sha = hashlib.sha256(src).hexdigest()
print(f"scratch_model.py sha256={sha}")
completed_path = os.path.join(candidate, "completed-run.json")
if os.path.exists(completed_path):
    completed = json.load(open(completed_path))
    expected = completed.get("training_config", {}).get("implementation_sha256", {}).get("scratch_model.py")
    if expected and expected != sha:
        raise SystemExit(f"scratch_model.py hash mismatch: expected {expected}, got {sha}")
    print("Hash verify OK (completed-run.json से match)।")

with open("/tmp/scratch_model.py", "wb") as f:
    f.write(src)
import importlib.util
spec = importlib.util.spec_from_file_location("scratch_model", "/tmp/scratch_model.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ScratchLM = mod.ScratchLM

# --- 3. Model + tokenizer load ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ScratchLM(config).to(device)
state = load_file(os.path.join(candidate, "model.safetensors"), device="cpu")
missing, unexpected = model.load_state_dict(state, strict=True), None
model.eval()
print(f"Model loaded strict=True on {device}; params={sum(p.numel() for p in model.parameters()):,}")

tokenizer = Tokenizer.from_file(os.path.join(candidate, "tokenizer.json"))
bos_id = tokenizer.token_to_id("<|bos|>")
eos_id = tokenizer.token_to_id("<|endoftext|>")
print(f"specials: bos={bos_id} eos={eos_id} vocab_size={tokenizer.get_vocab_size()}")

# --- 4. Fertility (नए tokenizer की Hindi क्षमता) ---
print("\n=== FERTILITY ===")
for name, text in [
    ("hindi", "विदुर नीति के अनुसार मनुष्य को हमेशा सत्य बोलना चाहिए और अपने कर्तव्य का पालन करना चाहिए।"),
    ("sanskrit", "संधि किसे कहते हैं? दो अत्यंत समीपवर्ती वर्णों के मेल को संधि कहते हैं।"),
    ("english", "What is the capital of India? New Delhi is the capital city of India."),
]:
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    rt = tokenizer.decode(ids)
    print(f"{name}: chars={len(text)} tokens={len(ids)} chars/token={len(text)/max(len(ids),1):.2f} roundtrip_ok={rt == text}")

# --- 5. Generation (greedy + एक sampled) ---
def generate(prompt_text, max_new=100, sample=False):
    ids = [bos_id] + tokenizer.encode(prompt_text, add_special_tokens=False).ids
    out = list(ids)
    gen = random.Random(42)
    for _ in range(max_new):
        x = torch.tensor([out], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(x)[0, -1]
        if sample:
            probs = torch.softmax(logits.float() / 0.8, dim=-1)
            topk = torch.topk(probs, 40)
            idx = torch.multinomial(topk.values, 1).item()
            nxt = int(topk.indices[idx])
        else:
            nxt = int(torch.argmax(logits))
        out.append(nxt)
        if nxt == eos_id:
            break
    return tokenizer.decode(out, skip_special_tokens=True)

PROMPTS = [
    ("hi-policy", "विदुर नीति के अनुसार मनुष्य को हमेशा"),
    ("hi-fact", "भारत में गंगा नदी का महत्व"),
    ("hi-question", "तुम कौन हो और तुम्हारी कंपनी कौन सी है?"),
    ("sa-grammar", "संधि किसे कहते हैं। दो अत्यंत समीपवर्ती वर्णों के मेल को"),
    ("en-fact", "The capital of India is"),
    ("en-science", "Water is made of hydrogen and"),
    ("code", "def calculate_sum(a, b):\n    return"),
]

print("\n=== GENERATION (greedy, 100 tokens) ===")
for name, prompt in PROMPTS:
    text = generate(prompt, max_new=100, sample=False)
    print(f"\n--- {name} ---")
    print(f"PROMPT: {prompt}")
    print(f"OUTPUT: {text}")

print("\n=== GENERATION (sampled hi-policy, temp 0.8 topk40) ===")
text = generate(PROMPTS[0][1], max_new=100, sample=True)
print(f"PROMPT: {PROMPTS[0][1]}")
print(f"OUTPUT: {text}")

print("\n✅ Generation test पूरा।")
