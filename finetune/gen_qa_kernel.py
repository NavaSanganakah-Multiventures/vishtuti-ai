"""Vidur QA generation kernel (runs on Kaggle GPU).

Loads the teacher instruct model, reads embedded Vidur text chunks, and
generates two Hindi QA pairs per chunk in a fixed format. Output:
candidates.jsonl + generation_metadata.json, zipped for archive to R2.
Candidates are unreviewed model output; curation happens before training.
"""

import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

EMBEDDED_GEN_PAYLOAD_B64 = "__EMBEDDED_GEN_PAYLOAD_B64__"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FEWSHOT = """उदाहरण 1
गद्यांश: विदुर ने कहा कि मनुष्य को धर्म के मार्ग पर चलना चाहिए। जो व्यक्ति सत्य बोलता है और दूसरों की भलाई करता है, वह सुख पाता है।
प्रश्न: विदुर के अनुसार सुख कैसे प्राप्त होता है?
उत्तर: सत्य बोलने और दूसरों की भलाई करने से सुख प्राप्त होता है।

उदाहरण 2
गद्यांश: कर्मयोग का अर्थ है फल की इच्छा किए बिना अपना कर्तव्य निभाना। जो व्यक्ति अपने काम को ईश्वर को अर्पित करके करता है, उसे चिंता नहीं सताती।
प्रश्न: कर्मयोग से क्या तात्पर्य है?
उत्तर: फल की इच्छा किए बिना अपने कर्तव्य का पालन करना कर्मयोग है।
"""


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*args):
    print(*args, flush=True)


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_qa(text):
    text = strip_think(text)
    pairs = []
    for m in re.finditer(r"प्रश्न:\s*(.+?)\nउत्तर:\s*(.+?)(?=\nप्रश्न:|\Z)", text, re.S):
        q = " ".join(m.group(1).split())
        a = " ".join(m.group(2).split())
        if len(q) < 8 or len(a) < 15:
            continue
        if a.startswith("प्रश्न:") or q.startswith("उत्तर:"):
            continue
        pairs.append((q, a))
    return pairs


def chunk_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_transformers():
    try:
        import transformers

        def vtup(v):
            parts = []
            for tok in v.split(".")[:3]:
                digits = "".join(c for c in tok if c.isdigit())
                parts.append(int(digits) if digits else 0)
            return tuple(parts)

        if vtup(transformers.__version__) >= (4, 51, 0):
            return
    except ImportError:
        pass
    log("installing transformers>=4.51 for Kaggle image ...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51"]
    )


def build_prompt(tokenizer, chunk):
    user = (
        FEWSHOT
        + "\nअब इसी शैली में नीचे दिए गए गद्यांश से ठीक 2 प्रश्न-उत्तर बनाइए। "
        + "प्रश्न गद्यांश पर आधारित हों और उत्तर संक्षेप में, स्पष्ट हिंदी में दें। "
        + "प्रश्न: से शुरू करके ठीक 2 जोड़े दीजिए, उसके बाद रुक जाइए। /no_think\n\n"
        + f"गद्यांश: {chunk}"
    )
    messages = [{"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
    except Exception:
        pass
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def main():
    started = time.time()
    ensure_transformers()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (set enable_gpu in kernel metadata)")

    payload = json.loads(
        gzip.decompress(base64.b64decode(EMBEDDED_GEN_PAYLOAD_B64))
    )
    teacher = payload["teacher_model"]
    chunks = payload["chunks"]
    joined_sha = hashlib.sha256("\n".join(chunks).encode("utf-8")).hexdigest()
    if joined_sha != payload["chunks_sha256"]:
        raise RuntimeError("embedded chunks sha mismatch")
    log(f"teacher={teacher} chunks={len(chunks)} source={payload.get('source_key')}")

    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(teacher)
    model = AutoModelForCausalLM.from_pretrained(
        teacher, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()

    records = []
    parse_failures = 0
    for idx, chunk in enumerate(chunks):
        prompt = build_prompt(tokenizer, chunk)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        torch.manual_seed(1234 + idx)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(
            out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        if idx == 0:
            log(f"SAMPLE0 {text[:600]!r}")
        pairs = parse_qa(text)
        if not pairs:
            parse_failures += 1
        csha = chunk_sha(chunk)[:16]
        chunk_sources = payload.get("chunk_sources") or []
        for q, a in pairs[:2]:
            records.append(
                {"question": q, "answer": a, "chunk_index": idx,
                 "chunk_sha256": csha,
                 "source_key": chunk_sources[idx] if idx < len(chunk_sources) else None}
            )
        if (idx + 1) % 25 == 0:
            log(f"progress {idx + 1}/{len(chunks)} candidates={len(records)}")

    work = os.getcwd()
    out_name = "vidur-qa-candidates-v1"
    out_dir = os.path.join(work, out_name)
    os.makedirs(out_dir, exist_ok=True)
    cand_path = os.path.join(out_dir, "candidates.jsonl")
    with open(cand_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    def sha256_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for part in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(part)
        return h.hexdigest()

    meta = {
        "schema": "vishtuti-vidur-qa-generation-v1",
        "teacher_model": teacher,
        "source_key": payload.get("source_key"),
        "source_sha256": payload.get("source_sha256"),
        "chunks_sha256": joined_sha,
        "chunk_count": len(chunks),
        "candidate_count": len(records),
        "parse_failures": parse_failures,
        "candidates_sha256": sha256_file(cand_path),
        "elapsed_seconds": round(time.time() - started, 1),
        "ended_at": utcnow(),
        "status": "candidates_unreviewed",
    }
    with open(os.path.join(out_dir, "generation_metadata.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)

    zip_path = shutil.make_archive(
        os.path.join(work, out_name), "zip", root_dir=work, base_dir=out_name
    )
    log(f"OUTPUT_ZIP {zip_path} sha256={sha256_file(zip_path)} "
        f"size={os.path.getsize(zip_path)}")
    log(f"METADATA {json.dumps(meta, ensure_ascii=False, sort_keys=True)}")
    if not records:
        raise RuntimeError("no QA candidates generated")


if __name__ == "__main__":
    main()
