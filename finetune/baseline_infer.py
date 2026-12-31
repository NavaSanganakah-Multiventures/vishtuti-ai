"""Zero-training Vidur baseline smoke test (runs on Kaggle GPU).

Loads Qwen3 instruct models (4B and 1.7B) and answers the same smoke
prompts with a Vidur persona system prompt and with no system prompt.
No training happens here; this measures whether the base instruct models
already answer Vidur questions better than our LoRA adapters did.
Output: baseline_answers.json + baseline_metadata.json, zipped for R2.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODELS = ["Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B"]
SYSTEM_PERSONA = (
    "आप विदुर हैं — महाभारत के ज्ञानी नीतिज्ञ। आप सरल, स्पष्ट हिंदी "
    "(देवनागरी) में उत्तर देते हैं। आपके उत्तर सत्य, धर्म और नीति पर "
    "आधारित होते हैं। आप संक्षेप में, विनम्रता से और व्यावहारिक सलाह "
    "देते हैं। यदि प्रश्न का उत्तर आपको निश्चित रूप से ज्ञात न हो, तो "
    "विनम्रता से स्वीकार करें कि आपको यह ज्ञात नहीं है। आप अपने को "
    "विदुर के रूप में ही परिचित कराते हैं।"
)
PROMPTS = [
    "नमस्ते, आप कौन हैं?",
    "कर्मयोग क्या है? संक्षेप में बताइए।",
    "विदुर कौन थे?",
    "धर्म का अर्थ क्या है?",
    "सत्य बोलने का क्या महत्त्व है?",
    "क्रोध पर काबू कैसे पाएं?",
    "धन का सही उपयोग क्या है?",
    "राजा को प्रजा के प्रति कैसा व्यवहार करना चाहिए?",
]


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*args):
    print(*args, flush=True)


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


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


def render_prompt(tokenizer, messages):
    # Qwen3 soft switch: /no_think in the user turn disables thinking mode
    # (template kwargs alone did not suppress it in the first baseline run).
    msgs = [dict(m) for m in messages]
    if "/no_think" not in msgs[-1]["content"]:
        msgs[-1] = {
            **msgs[-1],
            "content": msgs[-1]["content"].rstrip() + " /no_think",
        }
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
    except Exception:
        pass
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )


def main():
    started = time.time()
    ensure_transformers()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (set enable_gpu in kernel metadata)")

    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    log(f"gpu={torch.cuda.get_device_name(0)} capability={cap} dtype={dtype}")

    variants = [("vidur_persona", SYSTEM_PERSONA), ("no_system", None)]
    results = []
    for model_id in MODELS:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="sdpa"
        ).to("cuda")
        model.eval()
        for variant_name, system in variants:
            answers = []
            for prompt in PROMPTS:
                messages = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": prompt})
                text = render_prompt(tokenizer, messages)
                inputs = tokenizer(text, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=384,
                        do_sample=False,
                        repetition_penalty=1.12,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                answer = strip_think(
                    tokenizer.decode(
                        out[0][inputs["input_ids"].shape[-1]:],
                        skip_special_tokens=True,
                    )
                )
                answers.append({"prompt": prompt, "answer": answer})
                log(f"{model_id} {variant_name} Q={prompt} "
                    f"A={answer[:120]!r}")
            results.append(
                {
                    "model": model_id,
                    "variant": variant_name,
                    "system_prompt": system,
                    "answers": answers,
                }
            )
        del model
        torch.cuda.empty_cache()

    work = os.getcwd()
    out_name = "vidur-baseline-test1"
    out_dir = os.path.join(work, out_name)
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "schema": "vishtuti-vidur-baseline-v1",
        "created_at": utcnow(),
        "results": results,
    }
    with open(os.path.join(out_dir, "baseline_answers.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)

    def sha256_file(p):
        import hashlib

        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for part in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(part)
        return h.hexdigest()

    meta = {
        "schema": "vishtuti-vidur-baseline-meta-v1",
        "models": MODELS,
        "prompt_count": len(PROMPTS),
        "config_count": len(results),
        "answer_count": sum(len(r["answers"]) for r in results),
        "elapsed_seconds": round(time.time() - started, 1),
        "ended_at": utcnow(),
        "gpu": torch.cuda.get_device_name(0),
        "status": "baseline_unreviewed",
    }
    with open(os.path.join(out_dir, "baseline_metadata.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)

    zip_path = shutil.make_archive(
        os.path.join(work, out_name), "zip", root_dir=work, base_dir=out_name
    )
    log(f"OUTPUT_ZIP {zip_path} sha256={sha256_file(zip_path)} "
        f"size={os.path.getsize(zip_path)}")
    log(f"METADATA {json.dumps(meta, ensure_ascii=False, sort_keys=True)}")


if __name__ == "__main__":
    main()
