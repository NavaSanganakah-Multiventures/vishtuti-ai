"""Live serving test kernel (runs on Kaggle GPU).

Embeds serving/app.py (injected by prepare_live.py), loads Qwen3-4B
instruct, starts the real FastAPI server on localhost, exercises
/health and /v1/chat/completions over HTTP (including one streaming
request), and saves the transcript for archive to R2. This proves the
launch-config endpoint works on GPU with the real model; Kaggle itself
cannot host a persistent public API.
"""

import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.request
from datetime import datetime, timezone

EMBEDDED_APP_B64 = "__EMBEDDED_APP_B64__"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
BASE_URL = "http://127.0.0.1:8000"


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*args):
    print(*args, flush=True)


def http_json(path, payload=None, timeout=600):
    if payload is None:
        req = urllib.request.Request(BASE_URL + path, method="GET")
    else:
        req = urllib.request.Request(
            BASE_URL + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    started = time.time()
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q",
         "fastapi", "uvicorn[standard]", "httpx"]
    )
    os.environ["MODEL_ID"] = "Qwen/Qwen3-4B"
    os.environ["LOAD_MODEL_ON_STARTUP"] = "0"
    source = gzip.decompress(base64.b64decode(EMBEDDED_APP_B64)).decode("utf-8")
    module = types.ModuleType("serving_app")
    module.__file__ = "serving_app_embedded.py"
    exec(compile(source, "serving/app.py", "exec"), module.__dict__)
    log(f"loaded embedded serving app, model={module.MODEL_ID}")
    module.load_model()
    log("model loaded")

    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(module.app, host="127.0.0.1", port=8000,
                       log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    health = None
    for _ in range(60):
        try:
            health = http_json("/health", timeout=10)
            break
        except Exception:
            time.sleep(5)
    if not health or not health.get("model_loaded"):
        raise RuntimeError(f"server did not become healthy: {health}")
    log(f"HEALTH {health}")

    answers = []
    for prompt in PROMPTS:
        body = http_json(
            "/v1/chat/completions",
            {
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 384,
            },
        )
        content = body["choices"][0]["message"]["content"]
        answers.append({"prompt": prompt, "answer": content})
        log(f"Q={prompt} A={content[:160]!r}")

    stream_req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": "Qwen/Qwen3-4B",
                "messages": [{"role": "user", "content": PROMPTS[0]}],
                "temperature": 0.7,
                "max_tokens": 128,
                "stream": True,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(stream_req, timeout=600) as resp:
        stream_text = resp.read().decode("utf-8")
    stream_parts = []
    for line in stream_text.splitlines():
        if line.startswith("data: ") and "[DONE]" not in line:
            chunk = json.loads(line[len("data: "):])
            stream_parts.append(chunk["choices"][0]["delta"].get("content", ""))
    stream_joined = "".join(stream_parts)
    stream_ok = bool(stream_joined.strip()) and "[DONE]" in stream_text
    log(f"STREAM_OK {stream_ok} text={stream_joined[:160]!r}")

    server.should_exit = True
    thread.join(timeout=30)

    work = os.getcwd()
    out_name = "vidur-live-test1"
    out_dir = os.path.join(work, out_name)
    os.makedirs(out_dir, exist_ok=True)
    transcript = {
        "schema": "vishtuti-vidur-live-test-v1",
        "created_at": utcnow(),
        "model": "Qwen/Qwen3-4B",
        "health": health,
        "answers": answers,
        "stream_ok": stream_ok,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(out_dir, "live_transcript.json"), "w",
              encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2, sort_keys=True)

    def sha256_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for part in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(part)
        return h.hexdigest()

    zip_path = shutil.make_archive(
        os.path.join(work, out_name), "zip", root_dir=work, base_dir=out_name
    )
    log(f"OUTPUT_ZIP {zip_path} sha256={sha256_file(zip_path)} "
        f"size={os.path.getsize(zip_path)}")
    log(f"LIVE_OK answers={len(answers)} stream_ok={stream_ok}")


if __name__ == "__main__":
    main()
