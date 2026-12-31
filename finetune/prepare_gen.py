"""Prepare the Vidur QA generation kernel package (runs in GitHub Actions).

Downloads the Vidur clean text from private R2 via the AWS CLI, chunks it
into passage-sized pieces, embeds the chunks (gzip+base64) into the
generation kernel template, and writes kernel metadata. Prints counts only;
source text is never logged.
"""

import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

TEXT_KEYS = [
    "vidur-niti-clean/vidur_niti_clean.txt",
    "datasets/vidur_niti_clean.txt",
]
OCR_HINDI_KEYS = [
    "vidur-niti-ocr/vidur_niti_ocr_hindi.txt",
    "datasets/vidur_niti_ocr_hindi.txt",
]
OCR_FULL_KEYS = [
    "vidur-niti-ocr/vidur_niti_ocr.txt",
    "datasets/vidur_niti_ocr.txt",
]
OCR_KEYS = [
    "vidur-niti-ocr/vidur_niti_ocr.txt",
    "datasets/vidur_niti_ocr_hindi.txt",
]
PLACEHOLDER = "__EMBEDDED_GEN_PAYLOAD_B64__"
TARGET_CHARS = 900
OVERLAP_CHARS = 120
MAX_CHUNKS = 220


def env(name, default=""):
    return os.environ.get(name, default)


def r2_endpoint_bucket():
    account = env("R2_ACCOUNT_ID").strip()
    bucket = (env("R2_MODEL_BUCKET") or env("R2_BUCKET")).strip()
    access = env("AWS_ACCESS_KEY_ID") or env("R2_ACCESS_KEY_ID") or env("R2_ACCESS_KEY")
    secret = (
        env("AWS_SECRET_ACCESS_KEY")
        or env("R2_SECRET_ACCESS_KEY")
        or env("R2_SECRET_KEY")
    )
    missing = [n for n, v in [
        ("R2_ACCOUNT_ID", account), ("R2 bucket env", bucket),
        ("R2 access key env", access), ("R2 secret env", secret),
    ] if not v]
    if missing:
        raise SystemExit(f"missing R2 environment: {', '.join(missing)}")
    if not re.fullmatch(r"[a-f0-9]{32}", account):
        raise SystemExit("R2_ACCOUNT_ID is not a 32-hex account id")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket):
        raise SystemExit("R2 bucket name is invalid")
    return f"https://{account}.r2.cloudflarestorage.com", bucket


def aws_get(endpoint, bucket, key):
    env2 = dict(os.environ, AWS_MAX_ATTEMPTS="1", AWS_PAGER="",
                AWS_DEFAULT_REGION="auto")
    with tempfile.NamedTemporaryFile(delete=False) as fh:
        tmp = fh.name
    try:
        result = subprocess.run(
            ["aws", "s3api", "get-object", "--bucket", bucket, "--key", key,
             tmp, "--endpoint-url", endpoint, "--output", "json",
             "--no-cli-pager"],
            env=env2, capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            with open(tmp, "rb") as f:
                return f.read(), ""
        tail = (result.stderr or "").strip().splitlines()
        return None, (tail[-1][:160] if tail else f"rc{result.returncode}")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def download_first(endpoint, bucket, keys):
    errors = []
    for key in keys:
        body, err = aws_get(endpoint, bucket, key)
        if body is not None:
            return key, body, errors
        errors.append(f"{key} -> {err}")
    return None, None, errors


def _split_long(text, target):
    pieces = re.split(r"(?<=[।.!?])\s+", text)
    out, cur = [], ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if len(cur) + len(piece) + 1 <= target:
            cur = f"{cur} {piece}" if cur else piece
        else:
            if cur:
                out.append(cur)
            cur = piece
    if cur:
        out.append(cur)
    return out


def chunk_text(text, target=TARGET_CHARS, overlap=OVERLAP_CHARS):
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    units = []
    for p in paras:
        if len(p) > target + 300:
            units.extend(_split_long(p, target))
        else:
            units.append(p)
    chunks, cur = [], ""
    for unit in units:
        if not cur:
            cur = unit
        elif len(cur) + len(unit) + 1 <= target:
            cur = f"{cur}\n{unit}"
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if len(cur) > overlap else ""
            cut = tail.find(" ")
            tail = tail[cut + 1:] if cut > 0 else tail
            cur = f"{tail}\n{unit}" if tail else unit
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if len(c) >= 200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-model", default=env("TEACHER_MODEL", "Qwen/Qwen3-4B"))
    ap.add_argument("--owner", default=env("KAGGLE_OWNER", "nasven"))
    ap.add_argument("--out-dir", default="kaggle-genqa-package")
    ap.add_argument("--reports-dir", default="genqa-reports")
    ap.add_argument("--max-chunks", type=int, default=int(env("MAX_CHUNKS", str(MAX_CHUNKS))))
    ap.add_argument("--skip-chunks", type=int, default=int(env("SKIP_CHUNKS", "0")))
    ap.add_argument(
        "--template",
        default=os.path.join(os.path.dirname(__file__), "gen_qa_kernel.py"),
    )
    args = ap.parse_args()

    endpoint, bucket = r2_endpoint_bucket()
    all_chunks = []  # list of (source_key, chunk) in deterministic order
    per_source = {}
    all_errors = []
    for label, keys in (
        ("clean", TEXT_KEYS),
        ("ocr_hindi", OCR_HINDI_KEYS),
        ("ocr", OCR_FULL_KEYS),
    ):
        skey, sraw, serrs = download_first(endpoint, bucket, keys)
        all_errors += serrs
        if sraw is None:
            print(f"{label} source unavailable: {serrs}", flush=True)
            continue
        stext = sraw.decode("utf-8", errors="strict")
        schunks = chunk_text(stext)
        per_source[label] = {
            "key": skey,
            "chars": len(stext),
            "chunks": len(schunks),
            "sha256": hashlib.sha256(sraw).hexdigest(),
        }
        all_chunks.extend((skey, c) for c in schunks)
    if not all_chunks:
        raise SystemExit(f"Vidur text not found in R2; tried: {'; '.join(all_errors)}")
    total_available = len(all_chunks)
    taken = all_chunks[args.skip_chunks : args.skip_chunks + args.max_chunks]
    chunks = [c for _k, c in taken]
    chunk_sources = [k for k, _c in taken]
    if not chunks:
        raise SystemExit("no usable text chunks in selected range")
    source_key = ",".join(sorted(set(chunk_sources)))
    raw = b"\n".join(c.encode("utf-8") for c in chunks)
    text = "\n".join(chunks)

    chunks_sha = hashlib.sha256("\n".join(chunks).encode("utf-8")).hexdigest()
    payload = {
        "schema": "vishtuti-vidur-gen-payload-v1",
        "teacher_model": args.teacher_model,
        "source_key": source_key,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "chunks_sha256": chunks_sha,
        "chunks": chunks,
        "chunk_sources": chunk_sources,
        "sources": per_source,
    }
    payload_bytes = json.dumps(
        payload, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    embedded = base64.b64encode(
        gzip.compress(payload_bytes, mtime=0)
    ).decode("ascii")

    with open(args.template, "r", encoding="utf-8") as f:
        template_text = f.read()
    if PLACEHOLDER not in template_text:
        raise SystemExit(f"template missing placeholder {PLACEHOLDER}")
    kernel_text = template_text.replace(PLACEHOLDER, embedded)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.reports_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "kernel.py"), "w", encoding="utf-8") as f:
        f.write(kernel_text)

    kernel_ref = f"{args.owner}/vishtuti-qwen-genqa"
    metadata = {
        "id": kernel_ref,
        "title": "vishtuti-qwen-genqa",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(
        os.path.join(args.out_dir, "kernel-metadata.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    report = {
        "schema": "vishtuti-vidur-gen-prepare-report-v1",
        "kernel_ref": kernel_ref,
        "teacher_model": args.teacher_model,
        "source_key": source_key,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_chars": len(text),
        "chunk_count": len(chunks),
        "total_chunks_available": total_available,
        "skip_chunks": args.skip_chunks,
        "sources": per_source,
        "chunks_sha256": chunks_sha,
        "embedded_b64_bytes": len(embedded),
        "source_commit": env("GITHUB_SHA"),
        "accelerator": "NvidiaTeslaT4",
        "timeout_seconds": int(env("TIMEOUT_SECONDS", "7200") or 7200),
        "mode": "submit",
        "training_requested": True,
        "production_approved": False,
    }
    with open(
        os.path.join(args.reports_dir, "prepare-report.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
    with open(
        os.path.join(args.reports_dir, "run-request.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)

    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
