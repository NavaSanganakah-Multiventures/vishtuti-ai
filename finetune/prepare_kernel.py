"""Prepare the Qwen fine-tune Kaggle kernel package (runs in GitHub Actions).

Downloads the Vidur SFT + auto-QA JSONL files from private R2 (credentials
only via environment), converts records to single-turn chat messages
(question -> user, answer -> assistant; the `think` field is dropped for a
launch chatbot), deduplicates, splits a deterministic held-out eval set,
embeds the result (gzip+base64) into the kernel script template, and writes
kernel metadata. Prints counts only; training text is never logged.
"""

import argparse
import base64
import gzip
import hashlib
import json
import os
import sys

SFT_KEYS = [
    "datasets_v1/01_vidur_niti_sft.jsonl",
    "vidur-niti-sft/01_vidur_niti_sft.jsonl",
    "datasets/vidur_niti_sft_v1.jsonl",
]
AUTO_QA_KEYS = [
    "datasets/vidur_niti_auto_qa.jsonl",
    "vidur-niti-qa/vidur_niti_auto_qa.jsonl",
    "vidur-niti-qa/auto_qa.jsonl",
]
PLACEHOLDER = "__EMBEDDED_PAYLOAD_B64__"


def env(name, default=""):
    return os.environ.get(name, default)


def r2_client():
    import boto3

    account = env("R2_ACCOUNT_ID")
    bucket = env("R2_MODEL_BUCKET") or env("R2_BUCKET")
    key_id = env("AWS_ACCESS_KEY_ID") or env("R2_ACCESS_KEY_ID") or env("R2_ACCESS_KEY")
    secret = (
        env("AWS_SECRET_ACCESS_KEY")
        or env("R2_SECRET_ACCESS_KEY")
        or env("R2_SECRET_KEY")
    )
    missing = [n for n, v in [
        ("R2_ACCOUNT_ID", account), ("R2 bucket env", bucket),
        ("R2 access key env", key_id), ("R2 secret env", secret),
    ] if not v]
    if missing:
        raise SystemExit(f"missing R2 environment: {', '.join(missing)}")
    client = boto3.client(
        "s3",
        endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        region_name="auto",
    )
    return client, bucket


def download_first(client, bucket, keys):
    tried = []
    for key in keys:
        tried.append(key)
        try:
            body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
            return key, body
        except Exception:
            continue
    return None, None


def load_records(raw):
    text = raw.decode("utf-8", errors="strict")
    records = []
    stripped = text.strip()
    if stripped.startswith("["):
        arr = json.loads(stripped)
        if isinstance(arr, list):
            records = [r for r in arr if isinstance(r, dict)]
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                if isinstance(rec.get("data"), list):
                    records.extend(r for r in rec["data"] if isinstance(r, dict))
                elif isinstance(rec.get("qa_pairs"), list):
                    records.extend(
                        r for r in rec["qa_pairs"] if isinstance(r, dict)
                    )
                else:
                    records.append(rec)
    return records


def first(rec, keys):
    for k in keys:
        v = rec.get(k)
        if v:
            return str(v).strip()
    return ""


def to_messages(rec):
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        users = [str(m.get("content", "")).strip() for m in msgs
                 if isinstance(m, dict) and m.get("role") == "user"
                 and m.get("content")]
        answers = [str(m.get("content", "")).strip() for m in msgs
                   if isinstance(m, dict) and m.get("role") == "assistant"
                   and m.get("content")]
        if users and answers:
            return {"messages": [
                {"role": "user", "content": users[-1]},
                {"role": "assistant", "content": answers[-1]},
            ]}
        return None
    q = first(rec, ["question", "Question", "Q", "question_text", "query",
                    "user", "प्रश्न", "सवाल"])
    a = first(rec, ["answer", "Answer", "A", "answer_text", "response",
                    "assistant", "उत्तर", "जवाब"])
    if q and a and len(q) > 3 and len(a) > 3:
        return {"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]}
    return None


def norm_q(item):
    q = item["messages"][0]["content"].lower()
    return " ".join(q.split())


def canonical_sha256(items):
    lines = "".join(
        json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=env("BASE_MODEL", "Qwen/Qwen3-1.7B-Base"))
    ap.add_argument("--owner", default=env("KAGGLE_OWNER", "nasven"))
    ap.add_argument("--out-dir", default="kaggle-qwen-package")
    ap.add_argument("--reports-dir", default="qwen-reports")
    ap.add_argument(
        "--template", default=os.path.join(os.path.dirname(__file__), "qwen_train.py")
    )
    args = ap.parse_args()

    client, bucket = r2_client()
    sft_key, sft_raw = download_first(client, bucket, SFT_KEYS)
    if sft_raw is None:
        raise SystemExit(f"SFT file not found in R2 bucket; tried: {SFT_KEYS}")
    auto_key, auto_raw = download_first(client, bucket, AUTO_QA_KEYS)

    items = []
    seen = set()
    stats = {}
    for label, raw in (("sft", sft_raw), ("auto_qa", auto_raw)):
        if raw is None:
            stats[label] = {"records": 0, "usable": 0, "key": None}
            continue
        records = load_records(raw)
        usable = 0
        for rec in records:
            item = to_messages(rec)
            if item is None:
                continue
            key = norm_q(item)
            if key in seen:
                continue
            seen.add(key)
            items.append(item)
            usable += 1
        stats[label] = {
            "records": len(records),
            "usable": usable,
            "key": sft_key if label == "sft" else auto_key,
        }
    if not items:
        raise SystemExit("no usable chat examples after conversion")

    ordered = sorted(
        items, key=lambda x: hashlib.sha256(norm_q(x).encode("utf-8")).hexdigest()
    )
    eval_items = [
        x for x in ordered
        if int(hashlib.sha256(norm_q(x).encode("utf-8")).hexdigest()[:2], 16) % 10 == 0
    ]
    if len(eval_items) < 3:
        eval_items = ordered[:3]
    eval_set = {id(x) for x in eval_items}
    train_items = [x for x in items if id(x) not in eval_set]
    dataset_sha = canonical_sha256(train_items + eval_items)

    payload = {
        "schema": "vishtuti-qwen-sft-payload-v1",
        "base_model": args.base_model,
        "dataset_sha256": dataset_sha,
        "train": train_items,
        "eval": eval_items,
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

    kernel_ref = f"{args.owner}/vishtuti-qwen3-finetune"
    metadata = {
        "id": kernel_ref,
        "title": "vishtuti-qwen3-finetune",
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
        "schema": "vishtuti-qwen-prepare-report-v1",
        "kernel_ref": kernel_ref,
        "base_model": args.base_model,
        "dataset_sha256": dataset_sha,
        "sources": stats,
        "train_count": len(train_items),
        "eval_count": len(eval_items),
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
