"""Prepare the Qwen fine-tune Kaggle kernel package (runs in GitHub Actions).

Downloads the Vidur SFT + auto-QA JSONL files from private R2 via the AWS CLI
(the pattern proven by tools/checkpoint_store.py; credentials only via
environment), converts records to single-turn chat messages (question ->
user, answer -> assistant; the `think` field is dropped for a launch
chatbot), deduplicates, splits a deterministic held-out eval set, embeds
the result (gzip+base64) into the kernel script template, and writes
kernel metadata. Prints counts only; training text is never logged.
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
QA_PAIRS_KEYS = [
    "vidur-niti-qa/qa_pairs.json",
    "datasets/qa_pairs.json",
    "datasets_v1/qa_pairs.json",
]
PLACEHOLDER = "__EMBEDDED_PAYLOAD_B64__"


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
    endpoint = f"https://{account}.r2.cloudflarestorage.com"
    return endpoint, bucket


def aws_s3api(endpoint, *args):
    env2 = dict(os.environ, AWS_MAX_ATTEMPTS="1", AWS_PAGER="",
                AWS_DEFAULT_REGION="auto")
    return subprocess.run(
        ["aws", "s3api", *args, "--endpoint-url", endpoint,
         "--output", "json", "--no-cli-pager"],
        env=env2, capture_output=True, text=True, check=False,
    )


def download_first(endpoint, bucket, keys):
    errors = []
    for key in keys:
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(delete=False) as fh:
                tmp = fh.name
            result = aws_s3api(
                endpoint, "get-object", "--bucket", bucket,
                "--key", key, tmp,
            )
            if result.returncode == 0 and os.path.exists(tmp):
                with open(tmp, "rb") as f:
                    return key, f.read(), errors
            tail = (result.stderr or "").strip().splitlines()
            errors.append(f"{key} -> rc{result.returncode} {tail[-1][:160] if tail else ''}")
        except Exception as exc:  # keep trying other candidate keys
            errors.append(f"{key} -> {type(exc).__name__}")
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)
    return None, None, errors


def discover_keys(endpoint, bucket, want):
    """List likely R2 prefixes for a renamed Vidur jsonl (best effort)."""
    found, errors = [], []
    for prefix in ["datasets_v1/", "datasets/", "vidur-niti-qa/", "vidur-niti-sft/"]:
        result = aws_s3api(
            endpoint, "list-objects-v2", "--bucket", bucket,
            "--prefix", prefix, "--max-keys", "100",
        )
        if result.returncode != 0:
            tail = (result.stderr or "").strip().splitlines()
            errors.append(
                f"list {prefix} -> rc{result.returncode} "
                f"{tail[-1][:160] if tail else ''}"
            )
            continue
        try:
            page = json.loads(result.stdout or "{}")
        except json.JSONDecodeError:
            continue
        for obj in page.get("Contents") or []:
            key = obj.get("Key", "")
            low = key.lower()
            if not low.endswith(".jsonl"):
                continue
            if want == "sft" and "sft" in low:
                found.append(key)
            elif want == "auto" and "auto" in low:
                found.append(key)
    return sorted(set(found)), errors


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
    q = first(rec, ["question", "Question", "Q", "q", "question_text", "query",
                    "user", "प्रश्न", "सवाल"])
    a = first(rec, ["answer", "Answer", "A", "a", "answer_text", "response",
                    "assistant", "उत्तर", "जवाब"])
    if q and a and len(q) > 3 and len(a) > 3:
        return {"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]}
    ins = first(rec, ["instruction", "prompt"])
    inp = first(rec, ["input"])
    out = first(rec, ["output", "text", "content"])
    if ins and out:
        # Passage-summary tasks (long instruction + ~500-char truncated
        # output) are not chat QA; skip them (v6.1 precedent in this repo).
        if ins.startswith("Is ansh ka saaransh") or (
            len(out) >= 490 and len(ins) >= 100
        ):
            return None
        ques = (ins + ("\n" + inp if inp else "")).strip()
        if len(ques) > 3 and len(out) > 3:
            return {"messages": [
                {"role": "user", "content": ques},
                {"role": "assistant", "content": out},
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
    ap.add_argument(
        "--quantize-mode", choices=["auto", "on", "off"],
        default=env("QUANTIZE_MODE", "auto"),
        help="4-bit quantization: auto (on for 4B models), on, or off (fp16/bf16 LoRA)",
    )
    ap.add_argument(
        "--identity-file",
        default=env("IDENTITY_FILE", ""),
        help="optional local identity JSONL (messages format) from repo checkout",
    )
    ap.add_argument(
        "--candidates-key",
        default=env("CANDIDATES_KEY", ""),
        help="optional R2 key of generated Vidur QA candidates jsonl",
    )
    ap.add_argument("--owner", default=env("KAGGLE_OWNER", "nasven"))
    ap.add_argument("--out-dir", default="kaggle-qwen-package")
    ap.add_argument("--reports-dir", default="qwen-reports")
    ap.add_argument(
        "--template", default=os.path.join(os.path.dirname(__file__), "qwen_train.py")
    )
    args = ap.parse_args()
    quantize_resolved = args.quantize_mode == "on" or (
        args.quantize_mode == "auto" and "4B" in args.base_model.split("/")[-1]
    )

    endpoint, bucket = r2_endpoint_bucket()
    sft_key, sft_raw, sft_errors = download_first(endpoint, bucket, SFT_KEYS)
    if sft_raw is None:
        discovered, list_errors = discover_keys(endpoint, bucket, "sft")
        print(f"SFT direct-get failed: {sft_errors}; list errors: {list_errors}; "
              f"discovered: {discovered}", flush=True)
        fresh = [k for k in discovered if k not in SFT_KEYS]
        if fresh:
            sft_key, sft_raw, more = download_first(endpoint, bucket, fresh)
            sft_errors += more
    if sft_raw is None:
        raise SystemExit(
            "SFT file not found in R2 bucket; tried: "
            + "; ".join(sft_errors + [f"discovered={discovered}"])
        )
    auto_key, auto_raw, auto_errors = download_first(endpoint, bucket, AUTO_QA_KEYS)
    if auto_raw is None:
        discovered_auto, auto_list_errors = discover_keys(endpoint, bucket, "auto")
        print(f"auto-QA direct-get failed: {auto_errors}; list errors: "
              f"{auto_list_errors}; discovered: {discovered_auto}", flush=True)
        fresh_auto = [k for k in discovered_auto if k not in AUTO_QA_KEYS]
        if fresh_auto:
            auto_key, auto_raw, _more = download_first(endpoint, bucket, fresh_auto)

    gen_keys = [k.strip() for k in args.candidates_key.split(",") if k.strip()]
    gen_key = ",".join(gen_keys)
    gen_raw = None
    if gen_keys:
        _parts = []
        _found_keys = []
        for _gk in gen_keys:
            _found, _raw, _errs = download_first(endpoint, bucket, [_gk])
            if _raw is None:
                raise SystemExit(
                    f"generated candidates key not found: {_gk} -> {_errs}"
                )
            _parts.append(_raw)
            _found_keys.append(_found)
        gen_raw = b"\n".join(_parts)
        gen_key = ",".join(_found_keys)

    qa_key, qa_raw, qa_errors = download_first(endpoint, bucket, QA_PAIRS_KEYS)
    if qa_raw is None:
        print(f"qa_pairs not available (continuing without): {qa_errors}", flush=True)

    identity_key = args.identity_file.strip()
    identity_raw = None
    if identity_key:
        with open(identity_key, "rb") as _identity_f:
            identity_raw = _identity_f.read()

    items = []
    seen = set()
    stats = {}
    for label, raw in (("sft", sft_raw), ("auto_qa", auto_raw), ("qa_pairs", qa_raw), ("generated", gen_raw), ("identity", identity_raw)):
        if raw is None:
            stats[label] = {"records": 0, "usable": 0, "key": None}
            continue
        records = load_records(raw)
        print(
            f"{label} records={len(records)} "
            f"first_keys={sorted(records[0].keys()) if records else None}",
            flush=True,
        )
        if records and "instruction" in records[0]:
            r0 = records[0]
            print(
                f"{label} alpaca_lens instruction="
                f"{len(str(r0.get('instruction', '')))} input="
                f"{len(str(r0.get('input', '')))} output="
                f"{len(str(r0.get('output', '')))}",
                flush=True,
            )
        _joined = [json.dumps(r, ensure_ascii=False) for r in records]

        def _has_arabic(s):
            return any(
                0x0600 <= ord(c) <= 0x06FF
                or 0x0750 <= ord(c) <= 0x077F
                or 0xFB50 <= ord(c) <= 0xFDFF
                or 0xFE70 <= ord(c) <= 0xFEFF
                for c in s
            )

        print(
            f"{label} script_stats arabic="
            f"{sum(1 for s in _joined if _has_arabic(s))} "
            f"replacement={sum(1 for s in _joined if chr(0xFFFD) in s)} "
            f"rare={sum(1 for s in _joined if any(ord(c) > 0x1F000 for c in s))}",
            flush=True,
        )
        usable = 0
        for rec in records:
            item = to_messages(rec)
            if item is None:
                continue
            if label == "generated":
                _q = item["messages"][0]["content"]
                _a = item["messages"][1]["content"]
                if not (10 <= len(_q) <= 400 and 20 <= len(_a) <= 1500):
                    continue
                _words = _a.split()
                if len(_words) >= 8 and len(set(_words)) / len(_words) < 0.5:
                    continue
            _text = item["messages"][0]["content"] + item["messages"][1]["content"]
            if chr(0xFFFD) in _text or _has_arabic(_text):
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
            "key": {"sft": sft_key, "auto_qa": auto_key, "qa_pairs": qa_key, "generated": gen_key, "identity": identity_key}[label],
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
        "quantize_4bit": quantize_resolved,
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
        "quantize_4bit": quantize_resolved,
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
