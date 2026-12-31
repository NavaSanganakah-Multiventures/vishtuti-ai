"""Archive baseline smoke-test answers to private R2.

Verifies baseline_answers.json (config/answer counts), uploads it plus
baseline metadata under datasets_v2/vidur-baseline/<label>/ via the AWS CLI
pattern from tools/checkpoint_store.py, verifies each object by head
readback, and writes the receipt object last. Baseline only; nothing is
promoted. Credentials come only from environment variables.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone


def env(name, default=""):
    return os.environ.get(name, default)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def aws_s3api(endpoint, *args):
    env2 = dict(os.environ, AWS_MAX_ATTEMPTS="1", AWS_PAGER="",
                AWS_DEFAULT_REGION="auto")
    return subprocess.run(
        ["aws", "s3api", *args, "--endpoint-url", endpoint,
         "--output", "json", "--no-cli-pager"],
        env=env2, capture_output=True, text=True, check=False,
    )


def aws_tail(result):
    tail = (result.stderr or "").strip().splitlines()
    return tail[-1][:200] if tail else ""


def put_verified(endpoint, bucket, key, path, digest, content_type=None):
    args = [
        "put-object", "--bucket", bucket, "--key", key,
        "--body", path, "--metadata", f"sha256={digest}",
    ]
    if content_type:
        args += ["--content-type", content_type]
    result = aws_s3api(endpoint, *args)
    if result.returncode != 0:
        raise SystemExit(f"put-object failed for {key}: {aws_tail(result)}")
    head = aws_s3api(endpoint, "head-object", "--bucket", bucket, "--key", key)
    if head.returncode != 0:
        raise SystemExit(f"head-object failed for {key}: {aws_tail(head)}")
    info = json.loads(head.stdout or "{}")
    meta = {str(k).lower(): v for k, v in (info.get("Metadata") or {}).items()}
    size = os.path.getsize(path)
    if info.get("ContentLength") != size or meta.get("sha256") != digest:
        raise SystemExit(
            f"R2 readback mismatch for {key}: size "
            f"{info.get('ContentLength')}!={size} "
            f"sha_match={meta.get('sha256') == digest}"
        )
    return size


def find_answers(download_dir):
    for root, _dirs, files in os.walk(download_dir):
        if "baseline_answers.json" in files:
            return os.path.join(root, "baseline_answers.json")
    for root, _dirs, files in os.walk(download_dir):
        for name in files:
            if not name.endswith(".zip"):
                continue
            tmp = tempfile.mkdtemp(prefix="baseline-extract-")
            with zipfile.ZipFile(os.path.join(root, name)) as zf:
                zf.extractall(tmp)
            found = find_answers(tmp)
            if found:
                return found
    return None


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-ref", required=True)
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    answers_path = find_answers(args.download_dir)
    if answers_path is None:
        raise SystemExit("baseline_answers.json not found in kernel output")
    with open(answers_path, encoding="utf-8") as f:
        payload = json.load(f)
    results = payload.get("results") or []
    answer_count = sum(len(r.get("answers") or []) for r in results)
    if len(results) < 2 or answer_count < 16:
        raise SystemExit(
            f"too few baseline answers: configs={len(results)} "
            f"answers={answer_count}; refusing archive"
        )

    ans_dir = os.path.dirname(answers_path)
    meta_path = os.path.join(ans_dir, "baseline_metadata.json")
    upload_files = [answers_path]
    if os.path.exists(meta_path):
        upload_files.append(meta_path)

    label = slugify(
        args.label or env("GITHUB_RUN_ID") or args.kernel_ref.split("/")[-1]
    )
    prefix = f"datasets_v2/vidur-baseline/{label}/"
    endpoint, bucket = r2_endpoint_bucket()

    entries = []
    for path in upload_files:
        name = os.path.basename(path)
        digest = sha256_file(path)
        key = prefix + name
        size = put_verified(endpoint, bucket, key, path, digest)
        entries.append(
            {"name": name, "size": size, "sha256": digest, "r2_key": key}
        )
        print(f"uploaded {key} size={size} sha256={digest[:16]}...")

    receipt = {
        "schema": "vishtuti-vidur-baseline-receipt-v1",
        "kernel_ref": args.kernel_ref,
        "config_count": len(results),
        "answer_count": answer_count,
        "answers_sha256": sha256_file(answers_path),
        "archive_status": "verified_private_r2_baseline_unreviewed",
        "production_approved": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": entries,
    }
    receipt_bytes = json.dumps(
        receipt, ensure_ascii=False, indent=2, sort_keys=True
    ).encode("utf-8")
    receipt_key = prefix + "receipt.json"
    with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as fh:
        fh.write(receipt_bytes)
        receipt_tmp = fh.name
    try:
        put_verified(
            endpoint, bucket, receipt_key, receipt_tmp,
            hashlib.sha256(receipt_bytes).hexdigest(),
            content_type="application/json",
        )
    finally:
        os.unlink(receipt_tmp)
    with open("baseline-receipt.json", "wb") as f:
        f.write(receipt_bytes)
    print(f"receipt_key={receipt_key} answers={answer_count} prefix={prefix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
