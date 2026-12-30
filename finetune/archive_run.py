"""Archive a completed Qwen fine-tune kernel output to private R2.

Verifies the adapter payload (training metadata + adapter files), uploads
every file under models/<base>-vishtuti/<label>/ via the AWS CLI (the
pattern proven by tools/checkpoint_store.py) with its sha256 in object
metadata, reads each object back (head) to verify size+sha, and writes the
receipt object last. Candidate only: production_approved stays false.
Credentials come only from environment variables.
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


def aws_tail(result):
    tail = (result.stderr or "").strip().splitlines()
    return tail[-1][:200] if tail else ""


def find_adapter_dir(download_dir):
    for root, _dirs, files in os.walk(download_dir):
        if "training_metadata.json" in files:
            return root
    for root, _dirs, files in os.walk(download_dir):
        for name in files:
            if not name.endswith(".zip"):
                continue
            zip_path = os.path.join(root, name)
            tmp = tempfile.mkdtemp(prefix="qwen-extract-")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp)
            found = find_adapter_dir(tmp)
            if found:
                return found
    return None


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-ref", required=True)
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    adapter_dir = find_adapter_dir(args.download_dir)
    if adapter_dir is None:
        raise SystemExit("training_metadata.json not found in kernel output")
    with open(os.path.join(adapter_dir, "training_metadata.json"),
              encoding="utf-8") as f:
        meta = json.load(f)

    required = ["adapter_model.safetensors", "adapter_config.json",
                "training_metadata.json"]
    names = sorted(
        n for n in os.listdir(adapter_dir)
        if os.path.isfile(os.path.join(adapter_dir, n))
    )
    missing = [r for r in required if r not in names]
    if missing:
        raise SystemExit(f"adapter payload missing files: {missing}")

    base_slug = slugify(meta.get("base_model", "qwen").split("/")[-1])
    label = slugify(
        args.label or env("GITHUB_RUN_ID") or args.kernel_ref.split("/")[-1]
    )
    prefix = f"models/{base_slug}-vishtuti/{label}/"

    endpoint, bucket = r2_endpoint_bucket()
    entries = []
    for name in names:
        path = os.path.join(adapter_dir, name)
        digest = sha256_file(path)
        key = prefix + name
        size = put_verified(endpoint, bucket, key, path, digest)
        entries.append(
            {"name": name, "size": size, "sha256": digest, "r2_key": key}
        )
        print(f"uploaded {key} size={size} sha256={digest[:16]}...")

    receipt = {
        "schema": "vishtuti-qwen-archive-receipt-v1",
        "kernel_ref": args.kernel_ref,
        "base_model": meta.get("base_model"),
        "dataset_sha256": meta.get("dataset_sha256"),
        "archive_status": "verified_private_r2_candidate",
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
    with open("qwen-receipt.json", "wb") as f:
        f.write(receipt_bytes)
    print(f"receipt_key={receipt_key} files={len(entries)} prefix={prefix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
