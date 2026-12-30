"""Archive a completed Qwen fine-tune kernel output to private R2.

Verifies the adapter payload (training metadata + adapter files), uploads
every file under models/<base>-vishtuti/<label>/ with its sha256 in object
metadata, reads each object back (head) to verify size+sha, and writes the
receipt object last. Candidate only: production_approved stays false.
Credentials come only from environment variables.
"""

import argparse
import hashlib
import json
import os
import re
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


def find_adapter_dir(download_dir):
    for root, _dirs, files in os.walk(download_dir):
        if "training_metadata.json" in files:
            return root
    # Fallback: extract the first zip that contains training_metadata.json.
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

    client, bucket = r2_client()
    entries = []
    for name in names:
        path = os.path.join(adapter_dir, name)
        digest = sha256_file(path)
        size = os.path.getsize(path)
        key = prefix + name
        client.upload_file(
            path, bucket, key, ExtraArgs={"Metadata": {"sha256": digest}}
        )
        head = client.head_object(Bucket=bucket, Key=key)
        head_sha = (head.get("Metadata") or {}).get("sha256", "")
        if head["ContentLength"] != size or head_sha != digest:
            raise SystemExit(
                f"R2 readback mismatch for {name}: size "
                f"{head['ContentLength']}!={size} sha_match={head_sha == digest}"
            )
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
    client.put_object(
        Bucket=bucket,
        Key=receipt_key,
        Body=receipt_bytes,
        ContentType="application/json",
        Metadata={"sha256": hashlib.sha256(receipt_bytes).hexdigest()},
    )
    with open("qwen-receipt.json", "wb") as f:
        f.write(receipt_bytes)
    print(f"receipt_key={receipt_key} files={len(entries)} prefix={prefix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
