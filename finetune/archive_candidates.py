"""Archive generated Vidur QA candidates to private R2.

Verifies candidates.jsonl (record count and question/answer shape), uploads
it plus generation metadata under datasets_v2/vidur-qa-candidates/<label>/
via the AWS CLI pattern from tools/checkpoint_store.py, verifies each
object by head readback (size + sha256 metadata), and writes the receipt
object last. Candidates are unreviewed; production_approved stays false.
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

MIN_CANDIDATES = 50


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


def find_candidates(download_dir):
    for root, _dirs, files in os.walk(download_dir):
        if "candidates.jsonl" in files:
            return os.path.join(root, "candidates.jsonl")
    for root, _dirs, files in os.walk(download_dir):
        for name in files:
            if not name.endswith(".zip"):
                continue
            tmp = tempfile.mkdtemp(prefix="gen-extract-")
            with zipfile.ZipFile(os.path.join(root, name)) as zf:
                zf.extractall(tmp)
            found = find_candidates(tmp)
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

    cand_path = find_candidates(args.download_dir)
    if cand_path is None:
        raise SystemExit("candidates.jsonl not found in kernel output")
    records = []
    with open(cand_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not (isinstance(rec, dict) and rec.get("question")
                    and rec.get("answer")):
                raise SystemExit("invalid candidate record shape")
            records.append(rec)
    if len(records) < MIN_CANDIDATES:
        raise SystemExit(
            f"too few candidates: {len(records)} < {MIN_CANDIDATES}; refusing archive"
        )

    cand_dir = os.path.dirname(cand_path)
    meta_path = os.path.join(cand_dir, "generation_metadata.json")
    gen_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            gen_meta = json.load(f)

    label = slugify(
        args.label or env("GITHUB_RUN_ID") or args.kernel_ref.split("/")[-1]
    )
    prefix = f"datasets_v2/vidur-qa-candidates/{label}/"
    endpoint, bucket = r2_endpoint_bucket()

    upload_files = [cand_path]
    if os.path.exists(meta_path):
        upload_files.append(meta_path)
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
        "schema": "vishtuti-vidur-qa-candidates-receipt-v1",
        "kernel_ref": args.kernel_ref,
        "teacher_model": gen_meta.get("teacher_model"),
        "source_key": gen_meta.get("source_key"),
        "source_sha256": gen_meta.get("source_sha256"),
        "candidate_count": len(records),
        "candidates_sha256": sha256_file(cand_path),
        "archive_status": "verified_private_r2_candidates_unreviewed",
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
    with open("gen-receipt.json", "wb") as f:
        f.write(receipt_bytes)
    print(f"receipt_key={receipt_key} candidates={len(records)} prefix={prefix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
