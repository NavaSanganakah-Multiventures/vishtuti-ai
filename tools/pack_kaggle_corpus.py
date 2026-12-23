"""Validate approved private TEXT corpus ZIP and stage a new private Kaggle Dataset.

No network by default. Workflow mode reads one explicitly identified R2 object;
private Kaggle creation is opt-in. Never upload raw test text.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import shutil
import subprocess
import zipfile

import data_ledger as ledger
import manage_kaggle_scratch as control
from train_scratch import SPECIALS
from prepare_text_corpus import MAX_SPLIT_BYTES, prepare

# Flat names avoid Kaggle CLI subdirectory zip/tar transformations.
FLAT = control.FLAT_DATA_FILES
MAX_COMPRESSED = 2 * 1024**3
MAX_EXPANDED = 8 * 1024**3
ACCOUNT = re.compile(r"[0-9a-fA-F]{32}")
BUCKET = re.compile(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]")
LICENSE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,79}")
MANIFEST_FIELDS = {"schema","dataset_id","dataset_version","split","source_ref","license_label",
                   "training_use_declared","group_namespace","source_file_sha256","record_count",
                   "records","manifest_sha256"}
RECORD_FIELDS = {"record_id","line_number","source_ref","group_sha256","question_sha256"}

def strict_manifest(manifest: dict) -> None:
    ledger.validate_manifest(manifest)
    if set(manifest) != MANIFEST_FIELDS or any(set(row) != RECORD_FIELDS for row in manifest["records"]):
        raise ValueError("unexpected manifest fields; raw or extra evaluation content forbidden")



def validate_rows(path: Path, manifest: dict) -> None:
    ledger.validate_manifest(manifest)
    seen = 0
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for line_number, raw in enumerate(file, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            obj = json.loads(raw)
            content = ledger.content_of(obj)
            if set(content) != {"text"}:
                raise ValueError("scratch corpus must contain TEXT, not instruction Q&A")
            if any(token in obj["text"] for token in SPECIALS):
                raise ValueError("Source contains a reserved special-token spelling")
            if obj.get("split", manifest["split"]) != manifest["split"]:
                raise ValueError("TEXT split does not match manifest")
            if seen >= len(manifest["records"]):
                raise ValueError("extra record")
            record = manifest["records"][seen]
            group = obj.get("group_id")
            group_hash = None if group is None else ledger.hash_value([manifest["group_namespace"], ledger.label(group, "group_id")])
            if record["group_sha256"] != group_hash or record["source_ref"] != obj.get("source_ref",manifest["source_ref"]):
                raise ValueError("record provenance or group mismatch")
            if record["line_number"] != line_number or record["record_id"] != ledger.hash_value(content):
                raise ValueError("record identity mismatch")
            seen += 1
    if seen != manifest["record_count"] or digest.hexdigest() != manifest["source_file_sha256"]:
        raise ValueError("TEXT source hash or count mismatch")


def stage_zip(zip_path: Path, expected_sha: str, output: Path, dataset_ref: str, license_name: str) -> dict:
    control.require_match(control.HEX_RE, expected_sha, "approved corpus ZIP SHA-256")
    control.validate_dataset_ref(dataset_ref)
    control.require_match(LICENSE, license_name, "Kaggle metadata license label")
    if zip_path.stat().st_size > MAX_COMPRESSED or ledger.sha_file(zip_path) != expected_sha:
        raise ValueError("compressed size limit or approved corpus ZIP hash mismatch")
    if output.exists():
        raise FileExistsError(output)
    # Exact allowlist: not archive extractall and no raw test file.
    expected = control.DATA_FILES
    with zipfile.ZipFile(zip_path) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        if len(files) != len(expected) or set(x.filename for x in files) != set(expected.values()):
            raise ValueError("corpus ZIP must contain exactly five allowed data/manifest files, never raw test text")
        expanded = sum(x.file_size for x in files)
        if any(x.filename in (expected["train_data"], expected["validation_data"])
               and x.file_size > MAX_SPLIT_BYTES for x in files):
            raise ValueError("TEXT partition exceeds trainer's current 64 MiB corpus cap")
        if expanded > MAX_EXPANDED:
            raise ValueError("expanded corpus too large for current runner cap")
        if not output.parent.is_dir() or shutil.disk_usage(output.parent).free < expanded + 256 * 1024**2:
            raise ValueError("insufficient local corpus staging space")
        if any(stat.S_ISLNK(x.external_attr >> 16) for x in files):
            raise ValueError("symbolic links not allowed in corpus ZIP")
        output.mkdir(parents=True, exist_ok=False)
        for key, rel in expected.items():
            with archive.open(rel) as src, (output / FLAT[key]).open("xb") as dest:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
    manifests = []
    for split in ("train","validation","test"):
        m = ledger.load_json(output / FLAT[split + "_manifest"])
        strict_manifest(m)
        if any(row.get("question_sha256") is not None for row in m["records"]):
            raise ValueError("scratch manifests must describe TEXT records")
        if m["split"] != split:
            raise ValueError("incorrect manifest split")
        if split != "test":
            validate_rows(output / FLAT[split + "_data"], m)
        manifests.append(m)
    audit = ledger.audit_selection(manifests)
    values = {key: ledger.sha_file(output / FLAT[key]) for key in control.MANIFEST_KEYS}
    report = {"schema": "vishtuti-private-corpus-stage-v1",
              "dataset_ref": dataset_ref, "corpus_zip_sha256": expected_sha,
              "manifest_bundle_sha256": control.sha256_bytes(control.canonical(values)),
              "record_counts": audit["record_counts"], "test_text_included": False,
              "status": "validated_local_not_uploaded"}
    metadata = {"id": dataset_ref, "title": dataset_ref.split("/")[1],
                "licenses": [{"name": license_name}]}
    (output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    # Keep report outside upload bundle (raw training text and metadata only).
    return report


def fetch_r2(path: Path, *, account_id: str, bucket: str, object_key: str) -> None:
    control.require_match(ACCOUNT, account_id, "R2 account ID")
    bucket = bucket.strip() if isinstance(bucket, str) else bucket
    control.require_match(BUCKET, bucket, "R2 corpus bucket")
    if not isinstance(object_key, str) or not object_key.startswith("scratch-corpus/") or len(object_key) > 512 or any(ord(c) < 32 for c in object_key):
        raise ValueError("R2 object must be an approved scratch-corpus/ key")
    if path.exists():
        raise FileExistsError(path)
    if not os.environ.get("AWS_ACCESS_KEY_ID") or not os.environ.get("AWS_SECRET_ACCESS_KEY"):
        raise ValueError("private R2 read credentials not configured in environment")
    endpoint="https://"+account_id+".r2.cloudflarestorage.com"
    common=["--endpoint-url",endpoint,"--bucket",bucket,"--key",object_key]
    # Don't print raw object metadata or credentials.
    result=subprocess.run(["aws","s3api","head-object",*common],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError("R2 head-object failed; verify private corpus access")
    head=json.loads(result.stdout)
    if not 0 < int(head["ContentLength"]) <= MAX_COMPRESSED or not head.get("ETag"):
        raise ValueError("R2 corpus object size exceeds approved cap or lacks ETag")
    result=subprocess.run(["aws","s3api","get-object",*common,"--if-match",head["ETag"],str(path)],capture_output=True,text=True)
    if result.returncode or not path.is_file():
        raise RuntimeError("R2 fetch failed or object changed; retry only after verifying")
    if path.stat().st_size != int(head["ContentLength"]):
        raise ValueError("downloaded R2 size mismatch")


def private_create_command(output: Path) -> list[str]:
    return ["kaggle","datasets","create","-p",str(output),"--keep-tabular"]


def workflow() -> None:
    e=os.environ
    if e.get("GITHUB_REF") != "refs/heads/main":
        raise ValueError("corpus workflow must run on main")
    operation=e["DATA_OPERATION"]
    if operation not in {"validate","create-private"}:
        raise ValueError("invalid data action")
    if operation == "create-private" and (e.get("CONFIRM_CREATE","").lower()!="true" or e.get("GITHUB_RUN_ATTEMPT","1")!="1"):
        raise ValueError("private upload requires explicit confirmation and a fresh workflow dispatch")
    owner=e.get("KAGGLE_OWNER") or "navasanganakah"
    runid=control.require_match(control.RUN_RE,e["GITHUB_RUN_ID"],"GitHub run ID")
    control.require_match(control.NAME_RE,owner,"Kaggle owner")
    dataset_ref=f"{owner}/vishtuti-scratch-data-{runid}"
    # Validate request before data access.
    control.require_match(control.HEX_RE,e["CORPUS_ZIP_SHA256"],"approved ZIP hash")
    control.require_match(LICENSE,e["KAGGLE_DATA_LICENSE"],"Kaggle license name")
    format_name=e.get("CORPUS_FORMAT","approved-zip")
    if format_name not in {"approved-zip","approved-text-jsonl"}:
        raise ValueError("invalid approved corpus format")
    path=Path("approved-corpus.zip");out=Path("private-kaggle-corpus")
    input_path=path if format_name=="approved-zip" else Path("approved-source.jsonl")
    fetch_r2(input_path,account_id=e["R2_ACCOUNT_ID"],bucket=e["R2_CORPUS_BUCKET"],object_key=e["R2_OBJECT_KEY"])
    expected=e["CORPUS_ZIP_SHA256"]
    preparation=None
    if format_name=="approved-text-jsonl":
        preparation=prepare(input_path,expected,path,e["KAGGLE_DATA_LICENSE"])
        expected=preparation["corpus_zip_sha256"]
    report=stage_zip(path,expected,out,dataset_ref,e["KAGGLE_DATA_LICENSE"])
    report["approved_source_format"]=format_name
    if preparation is not None:
        report["source_preparation"]=preparation
    if operation=="create-private":
        control.execute(private_create_command(out))
        report["status"]="private_creation_requested_not_yet_verified"
    Path("corpus-stage-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True);sub.add_parser("workflow")
    stage=sub.add_parser("stage-local")
    stage.add_argument("--zip",type=Path,required=True)
    stage.add_argument("--sha256",required=True)
    stage.add_argument("--out",type=Path,required=True)
    stage.add_argument("--dataset-ref",required=True)
    stage.add_argument("--license",required=True)
    a=p.parse_args()
    if a.action=="workflow":
        workflow()
    else:
        print(json.dumps(stage_zip(a.zip,a.sha256,a.out,a.dataset_ref,a.license),indent=2))
