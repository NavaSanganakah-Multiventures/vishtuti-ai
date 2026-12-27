"""Create an immutable, group-separated TEXT corpus from approved cleaned JSONL.
Never infer source rights, scrape or transfer. Raw test stays at original source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import data_ledger as ledger
import manage_kaggle_scratch as control
from train_scratch import SPECIALS

# Streaming trainer (segment_stream) bounds host memory by row texts plus
# segment metadata, so these caps are archival/preflight bounds, not
# in-memory segment-list limits. Per-file trainer cap is --max-corpus-bytes.
MAX_SPLIT_BYTES = 256 * 1024**2
MAX_SOURCE_BYTES = 512 * 1024**2
SPLITS = ("train", "validation", "test")
SCHEME = "vishtuti-text-group-sha256-80-10-10-v1"


def group_split(group: str) -> str:
    # Stable global grouping: all excerpts from one work/group stay together.
    bucket = int(ledger.hash_value([SCHEME, group])[:16], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def prepare(source: Path, expected_sha: str, output: Path, license_label: str) -> dict:
    ledger.hash_label(expected_sha, "approved source SHA-256")
    ledger.label(license_label, "operator-declared license label")
    if source.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds current in-memory corpus preparation cap")
    if output.exists():
        raise FileExistsError(output)
    source_hash = hashlib.sha256()
    seen = set()
    counts = {s: 0 for s in SPLITS}
    sizes = dict(counts)
    with tempfile.TemporaryDirectory(prefix="vishtuti-approved-text-", dir=output.parent) as tmp:
        root = Path(tmp)
        rows = {s: root / (s + ".jsonl") for s in SPLITS}
        from contextlib import ExitStack
        with ExitStack() as stack:
            writers = {s: stack.enter_context(rows[s].open("xb")) for s in SPLITS}
            stream = stack.enter_context(source.open("rb"))
            total = 0
            for line in stream:
                total += len(line)
                if total > MAX_SOURCE_BYTES:
                    raise ValueError("source exceeds current corpus cap")
                source_hash.update(line)
                if not line.strip():
                    continue
                obj = json.loads(line)
                if (not isinstance(obj, dict) or set(obj) != {"text", "source_ref", "group_id"}):
                    raise ValueError("each approved row requires exactly text, source_ref, group_id")
                # Treat source and group as public-safe metadata labels, not raw text.
                for field in ("source_ref", "group_id"):
                    val = ledger.label(obj[field], field)
                    if len(val) > 512 or any(ord(ch) < 32 for ch in val):
                        raise ValueError("source/group labels must be bounded and non-sensitive")
                text = ledger.normalize_content(obj["text"])
                if any(token in text for token in SPECIALS):
                    raise ValueError("source contains a reserved special-token spelling")
                rid = ledger.hash_value({"text": text})
                if rid in seen:
                    raise ValueError("duplicate canonical content; review and deduplicate source first")
                seen.add(rid)
                split = group_split(obj["group_id"])
                # Hash the group label, and retain only the cleared source label.
                row = {"text": text, "source_ref": obj["source_ref"],
                       "group_id": ledger.hash_value([SCHEME,obj["group_id"]]), "split": split}
                raw = ledger.canonical_json(row) + b"\n"
                sizes[split] += len(raw)
                counts[split] += 1
                if split != "test" and sizes[split] > MAX_SPLIT_BYTES:
                    raise ValueError("partition exceeds current trainer corpus limit; use reviewed smaller shards")
                writers[split].write(raw)
        if source_hash.hexdigest() != expected_sha:
            raise ValueError("approved source SHA-256 mismatch")
        if not all(counts.values()):
            raise ValueError("all splits need distinct sufficient related-work groups; expand approved source")
        manifests = []
        manifest_paths = {}
        for split in SPLITS:
            manifest = ledger.build_manifest(rows[split],dataset_id="approved-text-" + expected_sha[:16],
                version=expected_sha,split=split,source_ref="sha256:" + expected_sha,
                license_label=license_label,group_namespace=SCHEME,
                training_use_declared=split=="train")
            path = root / (split + "-manifest.json")
            path.write_bytes(ledger.canonical_json(manifest) + b"\n")
            manifests.append(manifest); manifest_paths[split] = path
        ledger.audit_selection(manifests)
        # Stream into fixed ZIP metadata/order for reproducibility without
        # exposing the raw test partition. Local temp files are cleaned up.
        archive = root / "approved.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            import shutil
            for key, rel in sorted(control.DATA_FILES.items()):
                split = key.rsplit("_",1)[0]
                path = manifest_paths[split] if key.endswith("_manifest") else rows[split]
                info = zipfile.ZipInfo(rel, date_time=(1980,1,1,0,0,0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100600 << 16
                with path.open("rb") as reader, z.open(info,"w") as dest:
                    shutil.copyfileobj(reader,dest,length=1024*1024)
        # Exclusive destination creation; no overwrites or partial archives
        # left by invalid input. File is not an Actions artifact.
        with archive.open("rb") as src, output.open("xb") as dest:
            shutil.copyfileobj(src,dest,length=1024*1024)
    return {"schema":"vishtuti-approved-text-preparation-v1","source_sha256":expected_sha,
            "corpus_zip_sha256":ledger.sha_file(output),"split_scheme":SCHEME,
            "record_counts":counts,"partition_bytes":sizes,"raw_test_in_archive":False,
            "status":"prepared_not_trained"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--license",required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.source,a.sha256,a.output,a.license),indent=2))
