"""Immutable local dataset manifests and training-run provenance checks.

A manifest records provenance, NOT what a neural model actually learned.
This tool does not invoke a trainer or upload any raw record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

SHA256_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
SPLITS = {"train", "validation", "test"}


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def hash_value(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_content(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("content must be a nonblank string")
    # NFC and line endings only: no stripping/case-folding, preserve indentation.
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def content_of(row: dict) -> dict:
    if not isinstance(row, dict):
        raise ValueError("record must be an object")
    if "question" in row and "answer" in row and "text" not in row:
        return {"question": normalize_content(row["question"]), "answer": normalize_content(row["answer"])}
    if "text" in row and "question" not in row and "answer" not in row:
        return {"text": normalize_content(row["text"])}
    raise ValueError("expected either text or question/answer, not ambiguous input")


def label(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonblank string")
    return value


def hash_label(value, field: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def build_manifest(input_file: Path, *, dataset_id: str, version: str, split: str,
                   source_ref: str, license_label: str, group_namespace: str | None = None,
                   training_use_declared: bool = False) -> dict:
    """Track source file and each row's canonical content hash without raw text."""
    dataset_id, version = label(dataset_id, "dataset_id"), label(version, "version")
    if split not in SPLITS:
        raise ValueError("invalid split")
    source_ref, license_label = label(source_ref, "source_ref"), label(license_label, "license_label")
    namespace = label(group_namespace if group_namespace is not None else dataset_id, "group_namespace")
    if split == "train" and not training_use_declared:
        raise ValueError("training source use must be explicitly declared by the operator")
    records, seen, seen_questions = [], set(), set()
    # Hash the same opened bytes used for row parsing, avoiding a second-read race.
    source_hash = hashlib.sha256()
    with input_file.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            source_hash.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            if isinstance(row, dict) and "split" in row and row["split"] != split:
                raise ValueError(f"record split contradicts manifest at line {line_number}")
            content = content_of(row)
            digest = hash_value(content)
            question_hash = hash_value(content["question"]) if "question" in content else None
            if question_hash is not None and question_hash in seen_questions:
                raise ValueError(f"repeated or conflicting question at line {line_number}")
            if question_hash is not None:
                seen_questions.add(question_hash)
            if digest in seen:
                raise ValueError(f"duplicate canonical content at line {line_number}")
            seen.add(digest)
            group = row.get("group_id")
            record_source = label(row.get("source_ref", source_ref), "record source_ref")
            record = {"record_id": digest, "line_number": line_number,
                      "source_ref": record_source, "group_sha256": None, "question_sha256": question_hash}
            if group is not None:
                record["group_sha256"] = hash_value([namespace, label(group, "group_id")])
            records.append(record)
    if not records:
        raise ValueError("dataset contains no usable rows")
    manifest = {"schema": "vishtuti-dataset-manifest-v1", "dataset_id": dataset_id,
                "dataset_version": version, "split": split, "source_ref": source_ref,
                "license_label": license_label, "training_use_declared": bool(training_use_declared),
                "group_namespace": namespace, "source_file_sha256": source_hash.hexdigest(),
                "record_count": len(records), "records": records}
    manifest["manifest_sha256"] = hash_value(manifest)
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict) or manifest.get("schema") != "vishtuti-dataset-manifest-v1":
        raise ValueError("unsupported dataset manifest")
    given = hash_label(manifest.get("manifest_sha256"), "manifest_sha256")
    if hash_value({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != given:
        raise ValueError("manifest content hash mismatch")
    for field in ("dataset_id", "dataset_version", "source_ref", "license_label", "group_namespace"):
        label(manifest.get(field), field)
    if manifest.get("split") not in SPLITS:
        raise ValueError("invalid manifest split")
    if type(manifest.get("training_use_declared")) is not bool:
        raise ValueError("training_use_declared must be boolean")
    if manifest["split"] == "train" and not manifest["training_use_declared"]:
        raise ValueError("training use not declared")
    hash_label(manifest.get("source_file_sha256"), "source_file_sha256")
    records = manifest.get("records")
    if not isinstance(records, list) or not records or type(manifest.get("record_count")) is not int or len(records) != manifest["record_count"]:
        raise ValueError("invalid record count")
    seen, question_ids, last = set(), set(), 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid record")
        rid = hash_label(record.get("record_id"), "record_id")
        line = record.get("line_number")
        if rid in seen or type(line) is not int or line <= last:
            raise ValueError("duplicate record or invalid source line order")
        seen.add(rid)
        last = line
        label(record.get("source_ref"), "record source_ref")
        if "question_sha256" not in record:
            raise ValueError("record lacks question fingerprint field")
        question_hash = record["question_sha256"]
        if question_hash is not None:
            hash_label(question_hash, "question_sha256")
            if question_hash in question_ids:
                raise ValueError("repeated question in manifest")
            question_ids.add(question_hash)
        if record.get("group_sha256") is not None:
            hash_label(record["group_sha256"], "group_sha256")


def audit_selection(manifests: list[dict]) -> dict:
    """Audit active inputs only, not mutually superseded snapshots in history."""
    if not manifests:
        raise ValueError("select at least one immutable manifest")
    records, questions, group_splits, versions, dataset_versions, dataset_namespaces, manifest_ids = {}, {}, {}, {}, {}, {}, set()
    counts = {s: 0 for s in sorted(SPLITS)}
    for manifest in manifests:
        validate_manifest(manifest)
        digest = manifest["manifest_sha256"]
        version_key = manifest["dataset_id"], manifest["split"]
        if digest in manifest_ids or version_key in versions:
            raise ValueError("multiple selected snapshots for the same dataset/split")
        manifest_ids.add(digest)
        versions[version_key] = manifest["dataset_version"]
        ds = manifest["dataset_id"]
        if ds in dataset_versions and dataset_versions[ds] != manifest["dataset_version"]:
            raise ValueError("mixed versions of one dataset across selected splits")
        dataset_versions[ds] = manifest["dataset_version"]
        if ds in dataset_namespaces and dataset_namespaces[ds] != manifest["group_namespace"]:
            raise ValueError("group namespace must match across dataset splits")
        dataset_namespaces[ds] = manifest["group_namespace"]
        split = manifest["split"]
        for row in manifest["records"]:
            rid = row["record_id"]
            if rid in records:
                raise ValueError(f"duplicate canonical record across selected manifests ({records[rid]} and {split})")
            records[rid] = split
            question_hash = row["question_sha256"]
            if question_hash is not None and question_hash in questions:
                raise ValueError("same canonical question appears in selected manifests (including conflicting answers)")
            if question_hash is not None:
                questions[question_hash] = split
            group = row.get("group_sha256")
            if group is not None and group in group_splits and group_splits[group] != split:
                raise ValueError("related group crosses training/evaluation split")
            if group is not None:
                group_splits[group] = split
            counts[split] += 1
    return {"manifest_count": len(manifests), "record_counts": counts, "record_splits": records,
            "selected_manifest_sha256": sorted(manifest_ids)}


def validate_run(run: dict, manifests: list[dict], consumption_log: Path | None = None) -> dict:
    """Completed runs require exact recorded trainer log; historical data may be unknown."""
    if not isinstance(run, dict) or run.get("schema") != "vishtuti-training-run-v1":
        raise ValueError("unsupported training-run record")
    for field in ("run_id", "phase"):
        label(run.get(field), field)
    if run["phase"] not in ("pretraining", "midtraining", "instruction", "alignment", "experiment"):
        raise ValueError("unsupported training phase")
    status = run.get("status")
    if status not in {"planned", "completed", "historical_unknown"}:
        raise ValueError("unknown run status")
    if status == "historical_unknown" and not manifests:
        audit = {"selected_manifest_sha256": [], "record_counts": None, "record_splits": {}}
    else:
        audit = audit_selection(manifests)
    if not isinstance(run.get("code_commit"), str) or COMMIT_RE.fullmatch(run["code_commit"]) is None:
        if status != "historical_unknown" or run.get("code_commit") is not None:
            raise ValueError("code_commit must be a full Git object ID")
    init = run.get("initialization")
    if init is not None:
        if not isinstance(init, dict) or set(init) != {"type", "seed", "config_sha256", "initial_weights_sha256"} or init.get("type") != "random":
            raise ValueError("random initialization must record exact config, seed and initialized weights digest")
        if run.get("base_checkpoint_sha256") is not None:
            raise ValueError("random initialization cannot also claim a base checkpoint")
        seed = init["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("random initialization seed must be a nonnegative integer")
        hash_label(init["config_sha256"], "random initialization config_sha256")
        if status == "completed" or init["initial_weights_sha256"] is not None:
            hash_label(init["initial_weights_sha256"], "random initial weights digest")
    elif status != "historical_unknown" or run.get("base_checkpoint_sha256") is not None:
        hash_label(run.get("base_checkpoint_sha256"), "base_checkpoint_sha256")
    if status != "historical_unknown" or run.get("tokenizer_sha256") is not None:
        hash_label(run.get("tokenizer_sha256"), "tokenizer_sha256")
    refs = run.get("dataset_manifest_sha256")
    if not isinstance(refs, list) or not all(isinstance(v, str) for v in refs) or sorted(refs) != audit["selected_manifest_sha256"]:
        raise ValueError("run inputs do not match audited manifest hashes")
    proof = run.get("consumption")
    if status == "planned":
        if proof != {"status": "not_run"} or run.get("output_checkpoint_sha256") is not None or consumption_log is not None:
            raise ValueError("planned run must not claim consumption or output")
        if not audit["record_counts"]["train"]:
            raise ValueError("planned training requires a train partition")
    elif status == "historical_unknown":
        if not isinstance(proof, dict) or proof.get("status") != "unknown" or set(proof) != {"status", "reason"} or consumption_log is not None:
            raise ValueError("historical run may not fabricate presentation counts")
        label(proof.get("reason"), "unknown reason")
        if run.get("output_checkpoint_sha256") is not None:
            hash_label(run["output_checkpoint_sha256"], "historical output digest")
    else:
        hash_label(run.get("output_checkpoint_sha256"), "output_checkpoint_sha256")
        if not isinstance(proof, dict) or proof.get("status") != "recorded":
            raise ValueError("completed run requires actual recorded trainer consumption")
        presentations = proof.get("presentations")
        if not isinstance(presentations, list) or not presentations:
            raise ValueError("recorded consumption requires presentation rows")
        recorded = {}
        for row in presentations:
            if not isinstance(row, dict):
                raise ValueError("invalid presentation record")
            rid = hash_label(row.get("record_id"), "consumed record_id")
            count = row.get("count")
            if rid in recorded or audit["record_splits"].get(rid) != "train" or type(count) is not int or count < 1:
                raise ValueError("invalid, duplicate, or non-training consumption entry")
            recorded[rid] = count
        log_digest = hash_label(proof.get("log_sha256"), "consumption log sha256")
        if consumption_log is None:
            raise ValueError("completed run requires the actual JSONL consumption log")
        observed = {}
        digest = hashlib.sha256()
        with consumption_log.open("rb") as file:
            for raw in file:
                digest.update(raw)
                if not raw.strip():
                    continue
                line = json.loads(raw)
                if not isinstance(line, dict):
                    raise ValueError("invalid consumption log entry")
                rid = hash_label(line.get("record_id"), "logged record_id")
                count = line.get("count")
                if type(count) is not int or count < 1 or audit["record_splits"].get(rid) != "train":
                    raise ValueError("invalid or non-training record in consumption log")
                observed[rid] = observed.get(rid, 0) + count
        if digest.hexdigest() != log_digest or observed != recorded:
            raise ValueError("consumption log hash or counts mismatch")
    return {"run_id": run["run_id"], "status": status, "record_counts": audit["record_counts"],
            "learning_verified": False,
            "note": "Provenance checks validate log contents, not whether its trainer instrumentation is truthful."}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    build = subs.add_parser("build")
    for name in ("dataset-id", "version", "source-ref", "license-label"):
        build.add_argument("--" + name, required=True)
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--split", choices=sorted(SPLITS), required=True)
    build.add_argument("--group-namespace")
    build.add_argument("--training-use-declared", action="store_true")
    audit = subs.add_parser("audit")
    audit.add_argument("--manifest", type=Path, nargs="+", default=[])
    audit.add_argument("--consumption-log", type=Path)
    audit.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        manifest = build_manifest(args.input, dataset_id=args.dataset_id, version=args.version,
                                  split=args.split, source_ref=args.source_ref, license_label=args.license_label,
                                  group_namespace=args.group_namespace, training_use_declared=args.training_use_declared)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(json.dumps({k: manifest[k] for k in ("manifest_sha256", "record_count", "split")}, indent=2))
    else:
        if args.consumption_log and not args.run:
            parser.error("--consumption-log requires --run")
        manifests = [load_json(p) for p in args.manifest]
        report = validate_run(load_json(args.run), manifests, args.consumption_log) if args.run else audit_selection(manifests)
        report.pop("record_splits", None)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
