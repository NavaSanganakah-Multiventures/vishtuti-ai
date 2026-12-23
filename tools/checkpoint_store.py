"""Private, checksum-pinned scratch checkpoint archive. No model execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import manage_kaggle_scratch as kaggle
import scratch_resume as resume

INDEX = "ARCHIVE_INDEX.json"
META = ("KAGGLE_RUN_REQUEST.json", "KAGGLE_RUN_STATUS.json")
FILES = (*resume.PAYLOADS, resume.MANIFEST, *META)
MAX_FILE = 2 * 1024**3
MAX_TOTAL = 4 * 1024**3
MAX_JSON = 16 * 1024**2
MAX_SMALL = 64 * 1024
SHA = re.compile(r"[0-9a-f]{64}")
REGISTRY_SCHEMA = "vishtuti-checkpoint-registry-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_label(value):
    return kaggle.require_match(SHA, value, "SHA-256")


def int_field(value, name, minimum=0):
    require(type(value) is int and value >= minimum, "invalid " + name)
    return value


def valid_stage(profile, stage):
    return (profile in kaggle.PROFILES and type(stage) is int and stage in kaggle.LENGTHS
            and ((profile == "smoke" and stage <= 64) or (profile != "smoke" and stage >= 512)))


def file_digest(path):
    h = hashlib.sha256()
    require(path.is_file() and not path.is_symlink(), "non-regular checkpoint file")
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024**2), b""):
            h.update(data)
    return h.hexdigest()


def bounded(path, cap):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= cap,
            "missing, empty or oversized checkpoint file")
    return path.stat().st_size


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def read_json(path, cap=MAX_JSON):
    bounded(path, cap)
    def reject_constant(value):
        raise ValueError("non-finite JSON number")
    obj = json.loads(path.read_text(encoding="utf-8"),
                     object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    require(isinstance(obj, dict), "expected JSON object")
    return obj


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def path_map(root, owner, ref, flat=False):
    kaggle.validate_kernel_ref(owner, ref)
    require(root.is_dir() and not root.is_symlink(), "invalid checkpoint root")
    candidate = root if flat else root / ("candidate-" + ref.split("/")[1])
    require(candidate.is_dir() and not candidate.is_symlink(), "invalid candidate directory")
    require(not (candidate / "FAILED_OR_PARTIAL.json").exists(), "failed/partial candidate")
    paths = {name: candidate / name for name in (*resume.PAYLOADS, resume.MANIFEST)}
    paths.update({name: root / name for name in META})
    allowed = set(FILES) | ({INDEX} if flat else set())
    if flat:
        require(set(p.name for p in root.iterdir()) <= allowed, "unexpected restored file")
    else:
        require(set(p.name for p in candidate.iterdir()) == set(resume.PAYLOADS) | {resume.MANIFEST},
                "unexpected candidate files")
    return paths


def inspect(paths, owner, ref, expected_manifest):
    """Integrity + consistency only; trainer still verifies corpus and tensors on resume."""
    hash_label(expected_manifest)
    kaggle.validate_kernel_ref(owner, ref)
    require(set(paths) == set(FILES), "unexpected archive files")
    sizes = {name: bounded(path, MAX_SMALL if name in META else
                           MAX_JSON if name.endswith(".json") else MAX_FILE)
             for name, path in paths.items()}
    require(sum(sizes.values()) <= MAX_TOTAL, "checkpoint exceeds archive budget")
    hashes = {name: file_digest(path) for name, path in paths.items()}
    require(hashes[resume.MANIFEST] == expected_manifest, "untrusted resume digest")
    manifest = read_json(paths[resume.MANIFEST])
    require(manifest.get("schema") == "vishtuti-scratch-resume-v1" and
            manifest.get("status") == "verified-local-session", "not a completed resume manifest")
    require(manifest.get("payload_sha256") == {name: hashes[name] for name in resume.PAYLOADS},
            "payload checksum mismatch")
    request, status = [read_json(paths[n], MAX_SMALL) for n in META]
    require(request.get("schema") == "vishtuti-kaggle-request-v1" and
            status.get("schema") == "vishtuti-kaggle-status-v1" and
            request.get("kernel_ref") == status.get("kernel_ref") == ref and
            request.get("training_requested") is True and status.get("training_requested") is True and
            request.get("promotion_authorized") is False and status.get("production_approved") is False and
            status.get("state") == "completed_candidate_not_promoted" and
            status.get("resume_checkpoint_manifest_sha256") == expected_manifest,
            "not an approved completed Kaggle candidate")
    commit = kaggle.require_match(kaggle.GIT_RE, request.get("source_commit"), "source commit")
    require(status.get("source_commit") == commit, "source commit mismatch")
    run = read_json(paths["completed-run.json"])
    marker = read_json(paths["CANDIDATE_NOT_PRODUCTION.json"])
    tc, metrics, lineage = (run.get(key, {}) for key in
                            ("training_config", "actual_training_metrics", "resume"))
    require(run.get("schema") == "vishtuti-training-run-v1" and run.get("status") == "completed" and
            run.get("code_commit") == commit and run.get("phase") == "pretraining" and
            run.get("output_checkpoint_sha256") == hashes["model.safetensors"] and
            run.get("tokenizer_sha256") == hashes["tokenizer.json"] and
            run.get("consumption", {}).get("log_sha256") == hashes["consumption.jsonl"] and
            marker.get("status") == "CANDIDATE_NOT_PRODUCTION" and
            marker.get("learning_verified") is False and marker.get("test_data_read") is False and
            marker.get("output_checkpoint_sha256") == hashes["model.safetensors"],
            "completed-run or candidate marker mismatch")
    stage = int_field(manifest.get("stage_length_cap"), "stage", 1)
    start = int_field(manifest.get("session_start_cursor"), "start")
    end = int_field(manifest.get("next_segment_cursor"), "end", 1)
    total = int_field(manifest.get("stage_segment_count"), "stage segment count", 1)
    steps = int_field(metrics.get("successful_steps"), "successful steps", 1)
    prior = int_field(lineage.get("prior_optimizer_steps"), "prior steps")
    cumulative = int_field(manifest.get("cumulative_successful_steps"), "cumulative steps", 1)
    tokens = int_field(metrics.get("supervised_next_tokens"), "supervised tokens", 1)
    parent = manifest.get("parent_manifest_sha256")
    if parent is not None:
        hash_label(parent)
        require(parent != expected_manifest and prior > 0, "invalid parent")
    else:
        require(prior == start == 0 and lineage.get("mode") == "initial-random", "invalid fresh lineage")
    require(0 <= start < end <= total and steps == end - start and
            cumulative == prior + steps == metrics.get("optimizer_steps_total") and
            parent == lineage.get("parent_manifest_sha256") and
            start == lineage.get("stage_start_cursor") and
            stage == tc.get("stage_length_cap") == request.get("actual_training_length") and
            tc.get("profile") == request.get("profile") and valid_stage(tc.get("profile"), stage) and
            tc.get("optimizer") == request.get("optimizer") in {"adamw", "adafactor"} and
            steps == tc.get("max_steps") == request.get("max_steps") and
            tokens == marker.get("supervised_training_tokens"),
            "inconsistent checkpoint counters or training settings")
    bundle = hash_label(request.get("manifest_bundle_sha256"))
    require(1 <= steps <= 1000 and tokens >= steps and tokens <= steps * (stage - 1), "invalid step or supervised token count")
    return {
        "schema": "vishtuti-r2-checkpoint-index-v1",
        "summary": {"kernel_ref": ref, "source_commit": commit, "profile": request["profile"],
                    "stage_length": stage, "session_start_cursor": start, "next_segment_cursor": end,
                    "stage_segment_count": total, "successful_steps": steps,
                    "prior_optimizer_steps": prior, "cumulative_successful_steps": cumulative,
                    "session_supervised_tokens": tokens, "resume_manifest_sha256": expected_manifest,
                    "parent_manifest_sha256": parent, "manifest_bundle_sha256": bundle,
                    "model_sha256": hashes["model.safetensors"], "tokenizer_sha256": hashes["tokenizer.json"],
                    "status": "completed_candidate_not_promoted"},
        "files": {name: {"sha256": hashes[name], "bytes": sizes[name]} for name in FILES},
    }


def prefix(digest):
    return "scratch-checkpoints/v1/" + hash_label(digest) + "/"


def validate_index(index, digest):
    require(index.get("schema") == "vishtuti-r2-checkpoint-index-v1" and
            index.get("summary", {}).get("resume_manifest_sha256") == digest and
            set(index.get("files", {})) == set(FILES), "invalid archive index")
    total = 0
    for name, meta in index["files"].items():
        require(isinstance(meta, dict) and set(meta) == {"bytes", "sha256"}, "invalid object metadata")
        cap = MAX_SMALL if name in META else MAX_JSON if name.endswith(".json") else MAX_FILE
        total += int_field(meta["bytes"], "object bytes", 1)
        require(meta["bytes"] <= cap, "oversized object")
        hash_label(meta["sha256"])
    require(total <= MAX_TOTAL and index["files"][resume.MANIFEST]["sha256"] == digest,
            "invalid archive size or resume manifest reference")


class R2:
    """S3 API using reviewed AWS CLI; conditional writes never replace an object."""
    def __init__(self, account, bucket):
        require(isinstance(account, str) and re.fullmatch(r"[a-f0-9]{32}", account),
                "invalid R2 account id")
        require(isinstance(bucket,str) and bool(bucket.strip()),
                "R2_BUCKET is missing; configure it as a repository variable or protected environment secret")
        bucket=bucket.strip()
        require(re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket),
                "R2_BUCKET must be the exact lowercase bucket name, not an endpoint URL")
        require(os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"),
                "R2 credentials must be supplied through scoped environment secrets")
        self.endpoint = "https://" + account + ".r2.cloudflarestorage.com"
        self.bucket = bucket

    def probe(self):
        env = dict(os.environ, AWS_MAX_ATTEMPTS="1", AWS_PAGER="", AWS_DEFAULT_REGION="auto")
        result = subprocess.run(["aws", "s3api", "head-bucket", "--endpoint-url", self.endpoint,
                                 "--bucket", self.bucket, "--no-cli-pager"],
                                env=env, capture_output=True, check=False)
        require(result.returncode == 0, "R2 bucket access check failed")

    def call(self, operation, key, *args):
        env = dict(os.environ, AWS_MAX_ATTEMPTS="1", AWS_PAGER="", AWS_DEFAULT_REGION="auto")
        cmd = ["aws", "s3api", operation, "--endpoint-url", self.endpoint, "--bucket",
               self.bucket, "--key", key, "--no-cli-pager", "--output", "json", *args]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError("R2 " + operation + " failed; inspect credentials/object state before retry")
        return json.loads(result.stdout or "{}")

    def get(self, key, dest, cap):
        require(not dest.exists() and not dest.is_symlink(), "restore destination exists")
        head = self.call("head-object", key)
        size = int_field(head.get("ContentLength"), "R2 content length", 1)
        require(size <= cap and isinstance(head.get("ETag"), str), "remote object size/ETag invalid")
        self.call("get-object", key, "--if-match", head["ETag"], str(dest))
        require(bounded(dest, cap) == size, "remote object length changed")

    def put_once(self, key, path):
        # Only a conditional create; a conflict or uncertain response is checked by readback.
        try:
            self.call("put-object", key, "--if-none-match", "*", "--body", str(path))
        except RuntimeError:
            pass
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = Path(tmp) / "verify"
            self.get(key, downloaded, bounded(path, MAX_FILE))
            require(downloaded.stat().st_size == path.stat().st_size and
                    file_digest(downloaded) == file_digest(path), "existing R2 object differs")


def backup(store, root, owner, ref, manifest_sha):
    paths = path_map(root, owner, ref)
    index = inspect(paths, owner, ref, manifest_sha)
    validate_index(index, manifest_sha)
    base = prefix(manifest_sha)
    for name, path in paths.items():
        require(file_digest(path) == index["files"][name]["sha256"], "local checkpoint changed")
        store.put_once(base + name, path)
    # Index is the completion marker and is written only after every payload readback.
    with tempfile.TemporaryDirectory() as temp:
        index_file = Path(temp) / INDEX
        index_file.write_bytes(canonical(index))
        store.put_once(base + INDEX, index_file)
        index_sha = file_digest(index_file)
    return dict(index["summary"], archive_index_sha256=index_sha, archive_prefix=base,
                archive_status="verified_private_r2", production_approved=False)


def restore(store, output, owner, ref, manifest_sha, index_sha):
    hash_label(index_sha)
    base = prefix(manifest_sha)
    require(not output.exists() and not output.is_symlink(), "restore directory already exists")
    require(output.parent.is_dir(), "restore parent missing")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "verified"
        candidate.mkdir()
        store.get(base + INDEX, candidate / INDEX, MAX_SMALL)
        require(file_digest(candidate / INDEX) == index_sha, "untrusted archive index digest")
        index = read_json(candidate / INDEX, MAX_SMALL)
        validate_index(index, manifest_sha)
        for name, meta in index["files"].items():
            path = candidate / name
            store.get(base + name, path, meta["bytes"])
            require(path.stat().st_size == meta["bytes"] and file_digest(path) == meta["sha256"],
                    "restored object integrity failure")
        verified = inspect(path_map(candidate, owner, ref, flat=True), owner, ref, manifest_sha)
        require(verified == index, "archive summary mismatch")
        candidate.rename(output)
    return dict(index["summary"], archive_index_sha256=index_sha, archive_prefix=base,
                archive_status="verified_private_r2", production_approved=False)


def register(registry, receipt):
    """Append reviewed metadata only; parent must precede child, never replace a record."""
    require(registry.get("schema") == REGISTRY_SCHEMA and isinstance(registry.get("checkpoints"), list),
            "invalid registry")
    expected_keys = {"kernel_ref", "source_commit", "profile", "stage_length", "session_start_cursor",
                     "next_segment_cursor", "stage_segment_count", "successful_steps", "prior_optimizer_steps",
                     "cumulative_successful_steps", "session_supervised_tokens", "resume_manifest_sha256",
                     "parent_manifest_sha256", "manifest_bundle_sha256", "model_sha256", "tokenizer_sha256",
                     "status", "archive_index_sha256", "archive_prefix", "archive_status", "production_approved"}
    require(set(receipt) == expected_keys, "registry receipt must contain only approved summary fields")
    ref = receipt["kernel_ref"]
    kaggle.validate_kernel_ref(ref.split("/")[0], ref)
    kaggle.require_match(kaggle.GIT_RE, receipt["source_commit"], "source commit")
    digest = hash_label(receipt["resume_manifest_sha256"])
    for key in ("archive_index_sha256", "manifest_bundle_sha256", "model_sha256", "tokenizer_sha256"):
        hash_label(receipt[key])
    require(receipt["profile"] in kaggle.PROFILES and receipt["archive_prefix"] == prefix(digest) and
            receipt["archive_status"] == "verified_private_r2" and
            receipt["status"] == "completed_candidate_not_promoted" and receipt["production_approved"] is False,
            "unverified archive status")
    stage, steps, prior, end, start, size, cumulative, tokens = [
        int_field(receipt[k], k) for k in
        ("stage_length", "successful_steps", "prior_optimizer_steps", "next_segment_cursor",
         "session_start_cursor", "stage_segment_count", "cumulative_successful_steps",
         "session_supervised_tokens")]
    require(valid_stage(receipt["profile"], stage) and 1 <= steps <= 1000 and 0 <= start < end <= size and
            steps == end-start and cumulative == prior+steps and steps <= tokens <= steps*(stage-1),
            "invalid registry counters")
    rows = registry["checkpoints"]
    by_digest = {r["resume_manifest_sha256"]: r for r in rows}
    require(len(by_digest) == len(rows), "duplicate registry entry")
    if digest in by_digest:
        require(by_digest[digest] == receipt, "conflicting immutable receipt")
        return registry
    require(all(r["kernel_ref"] != ref for r in rows), "duplicate kernel lineage")
    parent = receipt["parent_manifest_sha256"]
    if parent is None:
        require(prior == start == 0, "invalid initial checkpoint")
    else:
        hash_label(parent)
        require(parent in by_digest, "register verified parent before child")
        p = by_digest[parent]
        require(prior == p["cumulative_successful_steps"] and
                receipt["profile"] == p["profile"] and
                receipt["tokenizer_sha256"] == p["tokenizer_sha256"] and
                receipt["manifest_bundle_sha256"] == p["manifest_bundle_sha256"],
                "registry parent lineage mismatch")
        if stage == p["stage_length"]:
            require(start == p["next_segment_cursor"] and size == p["stage_segment_count"],
                    "same stage registry cursor mismatch")
        else:
            curriculum = [32,64] if receipt["profile"]=="smoke" else [
                512,1024,2048,4096,8192,16384,32768,65536,131072,200000]
            require(p["stage_length"] in curriculum and stage in curriculum and
                    curriculum.index(stage) == curriculum.index(p["stage_length"])+1 and start==0,
                    "invalid next-stage checkpoint")
    return {"schema": REGISTRY_SCHEMA, "checkpoints": [*rows, receipt]}


def audit_registry(registry):
    checked = {"schema": REGISTRY_SCHEMA, "checkpoints": []}
    require(registry.get("schema") == REGISTRY_SCHEMA and isinstance(registry.get("checkpoints"), list),
            "invalid registry")
    for row in registry["checkpoints"]:
        new = register(checked, row)
        require(len(new["checkpoints"]) == len(checked["checkpoints"])+1, "duplicate registry row")
        checked = new


def write_new(path, data):
    with path.open("xb") as stream:
        stream.write(canonical(data))


def workflow():
    env = os.environ
    require(env.get("GITHUB_REF") == "refs/heads/main", "checkpoint operations require reviewed main")
    mode = env["OPERATION"]
    if mode == "check":
        report = {"r2_bucket_reachable":False, "kaggle_api_reachable":False,
                  "gpu_tested":False, "r2_write_tested":False}
        try:
            store = R2(env.get("R2_ACCOUNT_ID",""), env.get("R2_MODEL_BUCKET",""))
            store.probe()
            report["r2_bucket_reachable"] = True
        except (ValueError, RuntimeError, OSError) as error:
            # Only our fixed diagnostic messages are safe to report; do not include CLI stderr.
            allowed = {"invalid R2 account id",
                       "R2_BUCKET is missing; configure it as a repository variable or protected environment secret",
                       "R2_BUCKET must be the exact lowercase bucket name, not an endpoint URL",
                       "R2 credentials must be supplied through scoped environment secrets",
                       "R2 bucket access check failed"}
            report["r2_error"] = str(error) if str(error) in allowed else "R2 check failed"
        try:
            require(bool(env.get("KAGGLE_API_TOKEN")), "Kaggle token missing")
            result = subprocess.run(["kaggle", "kernels", "list", "--mine"], capture_output=True, check=False)
            require(result.returncode == 0, "Kaggle read-only API check failed")
            report["kaggle_api_reachable"] = True
        except (ValueError, OSError) as error:
            report["kaggle_error"] = "Kaggle token missing" if str(error)=="Kaggle token missing" else "Kaggle read-only API check failed"
        write_new(Path("connection-report.json"), report)
        require(report["r2_bucket_reachable"] and report["kaggle_api_reachable"],
                "One or more read-only checks failed; see sanitized connection-report.json")
        return
    require(env.get("CONFIRM_TRANSFER") == "true" and env.get("GITHUB_RUN_ATTEMPT") == "1",
            "fresh explicitly confirmed transfer required")
    owner, ref = env["KAGGLE_OWNER"], env["KERNEL_REF"]
    kaggle.validate_kernel_ref(owner, ref)
    manifest_sha = hash_label(env["RESUME_MANIFEST_SHA256"])
    store = R2(env["R2_ACCOUNT_ID"], env["R2_MODEL_BUCKET"])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        if mode == "archive":
            downloaded = root / "downloaded"
            downloaded.mkdir()
            # Match only the explicit candidate contents and request/status, not arbitrary outputs.
            slug = ref.split("/")[1]
            files = "|".join(re.escape(n) for n in (*resume.PAYLOADS, resume.MANIFEST))
            pattern = r"^(?:KAGGLE_RUN_(?:REQUEST|STATUS)\.json|candidate-" + re.escape(slug) + "/(?:" + files + "))$"
            kaggle.execute(["kaggle", "kernels", "output", ref, "-p", str(downloaded), "--file-pattern", pattern])
            receipt = backup(store, downloaded, owner, ref, manifest_sha)
        elif mode in ("verify-restore", "restore-private"):
            output = root / "restored"
            receipt = restore(store, output, owner, ref, manifest_sha, env["ARCHIVE_INDEX_SHA256"])
            if mode == "restore-private":
                slug = "vishtuti-scratch-restore-" + kaggle.require_match(kaggle.RUN_RE, env["GITHUB_RUN_ID"], "run id")
                restored_ref = kaggle.validate_dataset_ref(owner + "/" + slug)
                # Kaggle accepts only a declaration; owner verifies rights before private transfer.
                write_new(output / "dataset-metadata.json", {"id":restored_ref,
                    "title":"Vishtuti checkpoint restore " + env["GITHUB_RUN_ID"],
                    "description":"Private owner-controlled checkpoint; internal training continuation only, no public redistribution or release.",
                    "licenses":[{"name":"other"}]})
                kaggle.execute(["kaggle", "datasets", "create", "-p", str(output), "--keep-tabular"])
                write_new(Path("restore-dataset-report.json"), {"dataset_ref":restored_ref,
                    "source_kernel_ref":ref, "resume_manifest_sha256":manifest_sha,
                    "archive_index_sha256":receipt["archive_index_sha256"], "state":"private_creation_requested"})
        else:
            raise ValueError("unsupported archive operation")
        write_new(Path("checkpoint-receipt.json"), receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("workflow")
    verify = commands.add_parser("audit-registry")
    verify.add_argument("--registry", type=Path, required=True)
    add = commands.add_parser("register")
    add.add_argument("--registry", type=Path, required=True)
    add.add_argument("--receipt", type=Path, required=True)
    add.add_argument("--output", type=Path, required=True)
    local = commands.add_parser("restore-local")
    local.add_argument("--owner", required=True)
    local.add_argument("--kernel-ref", required=True)
    local.add_argument("--manifest-sha", required=True)
    local.add_argument("--index-sha", required=True)
    local.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "workflow":
        workflow()
    elif args.command == "audit-registry":
        audit_registry(read_json(args.registry))
    elif args.command == "register":
        registry = read_json(args.registry)
        audit_registry(registry)
        write_new(args.output, register(registry, read_json(args.receipt)))
    else:
        store = R2(os.environ["R2_ACCOUNT_ID"], os.environ["R2_MODEL_BUCKET"])
        restore(store, args.output, args.owner, args.kernel_ref, args.manifest_sha, args.index_sha)


if __name__ == "__main__":
    main()
