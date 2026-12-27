"""Package an exact repo revision and manage explicit Kaggle scratch-model jobs.

Default/plan path is offline. No credentials in source, packages, or reports.
All Kaggle commands are argument lists; never shell-interpolate workflow input.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SOURCE_FILES = ("tools/train_scratch.py", "tools/scratch_model.py", "tools/scratch_resume.py",
                "tools/segment_stream.py", "tools/data_ledger.py", "configs/scratch_profiles.json")
DATA_FILES = {
    "train_data": "train/train.jsonl",
    "train_manifest": "train/manifest.json",
    "validation_data": "validation/validation.jsonl",
    "validation_manifest": "validation/manifest.json",
    "test_manifest": "test/manifest.json",
}
FLAT_DATA_FILES = {"train_data": "train.jsonl", "train_manifest": "train-manifest.json",
                   "validation_data": "validation.jsonl", "validation_manifest": "validation-manifest.json",
                   "test_manifest": "test-manifest.json"}
MANIFEST_KEYS = ("train_manifest", "validation_manifest", "test_manifest")
PROFILES = {"smoke", "starter", "medium", "large"}
LENGTHS = {32, 64, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 200000}
ACCELERATORS = {"NvidiaTeslaT4"}
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,49}")
HEX_RE = re.compile(r"[0-9a-f]{64}")
GIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
RUN_RE = re.compile(r"[1-9][0-9]{0,19}")
KERNEL_RE = re.compile(r"vishtuti-scratch-[1-9][0-9]{0,19}")
STATUS_FILE_PATTERN = r"^KAGGLE_RUN_(REQUEST|STATUS)\.json$"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def require_match(regex, value, field):
    if not isinstance(value, str) or regex.fullmatch(value) is None:
        raise ValueError(f"invalid {field}")
    return value


def validate_dataset_ref(ref: str) -> str:
    parts = ref.split("/")
    if len(parts) != 2:
        raise ValueError("dataset reference must be owner/dataset")
    for part in parts:
        require_match(NAME_RE, part, "dataset owner or slug")
    return ref


def make_kernel_ref(owner: str, run_id: str) -> str:
    require_match(NAME_RE, owner, "Kaggle owner")
    require_match(RUN_RE, run_id, "GitHub run ID")
    return f"{owner}/vishtuti-scratch-{run_id}"


def validate_kernel_ref(owner: str, ref: str) -> str:
    require_match(NAME_RE, owner, "Kaggle owner")
    parts = ref.split("/")
    if len(parts) != 2 or parts[0] != owner or KERNEL_RE.fullmatch(parts[1]) is None:
        raise ValueError("only this owner's Vishtuti scratch kernel references are allowed")
    return ref


def bundle_hash(root: Path) -> str:
    """Hash exact three manifest files in fixed logical-key order (not corpus data)."""
    values = {}
    base = root.resolve(strict=True)
    layouts = [layout for layout in (DATA_FILES, FLAT_DATA_FILES)
               if all((base / layout[key]).is_file() for key in MANIFEST_KEYS)]
    if len(layouts) != 1:
        raise ValueError("expected exactly one complete nested or flat dataset manifest layout")
    layout = layouts[0]
    for key in MANIFEST_KEYS:
        path = (base / layout[key]).resolve(strict=True)
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError("manifest path escapes dataset root")
        values[key] = sha256_bytes(path.read_bytes())
    return sha256_bytes(canonical(values))


def make_resume_request(*, owner: str, run_id: str, commit: str, mode: str,
                        parent_kernel_ref: str, parent_manifest_sha256: str,
                        dataset_ref: str, manifests_sha256: str, settings: dict,
                        confirm_submit: bool = False, run_attempt: int = 1,
                        parent_restore_dataset_ref: str = "", parent_archive_index_sha256: str = "") -> dict:
    """Resume never means fresh initialization. The remote trainer rechecks every parent byte."""
    if mode not in {"plan","stage","submit"}:
        raise ValueError("invalid resume mode")
    fields = {"profile","max_length","max_steps","memory_budget_gib",
              "timeout_seconds","optimizer","resume_next_stage"}
    if not isinstance(settings, dict) or set(settings) != fields:
        raise ValueError("resume settings must have exactly the documented fields")
    if type(settings["resume_next_stage"]) is not bool:
        raise ValueError("resume_next_stage must be an explicit boolean")
    steps=settings["max_steps"]
    if type(steps) is not int or not 1<=steps<=1000:
        raise ValueError("resume requires 1..1000 additional optimizer steps")
    validate_kernel_ref(owner,parent_kernel_ref)
    require_match(HEX_RE,parent_manifest_sha256,"approved parent resume manifest SHA-256")
    validate_dataset_ref(dataset_ref)
    require_match(HEX_RE,manifests_sha256,"approved three-manifest bundle SHA-256")
    # Base planner validates all shared bounds but cannot accept long fresh submits.
    req=make_request(owner=owner,run_id=run_id,commit=commit,mode="plan",
        profile=settings["profile"],max_length=settings["max_length"],dataset_ref=dataset_ref,
        manifests_sha256=manifests_sha256,memory_budget_gib=settings["memory_budget_gib"],
        timeout_seconds=settings["timeout_seconds"],optimizer=settings["optimizer"])
    if parent_kernel_ref==req["kernel_ref"] or dataset_ref.split("/")[1]==parent_kernel_ref.split("/")[1]:
        raise ValueError("new kernel, parent kernel and corpus must not collide")
    if bool(parent_restore_dataset_ref) != bool(parent_archive_index_sha256):
        raise ValueError("restored parent requires both private dataset and approved archive index digest")
    if parent_restore_dataset_ref:
        validate_dataset_ref(parent_restore_dataset_ref)
        restore_owner, restore_slug = parent_restore_dataset_ref.split("/")
        if (restore_owner != owner or re.fullmatch(r"vishtuti-scratch-restore-[1-9][0-9]{0,19}", restore_slug) is None
                or parent_restore_dataset_ref == dataset_ref):
            raise ValueError("restored parent must be an owned distinct checkpoint dataset")
        require_match(HEX_RE, parent_archive_index_sha256, "approved archive index SHA-256")
    training=mode=="submit"
    if training and (confirm_submit is not True or run_attempt!=1):
        raise ValueError("resume submit requires explicit confirmation and a fresh dispatch")
    req.update(mode=mode,training_requested=training,max_steps=steps if training else 0,
               accelerator="NvidiaTeslaT4" if training else None,
               resume={"parent_kernel_ref":parent_kernel_ref,"parent_manifest_sha256":parent_manifest_sha256,
                       "next_stage":settings["resume_next_stage"],"planned_additional_steps":steps})
    if parent_restore_dataset_ref:
        req["resume"].update(parent_restore_dataset_ref=parent_restore_dataset_ref,
                             parent_archive_index_sha256=parent_archive_index_sha256)
    return req


def make_request(*, owner: str, run_id: str, commit: str, profile: str, max_length: int,
                 mode: str, dataset_ref: str = "", manifests_sha256: str = "",
                 max_steps: int = 0, memory_budget_gib: int = 15, timeout_seconds: int = 3600,
                 optimizer: str = "adafactor",
                 confirm_submit: bool = False, run_attempt: int = 1) -> dict:
    require_match(GIT_RE, commit, "source Git commit")
    if mode not in {"plan", "stage", "submit"}:
        raise ValueError("invalid package mode")
    if profile not in PROFILES or type(max_length) is not int or max_length not in LENGTHS:
        raise ValueError("unsupported profile or training-length stage")
    if (profile == "smoke" and max_length > 64) or (profile != "smoke" and max_length < 512):
        raise ValueError("smoke supports 32/64; other profiles start at 512")
    if optimizer not in {"adamw", "adafactor"}:
        raise ValueError("unsupported optimizer")
    if type(memory_budget_gib) is not int or not 1 <= memory_budget_gib <= 16:
        raise ValueError("Kaggle T4 budget must be within one device's 16 GiB ceiling; do not sum GPUs")
    if type(timeout_seconds) is not int or not 300 <= timeout_seconds <= 21600:
        raise ValueError("request bounded timeout 300..21600 seconds")
    if dataset_ref or manifests_sha256:
        validate_dataset_ref(dataset_ref)
        require_match(HEX_RE, manifests_sha256, "three-manifest bundle SHA-256")
    training = mode == "submit"
    if training:
        if max_length > 2048:
            raise ValueError("initial scratch submission is limited to 2048; use verified continuation for longer stages")
        if confirm_submit is not True or run_attempt != 1:
            raise ValueError("submit requires explicit confirmation and a fresh dispatch, not a retry")
        if not dataset_ref or not manifests_sha256:
            raise ValueError("submit requires dataset reference and expected manifest bundle hash")
        if type(max_steps) is not int or not 1 <= max_steps <= 1000:
            raise ValueError("one Kaggle run must specify 1..1000 optimizer steps")
    return {
        "schema": "vishtuti-kaggle-request-v1",
        "kernel_ref": make_kernel_ref(owner, run_id), "source_commit": commit,
        "profile": profile, "optimizer": optimizer, "target_context": 200000, "actual_training_length": max_length,
        "memory_budget_gib": memory_budget_gib, "max_steps": max_steps if training else 0,
        "timeout_seconds": timeout_seconds, "accelerator": "NvidiaTeslaT4" if training else None,
        "dataset_ref": dataset_ref or None, "manifest_bundle_sha256": manifests_sha256 or None,
        "mode": mode, "training_requested": training,
        "promotion_authorized": False,
    }


def source_payload(repo: Path) -> dict:
    root = repo.resolve(strict=True)
    result = {}
    for rel in SOURCE_FILES:
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"source path outside repository: {rel}")
        data = path.read_bytes()
        if len(data) > 2 * 1024 * 1024:
            raise ValueError("unexpectedly large packaged source")
        result[rel] = {"sha256": sha256_bytes(data), "base64": base64.b64encode(data).decode("ascii")}
    return result


# A fixed script from reviewed source, not a downloaded branch or arbitrary shell command.
BOOTSTRAP = r'''# Vishtuti reproducible Kaggle scratch package; no model publication.
import base64, hashlib, json, os, pathlib, subprocess, sys, tempfile

REQUEST = json.loads(REQUEST_JSON)
FILES = json.loads(FILES_JSON)
WORK = pathlib.Path("/kaggle/working")
WORK.mkdir(exist_ok=True)
request_path = WORK / "KAGGLE_RUN_REQUEST.json"
with request_path.open("x", encoding="utf-8") as file:
    file.write(json.dumps(REQUEST, sort_keys=True, indent=2) + "\n")
status_path = WORK / "KAGGLE_RUN_STATUS.json"

def finish(state, resume_digest=None):
    report = {"schema": "vishtuti-kaggle-status-v1",
              "kernel_ref": REQUEST["kernel_ref"], "source_commit": REQUEST["source_commit"],
              "state": state, "training_requested": REQUEST["training_requested"],
              "production_approved": False}
    if resume_digest is not None:
        report["resume_checkpoint_manifest_sha256"] = resume_digest
    with status_path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, sort_keys=True, indent=2) + "\n")

def bounded_json(root, filename):
    path = root / filename
    if (not path.is_file() or not path.resolve(strict=True).is_relative_to(root)
            or path.stat().st_size > 64*1024):
        raise ValueError("invalid prior Kaggle metadata file")
    return json.loads(path.read_text(encoding="utf-8"))

def manifest_digest(root):
    path = root / "RESUME_CHECKPOINT.json"
    if (not path.is_file() or not path.resolve(strict=True).is_relative_to(root)
            or path.stat().st_size > 16*1024**2):
        raise ValueError("completed candidate lacks a bounded resume manifest")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verified_parent(input_root, source):
    resume=REQUEST["resume"]
    owner, slug = resume["parent_kernel_ref"].split("/")
    root = input_root.resolve(strict=True)
    restored=resume.get("parent_restore_dataset_ref")
    if restored:
        restore_owner, restore_slug=restored.split("/")
        locations=(root / restore_slug, root / "datasets" / restore_owner / restore_slug, root / restore_owner / restore_slug)
    else:
        locations=(root / slug,root / "notebooks" / owner / slug,root / owner / slug)
    found={p.resolve(strict=True) for p in locations if p.is_dir()}
    if len(found)!=1:
        raise ValueError("approved prior Kaggle kernel must resolve to exactly one mounted directory")
    prior=found.pop()
    if not prior.is_relative_to(root):
        raise ValueError("prior kernel mount escapes input root")
    request=bounded_json(prior,"KAGGLE_RUN_REQUEST.json")
    status=bounded_json(prior,"KAGGLE_RUN_STATUS.json")
    if (request.get("schema")!="vishtuti-kaggle-request-v1"
            or status.get("schema")!="vishtuti-kaggle-status-v1"
            or request.get("kernel_ref")!=resume["parent_kernel_ref"]
            or status.get("kernel_ref")!=resume["parent_kernel_ref"]
            or request.get("source_commit")!=status.get("source_commit")
            or request.get("training_requested") is not True
            or status.get("training_requested") is not True
            or status.get("state")!="completed_candidate_not_promoted"
            or status.get("production_approved") is not False
            or request.get("dataset_ref")!=REQUEST["dataset_ref"]
            or request.get("manifest_bundle_sha256")!=REQUEST["manifest_bundle_sha256"]
            or request.get("profile")!=REQUEST["profile"]
            or request.get("optimizer")!=REQUEST["optimizer"]):
        raise ValueError("prior completed run metadata differs from approved resume request")
    old_length=request.get("actual_training_length")
    new_length=REQUEST["actual_training_length"]
    if resume["next_stage"]:
        curriculum=([32,64] if REQUEST["profile"]=="smoke" else
                    json.loads((source/"configs/scratch_profiles.json").read_text())["curriculum"])
        if old_length not in curriculum or new_length not in curriculum or curriculum.index(new_length)!=curriculum.index(old_length)+1:
            raise ValueError("next-stage resume must advance exactly one stage")
    elif old_length!=new_length:
        raise ValueError("same-stage resume requires the prior training length")
    if restored:
        archive=bounded_json(prior,"ARCHIVE_INDEX.json")
        if (hashlib.sha256((prior/"ARCHIVE_INDEX.json").read_bytes()).hexdigest()!=resume["parent_archive_index_sha256"]
                or archive.get("schema")!="vishtuti-r2-checkpoint-index-v1"
                or archive.get("summary",{}).get("resume_manifest_sha256")!=resume["parent_manifest_sha256"]
                or archive.get("summary",{}).get("kernel_ref")!=resume["parent_kernel_ref"]):
            raise ValueError("restored private dataset archive index mismatch")
        for name in ("KAGGLE_RUN_REQUEST.json","KAGGLE_RUN_STATUS.json"):
            if hashlib.sha256((prior/name).read_bytes()).hexdigest()!=archive.get("files",{}).get(name,{}).get("sha256"):
                raise ValueError("restored Kaggle metadata checksum differs")
        candidate=prior
    else:
        candidate=(prior / ("candidate-" + slug)).resolve(strict=True)
    if not candidate.is_dir() or not candidate.is_relative_to(prior):
        raise ValueError("prior candidate path escaped mounted kernel")
    digest=manifest_digest(candidate)
    if (digest!=resume["parent_manifest_sha256"]
            or status.get("resume_checkpoint_manifest_sha256")!=digest):
        raise ValueError("prior mounted resume manifest differs from approved digest")
    return candidate

try:
    with tempfile.TemporaryDirectory(prefix="vishtuti-reviewed-", dir=WORK) as temp:
        source = pathlib.Path(temp)
        for rel, item in FILES.items():
            path = source / rel
            if not path.resolve().is_relative_to(source.resolve()):
                raise ValueError("source path escaped package")
            raw = base64.b64decode(item["base64"], validate=True)
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("packaged source digest mismatch")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                file.write(raw)
        args = [sys.executable, str(source / "tools/train_scratch.py"),
                "--profile", REQUEST["profile"], "--max-length", str(REQUEST["actual_training_length"]),
                "--memory-budget-gib", str(REQUEST["memory_budget_gib"]), "--optimizer", REQUEST["optimizer"]]
        if REQUEST["dataset_ref"]:
            owner, slug = REQUEST["dataset_ref"].split("/")
            input_root = pathlib.Path("/kaggle/input")
            candidates = {p.resolve(strict=True) for p in (input_root / slug, input_root / "datasets" / owner / slug, input_root / owner / slug)
                          if p.is_dir()}
            if len(candidates) != 1:
                raise ValueError("approved Kaggle dataset must resolve to exactly one mounted directory")
            dataset_root = candidates.pop()
            if not dataset_root.is_relative_to(input_root.resolve()):
                raise ValueError("approved Kaggle dataset mount escapes input root")
            layouts = [layout for layout in (DATA_FILES, FLAT_DATA_FILES)
                       if all((dataset_root / rel).is_file() for rel in layout.values())]
            if len(layouts) != 1:
                raise ValueError("expected exactly one complete nested or flat dataset layout")
            data_paths = {key: dataset_root / rel for key, rel in layouts[0].items()}
            for key, path in data_paths.items():
                if not path.resolve(strict=True).is_relative_to(dataset_root) or not path.is_file():
                    raise ValueError("dataset input path invalid")
            digests = {key: hashlib.sha256(data_paths[key].read_bytes()).hexdigest() for key in MANIFEST_KEYS}
            b = json.dumps(digests, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if hashlib.sha256(b).hexdigest() != REQUEST["manifest_bundle_sha256"]:
                raise ValueError("Kaggle dataset manifests differ from approved bundle hash")
            for key, path in data_paths.items():
                args.extend(["--" + key.replace("_", "-"), str(path)])
        if REQUEST["training_requested"]:
            run_slug=REQUEST["kernel_ref"].split("/")[1]
            output = WORK / ("candidate-" + run_slug)
            args.extend(["--train", "--max-steps", str(REQUEST["max_steps"]), "--output", str(output),
                         "--code-commit", REQUEST["source_commit"], "--device", "cuda", "--run-id",run_slug])
            if REQUEST.get("resume"):
                parent=verified_parent(pathlib.Path("/kaggle/input"),source)
                args.extend(["--resume-from",str(parent),"--resume-manifest-sha256",REQUEST["resume"]["parent_manifest_sha256"]])
                if REQUEST["resume"]["next_stage"]:
                    args.append("--resume-next-stage")
        subprocess.run(args, cwd=source, check=True)
        if REQUEST["training_requested"]:
            # A report records an expected digest only. The later trainer
            # still verifies the parent manifest and every checkpoint payload.
            digest=manifest_digest(output.resolve(strict=True))
            finish("completed_candidate_not_promoted",digest)
        else:
            finish("dry_run_completed")
except Exception:
    finish("failed")
    raise
'''


def package(repo: Path, output: Path, request: dict) -> dict:
    files = source_payload(repo)
    full_request = dict(request)
    full_request["packaged_source_sha256"] = {name: item["sha256"] for name, item in files.items()}
    resume_info = request.get("resume") or {}
    restored = resume_info.get("parent_restore_dataset_ref")
    dataset_source = request["dataset_ref"]
    if "dataset_version" in request:
        version = request["dataset_version"]
        if not dataset_source or type(version) is not int or version < 1:
            raise ValueError("invalid pinned dataset version")
        dataset_source += "/" + str(version)
    metadata = {
        "id": request["kernel_ref"],
        "title": "Vishtuti scratch " + request["kernel_ref"].split("-")[-1],
        "code_file": "kernel.py",
        "language": "python", "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(request["training_requested"]),
        "enable_internet": False,
        "dataset_sources": ([dataset_source] if dataset_source else []) + ([restored] if restored else []),
        "competition_sources": [], "kernel_sources": [resume_info["parent_kernel_ref"]] if resume_info and not restored else [], "model_sources": [],
    }
    if request["training_requested"]:
        if request.get("accelerator") not in ACCELERATORS:
            raise ValueError("invalid explicit accelerator for training metadata")
        metadata["machine_shape"] = request["accelerator"]
    program = ("REQUEST_JSON = " + repr(json.dumps(full_request, ensure_ascii=False, sort_keys=True)) + "\n"
               + "FILES_JSON = " + repr(json.dumps(files, sort_keys=True)) + "\n"
               + "DATA_FILES = " + repr(DATA_FILES) + "\n"
               + "FLAT_DATA_FILES = " + repr(FLAT_DATA_FILES) + "\n"
               + "MANIFEST_KEYS = " + repr(MANIFEST_KEYS) + "\n" + BOOTSTRAP)
    compile(program, str(output / "kernel.py"), "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("kernel-metadata.json", metadata), ("run-request.json", full_request)):
        (output / name).write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (output / "kernel.py").write_text(program, encoding="utf-8")
    return full_request


def push_command(bundle: Path, request: dict) -> list[str]:
    mode = request["mode"]
    if mode not in {"stage", "submit"}:
        raise ValueError("plan never calls Kaggle")
    cmd = ["kaggle", "kernels", "push", "-p", str(bundle)]
    if mode == "stage":
        return cmd + ["--no-run"]
    if not request["training_requested"] or request["accelerator"] not in ACCELERATORS:
        raise ValueError("invalid training request")
    return cmd + ["--accelerator", request["accelerator"], "--timeout", str(request["timeout_seconds"])]


def collect_command(owner: str, ref: str, dest: Path) -> list[str]:
    return ["kaggle", "kernels", "output", validate_kernel_ref(owner, ref), "-p", str(dest),
            "--file-pattern", STATUS_FILE_PATTERN]


def status_command(owner: str, ref: str) -> list[str]:
    return ["kaggle", "kernels", "status", validate_kernel_ref(owner, ref)]


def execute(command: list[str]) -> None:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        raise ValueError("KAGGLE_API_TOKEN GitHub secret is missing; do not put tokens in repo/chat")
    proc = subprocess.run(command, text=True, capture_output=True, check=False)
    # CLI output can include diagnostics; never echo the actual token.
    print((proc.stdout + proc.stderr).replace(token, "[REDACTED]")[:8000])
    if proc.returncode:
        raise RuntimeError(f"Kaggle operation failed (exit {proc.returncode}); check before retrying")


def validate_collected(owner: str, ref: str, dest: Path) -> None:
    validate_kernel_ref(owner, ref)
    for filename in ("KAGGLE_RUN_REQUEST.json", "KAGGLE_RUN_STATUS.json"):
        path = dest / filename
        if not path.resolve(strict=True).is_relative_to(dest.resolve()) or path.stat().st_size > 64 * 1024:
            raise ValueError("unexpected collected metadata path or size")
    request = json.loads((dest / "KAGGLE_RUN_REQUEST.json").read_text(encoding="utf-8"))
    status = json.loads((dest / "KAGGLE_RUN_STATUS.json").read_text(encoding="utf-8"))
    if request.get("schema") != "vishtuti-kaggle-request-v1" or status.get("schema") != "vishtuti-kaggle-status-v1":
        raise ValueError("unexpected collected metadata schema")
    if request.get("kernel_ref") != ref or status.get("kernel_ref") != ref:
        raise ValueError("collected run reference mismatch")
    require_match(GIT_RE, request.get("source_commit"), "collected source commit")
    if status.get("source_commit") != request["source_commit"]:
        raise ValueError("collected source commit mismatch")
    if status.get("production_approved") is not False:
        raise ValueError("candidate status incorrectly implies production approval")
    requested = request.get("training_requested")
    if type(requested) is not bool or type(status.get("training_requested")) is not bool or status["training_requested"] != requested:
        raise ValueError("remote training_requested does not match request")
    expected_state = "completed_candidate_not_promoted" if requested else "dry_run_completed"
    if status.get("state") not in {expected_state, "failed"}:
        raise ValueError("remote state contradicts training request")
    # Only emit safe, validated status metadata; remote files are not automatically re-shared.
    safe = {"kernel_ref": ref, "source_commit": request["source_commit"], "state": status["state"],
            "production_approved": False}
    digest=status.get("resume_checkpoint_manifest_sha256")
    if digest is not None:
        require_match(HEX_RE,digest,"collected resume checkpoint manifest SHA-256")
        if status["state"]!="completed_candidate_not_promoted":
            raise ValueError("non-completed run cannot supply a resume manifest")
        safe["resume_checkpoint_manifest_sha256"]=digest
    (dest / "verified-status.json").write_text(json.dumps(safe, indent=2) + "\n", encoding="utf-8")


def active_refs(registry: Path, owner: str) -> list[str]:
    data = json.loads(registry.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != "vishtuti-kaggle-runs-v1" or not isinstance(data.get("active"), list):
        raise ValueError("invalid active run registry")
    refs = [validate_kernel_ref(owner, ref) for ref in data["active"]]
    if len(set(refs)) != len(refs):
        raise ValueError("duplicate active kernel")
    return refs


def validate_preflight(report: dict, request: dict) -> None:
    """Require real estimate semantics, not just a successful dry-run exit code."""
    if not isinstance(report, dict) or report.get("mode") != "dry-run" or report.get("profile") != request["profile"]:
        raise ValueError("unexpected scratch preflight report")
    est = report.get("estimate")
    if not isinstance(est, dict) or est.get("configured_max_positions") != request["target_context"] or est.get("actual_stage_length") != request["actual_training_length"] or est.get("optimizer") != request["optimizer"]:
        raise ValueError("scratch preflight report does not match request")
    for key in ("fits_device_budget", "fits_host_budget"):
        if type(est.get(key)) is not bool:
            raise ValueError("scratch preflight omitted resource result")
    if report.get("model_allocated") is not False:
        raise ValueError("preflight was not offline estimation")
    if request["training_requested"] and not (est["fits_device_budget"] and est["fits_host_budget"]):
        raise ValueError("resource preflight refuses over-budget Kaggle submission")


def workflow():
    """GitHub Actions entry point. Inputs from environment, not shell expansion."""
    env = os.environ
    if env.get("GITHUB_REF") != "refs/heads/main":
        raise ValueError("Kaggle operations must run on reviewed main branch")
    owner = env.get("KAGGLE_OWNER", "") or "navasanganakah"
    repo = Path.cwd()
    mode = env.get("OPERATION", "plan")
    if mode == "monitor":
        for ref in active_refs(repo / "kaggle/scratch/runs.json", owner):
            execute(status_command(owner, ref))
        return
    if mode == "status":
        execute(status_command(owner, env["KERNEL_REF"]))
        return
    if mode == "collect":
        dest = repo / "kaggle-status-output"
        dest.mkdir(exist_ok=False)
        ref = env["KERNEL_REF"]
        execute(collect_command(owner, ref, dest))
        validate_collected(owner, ref, dest)
        return
    # This exact fixture is reserved for the reviewed one-attempt schedule.
    # Do not allow a manual dispatch racing the schedule to launch a second pilot.
    if mode == "submit" and env.get("DATASET_REF") == "nasven/vishtuti-scratch-pilot-51235532071":
        raise ValueError("initial pilot fixture is reserved for the reviewed one-time queue")
    request = make_request(owner=owner, run_id=env["GITHUB_RUN_ID"], commit=env["GITHUB_SHA"],
                           profile=env.get("PROFILE") or "starter", max_length=int(env.get("MAX_LENGTH") or "512"),
                           mode=mode, dataset_ref=env.get("DATASET_REF", ""),
                           manifests_sha256=env.get("MANIFESTS_SHA256", ""),
                           max_steps=int(env.get("MAX_STEPS", "0") or 0),
                           memory_budget_gib=int(env.get("MEMORY_BUDGET_GIB") or "15"),
                           timeout_seconds=int(env.get("TIMEOUT_SECONDS") or "3600"),
                           optimizer=env.get("OPTIMIZER") or "adafactor",
                           confirm_submit=env.get("CONFIRM_SUBMIT", "").lower() == "true",
                           run_attempt=int(env.get("GITHUB_RUN_ATTEMPT", "1")))
    preflight_and_package(repo,request)


def preflight_and_package(repo: Path, request: dict, before_submit=None):
    mode=request["mode"]
    # Run the reviewed model/resource preflight before packaging or any remote submission.
    estimate = subprocess.run([sys.executable, str(repo / "tools/train_scratch.py"),
                              "--profile", request["profile"], "--max-length", str(request["actual_training_length"]),
                              "--memory-budget-gib", str(request["memory_budget_gib"]), "--optimizer", request["optimizer"]],
                             cwd=repo, check=True, capture_output=True, text=True)
    report = json.loads(estimate.stdout)
    # Plans may report a budget mismatch; a GPU submit must never proceed.
    validate_preflight(report, request)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    request["preflight_sha256"] = sha256_bytes(canonical(report))
    bundle = repo / "kaggle-scratch-package"
    generated = package(repo, bundle, request)
    (bundle / "preflight-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"kernel_ref": generated["kernel_ref"], "mode": mode,
                      "source_commit": generated["source_commit"], "training_requested": generated["training_requested"]}))
    if mode != "plan":
        if before_submit is not None:
            if mode != "submit":
                raise ValueError("submit guard requires a GPU submit")
            before_submit()
        execute(push_command(bundle, request))


def resume_workflow():
    # Same reviewed, main-only control boundary. No secrets are available in plan.
    env=os.environ
    if env.get("GITHUB_REF")!="refs/heads/main":
        raise ValueError("resume operations must run on reviewed main branch")
    request=make_resume_request(owner=env.get("KAGGLE_OWNER") or "navasanganakah",
        run_id=env["GITHUB_RUN_ID"],commit=env["GITHUB_SHA"],mode=env.get("OPERATION","plan"),
        parent_kernel_ref=env["PARENT_KERNEL_REF"],parent_manifest_sha256=env["PARENT_MANIFEST_SHA256"],
        dataset_ref=env["DATASET_REF"],manifests_sha256=env["MANIFESTS_SHA256"],
        settings=json.loads(env["RESUME_SETTINGS"]),confirm_submit=env.get("CONFIRM_SUBMIT","").lower()=="true",
        run_attempt=int(env.get("GITHUB_RUN_ATTEMPT","1")),
        parent_restore_dataset_ref=env.get("PARENT_RESTORE_DATASET_REF",""),
        parent_archive_index_sha256=env.get("PARENT_ARCHIVE_INDEX_SHA256",""))
    repo=Path.cwd()
    # Refuse packaging resume requests until the reviewed trainer actually
    # provides the complete CLI. It must never silently fall back to fresh.
    help_result=subprocess.run([sys.executable,str(repo/"tools/train_scratch.py"),"--help"],
                               cwd=repo,check=True,capture_output=True,text=True)
    if not all(flag in help_result.stdout for flag in ("--resume-from","--resume-manifest-sha256","--resume-next-stage")):
        raise ValueError("reviewed trainer does not yet support the resume interface")
    preflight_and_package(repo,request)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("workflow")
    sub.add_parser("resume-workflow")
    check = sub.add_parser("has-active")
    check.add_argument("--registry", type=Path, default=Path("kaggle/scratch/runs.json"))
    check.add_argument("--owner", default="navasanganakah")
    p = sub.add_parser("bundle-hash")
    p.add_argument("--dataset-root", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "bundle-hash":
        print(bundle_hash(args.dataset_root))
    elif args.action == "has-active":
        print("true" if active_refs(args.registry, args.owner) else "false")
    elif args.action == "resume-workflow":
        resume_workflow()
    else:
        workflow()
