"""Archive exactly one pre-authorized completed bounded Kaggle part. Never submit training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import checkpoint_store as archive
import manage_kaggle_scratch as control

QUEUE = Path("kaggle/scratch/archive-queue.json")
REGISTRY = Path("registry/scratch-checkpoints.json")
SCHEMA = "vishtuti-archive-queue-v1"


def pending(queue, registry, owner):
    archive.audit_registry(registry)
    archive.require(queue.get("schema") == SCHEMA and set(queue) == {"schema","approved"},
                    "invalid archive queue")
    entries = queue["approved"]
    archive.require(isinstance(entries,list) and len(entries)<=1,
                    "only one explicitly approved bounded part may be queued")
    if not entries:
        return None
    part = entries[0]
    fields = {"kernel_ref","source_commit","profile","stage_length","dataset_ref",
              "manifest_bundle_sha256","parent_manifest_sha256","max_steps","approved_for_private_r2"}
    archive.require(isinstance(part,dict) and set(part)==fields and part["approved_for_private_r2"] is True,
                    "invalid archive approval")
    control.validate_kernel_ref(owner,part["kernel_ref"])
    control.require_match(control.GIT_RE,part["source_commit"],"source commit")
    control.validate_dataset_ref(part["dataset_ref"])
    archive.hash_label(part["manifest_bundle_sha256"])
    if part["parent_manifest_sha256"] is not None:
        archive.hash_label(part["parent_manifest_sha256"])
        archive.require(any(r["resume_manifest_sha256"]==part["parent_manifest_sha256"]
                            for r in registry["checkpoints"]), "archive parent before queuing child")
    archive.require(archive.valid_stage(part["profile"],part["stage_length"]) and
                    type(part["max_steps"]) is int and 1<=part["max_steps"]<=500,
                    "archive queue supports 1–500 successful-step parts only")
    for row in registry["checkpoints"]:
        if row["kernel_ref"]==part["kernel_ref"]:
            archive.require(row["source_commit"]==part["source_commit"] and
                            row["manifest_bundle_sha256"]==part["manifest_bundle_sha256"] and
                            row["profile"]==part["profile"] and row["stage_length"]==part["stage_length"] and
                            row["parent_manifest_sha256"]==part["parent_manifest_sha256"] and
                            row["successful_steps"]==part["max_steps"],
                            "registered checkpoint contradicts queued approval")
            return None
    return part


def check_metadata(root, part):
    """Authenticated Kaggle output is accepted only for the pinned, approved request."""
    request,status=(archive.read_json(root/name,archive.MAX_SMALL) for name in archive.META)
    archive.require(request.get("schema")=="vishtuti-kaggle-request-v1" and
                    status.get("schema")=="vishtuti-kaggle-status-v1" and
                    request.get("kernel_ref")==status.get("kernel_ref")==part["kernel_ref"] and
                    request.get("source_commit")==status.get("source_commit")==part["source_commit"] and
                    request.get("dataset_ref")==part["dataset_ref"] and
                    request.get("manifest_bundle_sha256")==part["manifest_bundle_sha256"] and
                    request.get("actual_training_length")==part["stage_length"] and
                    request.get("profile")==part["profile"] and request.get("max_steps")==part["max_steps"] and
                    request.get("training_requested") is True and status.get("training_requested") is True and
                    request.get("promotion_authorized") is False and status.get("production_approved") is False and
                    (request.get("resume") or {}).get("parent_manifest_sha256")==part["parent_manifest_sha256"],
                    "Kaggle status or request contradicts archive approval")
    if status.get("state")=="failed":
        return None
    archive.require(status.get("state")=="completed_candidate_not_promoted","not a completed part")
    return archive.hash_label(status.get("resume_checkpoint_manifest_sha256"))


def download(ref, path, pattern):
    # Do not log Kaggle diagnostics or private file names. The caller validates bytes.
    archive.require(bool(os.environ.get("KAGGLE_API_TOKEN")), "missing Kaggle API token")
    proc=subprocess.run(["kaggle","kernels","output",ref,"-p",str(path),"--file-pattern",pattern],
                         check=False,capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("Kaggle output query failed; check kernel access, status and token before retry")
    return True


def monitor(part, registry, owner, store, fetch=download):
    ref=part["kernel_ref"]
    with tempfile.TemporaryDirectory() as tmp:
        metadata=Path(tmp)/"metadata"
        metadata.mkdir()
        if not fetch(ref,metadata,control.STATUS_FILE_PATTERN):
            raise RuntimeError("Kaggle output query failed; do not infer pending status")
        if not all((metadata/name).is_file() for name in archive.META):
            return {"kernel_ref":ref,"status":"awaiting_completed_kaggle_output"},None,None
        digest=check_metadata(metadata,part)
        if digest is None:
            return {"kernel_ref":ref,"status":"failed_no_archive"},None,None
        output=Path(tmp)/"downloaded"
        output.mkdir()
        slug=ref.split("/")[1]
        files="|".join(re.escape(n) for n in (*archive.resume.PAYLOADS,archive.resume.MANIFEST))
        pattern=r"^(?:KAGGLE_RUN_(?:REQUEST|STATUS)\.json|candidate-"+re.escape(slug)+"/(?:"+files+"))$"
        if not fetch(ref,output,pattern):
            raise RuntimeError("completed part download failed; no archive claimed")
        archive.require(check_metadata(output,part)==digest,"completed metadata changed during download")
        # The actual resume manifest must obey the independently approved lineage before any write.
        inspected=archive.inspect(archive.path_map(output,owner,ref),owner,ref,digest)
        archive.require(inspected["summary"]["parent_manifest_sha256"]==part["parent_manifest_sha256"],
                        "archive parent differs from approved queue")
        # Validate the full proposed lineage before any network write, including
        # the registered parent, exact cursor and immediate next curriculum stage.
        prospective=dict(inspected["summary"],archive_index_sha256=hashlib.sha256(archive.canonical(inspected)).hexdigest(),
                         archive_prefix=archive.prefix(digest),archive_status="verified_private_r2",
                         production_approved=False)
        proposal=archive.register(registry,prospective)
        # A matching immutable completion index was written only after full readback;
        # avoid re-uploading completed objects while a registry proposal awaits review.
        marker=Path(tmp)/"prior-archive-index.json"
        try:
            store.get(archive.prefix(digest)+archive.INDEX,marker,archive.MAX_SMALL)
        except (KeyError,RuntimeError):
            receipt=archive.backup(store,output,owner,ref,digest)
        else:
            archive.require(marker.read_bytes()==archive.canonical(inspected),
                            "existing archive index differs from verified Kaggle output")
            receipt=archive.restore(store,Path(tmp)/"verified-existing",owner,ref,digest,
                                    archive.file_digest(marker))
        archive.require(receipt==prospective,"archived receipt differs from prevalidated lineage")
        return {"kernel_ref":ref,"status":"verified_private_r2","resume_manifest_sha256":digest},receipt,proposal


def workflow():
    archive.require(os.environ.get("GITHUB_REF")=="refs/heads/main","monitor runs on reviewed main only")
    owner=os.environ["KAGGLE_OWNER"]
    registry=archive.read_json(REGISTRY)
    part=pending(archive.read_json(QUEUE),registry,owner)
    if part is None:
        archive.write_new(Path("archive-monitor-report.json"),{"status":"no_approved_pending_part"})
        return
    store=archive.R2(os.environ["R2_ACCOUNT_ID"],os.environ["R2_MODEL_BUCKET"])
    report,receipt,proposal=monitor(part,registry,owner,store)
    archive.write_new(Path("archive-monitor-report.json"),report)
    if receipt is not None:
        archive.write_new(Path("checkpoint-receipt.json"),receipt)
        archive.write_new(Path("checkpoint-registry-proposal.json"),proposal)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["has-pending","audit","workflow"])
    p.add_argument("--owner",default="navasanganakah")
    a=p.parse_args()
    if a.action=="workflow":
        workflow()
    else:
        part=pending(archive.read_json(QUEUE),archive.read_json(REGISTRY),a.owner)
        if a.action=="has-pending":
            print("true" if part else "false")
