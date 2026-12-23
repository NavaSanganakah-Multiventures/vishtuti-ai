"""Single owner-approved starter pilot; no general automatic training queue.

The dated schedule and immutable R2 claim guard one attempt. Fail closed on
missing/ambiguous dataset, privacy, or claim evidence. Never retry a submit.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

import checkpoint_store as archive
import manage_kaggle_scratch as control

PILOT_ID = "51235532071"
OWNER = "nasven"
MANIFEST = "e33a344e87498bf7061cc147adce6a7efecd85eaa509e11e9fdbf2947f91fd48"
START = datetime(2026, 12, 23, 4, tzinfo=timezone.utc)
END = datetime(2026, 12, 23, 10, tzinfo=timezone.utc)
REF = OWNER + "/vishtuti-scratch-pilot-" + PILOT_ID
PREVIOUS_CLAIM = "scratch-control/pilot-once/" + PILOT_ID + ".json"
PREVIOUS_RUN = "51257490779"
PREVIOUS_KERNEL = OWNER + "/vishtuti-scratch-" + PREVIOUS_RUN
PREVIOUS_COMMIT = "c6e54e30f5ee2e0d8308422c1f790b4427d7396a"
CLAIM = "scratch-control/pilot-once/" + PILOT_ID + "-retry-after-" + PREVIOUS_RUN + ".json"
# The verified creation receipt is 03:13:48 UTC; use an earlier conservative cutoff.


def eligible(now, env):
    return (START <= now < END and env.get("GITHUB_REF") == "refs/heads/main"
            and (env.get("GITHUB_EVENT_NAME") == "schedule"
                 or (env.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
                     and env.get("CONFIRM_PILOT") == "true"))
            and env.get("GITHUB_RUN_ATTEMPT") == "1"
            and env.get("KAGGLE_OWNER") == OWNER)


def check_no_manual_run():
    result = subprocess.run(["gh","api",
        "repos/NavaSanganakah-Multiventures/vishtuti-ai/actions/workflows/kaggle-scratch.yml/runs?event=workflow_dispatch&created=%3E%3D2026-12-23T03%3A13%3A00Z&per_page=100"],
        text=True,capture_output=True,check=False,timeout=30)
    if result.returncode:
        print("Manual history verification: GitHub API request unsuccessful.")
        raise ValueError("manual workflow list could not be verified")
    data=json.loads(result.stdout)
    runs=data.get("workflow_runs")
    # Runs 51260492808 (OPERATION=status, remote job 158341282078) and
    # 51260801149 (OPERATION=collect, remote job 158342284514) were observed
    # completed successfully as read-only monitoring of the first failed
    # kernel. No GPU submission occurred in either. Pin exactly these two
    # known read-only runs; reject any unknown or manual GPU launch.
    expected_ids = {51260492808, 51260801149}
    records_ok = (isinstance(runs, list)
            and all(isinstance(record, dict) for record in runs)
            and {record.get("id") for record in runs} == expected_ids
            and all(record.get("status") == "completed"
                    and record.get("conclusion") == "success"
                    and record.get("run_attempt") == 1 for record in runs))
    if not records_ok or data.get("total_count") != len(runs):
        print("Manual history verification: response does not match the exact approved read-only runs.")
        if isinstance(runs, list):
            print(f"Manual history verification: returned run count={len(runs)}; total-count consistency={data.get('total_count') == len(runs)}.")
            if len(runs) == 1 and isinstance(runs[0], dict):
                record = runs[0]
                print("Manual history verification: expected ID match=%s; completed=%s; success=%s; first attempt=%s." % (record.get("id") in expected_ids, record.get("status") == "completed", record.get("conclusion") == "success", record.get("run_attempt") == 1))
        raise ValueError("manual workflow history differs from the verified read-only runs")


def checked_dataset(api=None, request_type=None):
    # Verified against the pinned Kaggle CLI v2.2.5 source: dataset_status supports
    # selected JSON status/current_version_number; downloads split owner/slug/version.
    if api is None or request_type is None:
        from kaggle import api
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        request_type = ApiGetDatasetRequest
    status = json.loads(api.dataset_status(REF, format="json(status,current_version_number)"))
    if status.get("status") != "ready" or status.get("current_version_number") != 1:
        raise ValueError("approved dataset is not ready at version one")
    request = request_type()
    request.owner_slug, request.dataset_slug = REF.split("/")
    with api.build_kaggle_client() as client:
        result = client.datasets.dataset_api_client.get_dataset(request)
    if getattr(result, "is_private", None) is not True:
        # The create receipt already confirms private. Require a current
        # private flag too; metadata is a read-only fallback.
        with tempfile.TemporaryDirectory() as temp:
            path = api.dataset_metadata(REF, temp)
            metadata = json.loads(Path(path).read_text(encoding="utf-8"))
            if metadata.get("isPrivate") is not True:
                raise ValueError("current private dataset visibility could not be verified")
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        for key in control.MANIFEST_KEYS:
            name=control.FLAT_DATA_FILES[key]
            api.dataset_download_file(REF+"/1",name,temp,force=True,quiet=True,unzip=True)
            if not (root/name).is_file() or (root/name).stat().st_size > 1024*1024:
                raise ValueError("approved manifest unavailable or oversized")
        if control.bundle_hash(root) != MANIFEST:
            raise ValueError("approved manifest bundle mismatch")


def verify_previous_failure_and_quota(store, api=None):
    # The first claim is immutable, and the new attempt must be linked to it.
    with tempfile.TemporaryDirectory() as temp:
        receipt=Path(temp)/"previous-claim.json"
        store.get(PREVIOUS_CLAIM,receipt,8192)
        old=json.loads(receipt.read_text(encoding="utf-8"))
    if old != {"purpose":"owner-approved five-step starter pilot",
        "github_run_id":PREVIOUS_RUN,"kernel_ref":PREVIOUS_KERNEL,
        "source_commit":PREVIOUS_COMMIT,"manifest_bundle_sha256":MANIFEST}:
        raise ValueError("previous pilot claim mismatch")
    if api is None:
        from kaggle import api
    # Require the pinned failed version and the actual CUDA refusal; never
    # submit when the old version is still active or its state is unclear.
    for ref in (PREVIOUS_KERNEL, PREVIOUS_KERNEL+"/1"):
        status=api.kernels_status(ref).status
        if getattr(status,"name",str(status)).upper() not in {"ERROR","FAILED"}:
            raise ValueError("previous pilot failure not confirmed")
    if "CUDA explicitly requested but unavailable" not in api.kernels_logs(PREVIOUS_KERNEL+"/1"):
        raise ValueError("previous pilot CUDA refusal not verified")
    quota=api.quota_view().gpu_quota
    if quota is None:
        raise ValueError("GPU quota cannot be verified")
    available=(quota.total_time_allowed-quota.time_used).total_seconds()
    if available < 3600:
        raise ValueError("insufficient free weekly GPU quota for one-hour cap")
    print("Previous GPU allocation failure and available weekly GPU quota verified.")


def claim_once(store, request, run_id):
    # Unlike put_once(), a previously identical claim is NOT accepted:
    # only a confirmed fresh conditional put permits submitting.
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "claim.json"
        path.write_bytes(control.canonical({"purpose":"owner-approved five-step retry after verified accelerator refusal","retry_of":PREVIOUS_KERNEL,
            "github_run_id":run_id,"kernel_ref":request["kernel_ref"],
            "source_commit":request["source_commit"],"manifest_bundle_sha256":MANIFEST}))
        store.call("put-object", CLAIM, "--if-none-match", "*", "--body", str(path))
        received = Path(temp) / "readback.json"
        store.get(CLAIM,received,8192)
        if received.read_bytes() != path.read_bytes():
            raise ValueError("one-time pilot claim readback mismatch")


def run(env, now):
    if not eligible(now, env):
        print("No approved pilot launch in this schedule window.")
        return
    if not env.get("KAGGLE_API_TOKEN"):
        raise ValueError("Kaggle credential unavailable")
    store=archive.R2(env.get("R2_ACCOUNT_ID",""),env.get("R2_MODEL_BUCKET",""))
    verify_previous_failure_and_quota(store)
    # The initial private pilot used exactly this dataset and manifest bundle.
    check_no_manual_run()
    print('Only the verified read-only status/collect dispatches found; checking private pilot dataset.')
    checked_dataset()
    print('Approved private dataset and manifest bundle verified.')
    request=control.make_request(owner=OWNER,run_id=env["GITHUB_RUN_ID"],commit=env["GITHUB_SHA"],
        profile="starter",max_length=512,mode="submit",dataset_ref=REF,
        manifests_sha256=MANIFEST,max_steps=5,memory_budget_gib=15,
        timeout_seconds=3600,optimizer="adafactor",confirm_submit=True,run_attempt=1)
    request["dataset_version"] = 1
    request["retry_of"] = PREVIOUS_KERNEL
    def before_submit():
        if not eligible(datetime.now(timezone.utc),env):
            raise ValueError("pilot authorization window closed")
        check_no_manual_run()
        verify_previous_failure_and_quota(store)
        claim_once(store,request,env["GITHUB_RUN_ID"])
        print("New one-time claim verified; proceeding to bounded GPU submission.")
        # No R2 credential belongs in a Kaggle CLI process or package.
        for key in ("AWS_ACCESS_KEY_ID","AWS_SECRET_ACCESS_KEY","R2_ACCOUNT_ID","R2_MODEL_BUCKET","GH_TOKEN"):
            os.environ.pop(key,None)
    control.preflight_and_package(Path.cwd(),request,before_submit=before_submit)


if __name__ == "__main__":
    try:
        run(os.environ,datetime.now(timezone.utc))
    except Exception:
        # No API payload or credential values in diagnostics. Fail closed,
        # including when the claim was made but the submit response was lost.
        print("One-time pilot stopped; inspect sanitized status and claim before any new attempt.")
        raise SystemExit(1)
