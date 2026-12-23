import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import checkpoint_store as c
import manage_kaggle_scratch as k
import scratch_resume as r

OWNER = "testowner"
REF = OWNER + "/vishtuti-scratch-123"
COMMIT = "a" * 40
BUNDLE = "b" * 64


class FakeStore:
    def __init__(self):
        self.objects = {}
        self.fail = None

    def put_once(self, key, path):
        if self.fail and key.endswith(self.fail):
            raise RuntimeError("fixture interrupted")
        content = path.read_bytes()
        if key in self.objects and self.objects[key] != content:
            raise ValueError("immutable object differs")
        self.objects[key] = content

    def get(self, key, dest, cap):
        content = self.objects[key]
        if not 0 < len(content) <= cap:
            raise ValueError("bad size")
        with dest.open("xb") as out:
            out.write(content)


def fixture(root):
    candidate = root / "candidate-vishtuti-scratch-123"
    candidate.mkdir(parents=True)
    for name in r.PAYLOADS:
        (candidate / name).write_bytes(("fixture " + name).encode())
    model_sha = c.file_digest(candidate / "model.safetensors")
    tokenizer_sha = c.file_digest(candidate / "tokenizer.json")
    c_run = {
        "schema":"vishtuti-training-run-v1","status":"completed","phase":"pretraining",
        "code_commit":COMMIT,"output_checkpoint_sha256":model_sha,"tokenizer_sha256":tokenizer_sha,
        "consumption":{"log_sha256":c.file_digest(candidate/"consumption.jsonl")},
        "actual_training_metrics":{"successful_steps":1,"optimizer_steps_total":1,"supervised_next_tokens":3},
        "training_config":{"profile":"starter","optimizer":"adafactor","stage_length_cap":512,"max_steps":1},
        "resume":{"mode":"initial-random","prior_optimizer_steps":0,"stage_start_cursor":0,
                  "parent_manifest_sha256":None}
    }
    (candidate/"completed-run.json").write_bytes(c.canonical(c_run))
    marker = {"status":"CANDIDATE_NOT_PRODUCTION","learning_verified":False,"test_data_read":False,
              "output_checkpoint_sha256":model_sha,"supervised_training_tokens":3}
    (candidate/"CANDIDATE_NOT_PRODUCTION.json").write_bytes(c.canonical(marker))
    manifest = r.completion_manifest(candidate,512,0,1,5,None,1)
    c.write_new(candidate/r.MANIFEST, manifest)
    digest = c.file_digest(candidate/r.MANIFEST)
    request = {"schema":"vishtuti-kaggle-request-v1","kernel_ref":REF,"source_commit":COMMIT,
               "training_requested":True,"promotion_authorized":False,"profile":"starter",
               "optimizer":"adafactor","actual_training_length":512,"max_steps":1,
               "manifest_bundle_sha256":BUNDLE,"dataset_ref":OWNER+"/approved-corpus"}
    status = {"schema":"vishtuti-kaggle-status-v1","kernel_ref":REF,"source_commit":COMMIT,
              "training_requested":True,"production_approved":False,
              "state":"completed_candidate_not_promoted","resume_checkpoint_manifest_sha256":digest}
    c.write_new(root/c.META[0], request)
    c.write_new(root/c.META[1], status)
    return digest, candidate


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source"
        self.digest, self.candidate = fixture(self.root)
        self.store = FakeStore()

    def backup(self):
        return c.backup(self.store,self.root,OWNER,REF,self.digest)

    def test_roundtrip_and_idempotent_backup(self):
        receipt = self.backup()
        self.assertEqual(receipt, self.backup())
        self.assertEqual(receipt["status"], "completed_candidate_not_promoted")
        self.assertEqual(receipt["session_supervised_tokens"],3)
        self.assertEqual(receipt["cumulative_successful_steps"],1)
        self.assertNotIn("record_id", json.dumps(receipt))
        target = Path(self.temp.name)/"restore"
        restored = c.restore(self.store,target,OWNER,REF,self.digest,receipt["archive_index_sha256"])
        self.assertEqual(restored,receipt)
        for name in (*r.PAYLOADS,r.MANIFEST):
            self.assertEqual((target/name).read_bytes(),(self.candidate/name).read_bytes())
        with self.assertRaises(ValueError):
            c.restore(self.store,target,OWNER,REF,self.digest,receipt["archive_index_sha256"])

    def test_missing_or_partial_checkpoint_refused(self):
        (self.candidate/r.MANIFEST).unlink()
        with self.assertRaises(ValueError):
            self.backup()
        self.assertEqual(self.store.objects,{})

    def test_bad_digest_or_payload_refused_before_write(self):
        with self.assertRaises(ValueError):
            c.backup(self.store,self.root,OWNER,REF,"0"*64)
        (self.candidate/"model.safetensors").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.backup()
        self.assertEqual(self.store.objects,{})

    def test_failed_archive_does_not_create_index(self):
        self.store.fail="model.safetensors"
        with self.assertRaises(RuntimeError):
            self.backup()
        self.assertNotIn(c.prefix(self.digest)+c.INDEX,self.store.objects)
        self.store.fail=None
        self.assertEqual(self.backup()["archive_status"],"verified_private_r2")

    def test_restore_refuses_tampered_index_and_payload(self):
        receipt=self.backup()
        target=Path(self.temp.name)/"restore"
        with self.assertRaises(ValueError):
            c.restore(self.store,target,OWNER,REF,self.digest,"0"*64)
        self.store.objects[c.prefix(self.digest)+"model.safetensors"]=b"tampered"
        with self.assertRaises(ValueError):
            c.restore(self.store,target,OWNER,REF,self.digest,receipt["archive_index_sha256"])
        self.assertFalse(target.exists())

    def test_unknown_files_and_symlink_refused(self):
        extra=self.candidate/"../unrelated"
        # Only the candidate allowlist is accepted, even if extra bytes are benign.
        (self.candidate/"extra.txt").write_text("unexpected")
        with self.assertRaises(ValueError):
            self.backup()
        (self.candidate/"extra.txt").unlink()
        p=self.candidate/"model.safetensors"
        p.rename(extra)
        p.symlink_to(extra)
        with self.assertRaises(ValueError):
            self.backup()

    def test_path_traversal_in_index_rejected(self):
        index=c.inspect(c.path_map(self.root,OWNER,REF),OWNER,REF,self.digest)
        index["files"]["../escape"]={"bytes":1,"sha256":"0"*64}
        with self.assertRaises(ValueError):
            c.validate_index(index,self.digest)

    def test_consistently_invalid_profile_stage_refused(self):
        run_path=self.candidate/"completed-run.json"
        run=c.read_json(run_path)
        run["training_config"]["profile"]="smoke"
        run_path.write_bytes(c.canonical(run))
        request_path=self.root/c.META[0]
        request=c.read_json(request_path)
        request["profile"]="smoke"
        request_path.write_bytes(c.canonical(request))
        (self.candidate/r.MANIFEST).write_bytes(c.canonical(r.completion_manifest(self.candidate,512,0,1,5,None,1)))
        digest=c.file_digest(self.candidate/r.MANIFEST)
        status_path=self.root/c.META[1]
        status=c.read_json(status_path)
        status["resume_checkpoint_manifest_sha256"]=digest
        status_path.write_bytes(c.canonical(status))
        with self.assertRaises(ValueError):
            c.backup(self.store,self.root,OWNER,REF,digest)
        self.assertFalse(self.store.objects)

    def test_wrong_owner_rejected_before_write(self):
        with self.assertRaises(ValueError):
            c.backup(self.store,self.root,"otherowner",REF,self.digest)
        self.assertFalse(self.store.objects)

    def test_registry_chain_and_conflicts(self):
        receipt=self.backup()
        registry={"schema": c.REGISTRY_SCHEMA,"checkpoints":[]}
        first=c.register(registry,receipt)
        self.assertEqual(c.register(first,receipt),first)
        next_row=dict(receipt,kernel_ref=OWNER+"/vishtuti-scratch-124",
                      resume_manifest_sha256="c"*64,parent_manifest_sha256=self.digest,
                      archive_prefix=c.prefix("c"*64),prior_optimizer_steps=1,
                      cumulative_successful_steps=2,session_start_cursor=1,next_segment_cursor=2)
        with self.assertRaises(ValueError):
            c.register(registry,next_row)
        second=c.register(first,next_row)
        c.audit_registry(second)
        with self.assertRaises(ValueError):
            c.register(first,dict(receipt,session_supervised_tokens=4))
        with self.assertRaises(ValueError):
            c.register(first,dict(next_row,session_start_cursor=2,next_segment_cursor=3))
        with self.assertRaises(ValueError):
            c.audit_registry({"schema":c.REGISTRY_SCHEMA,"checkpoints":[receipt,receipt]})

    def test_restored_parent_bootstrap_with_pinned_index(self):
        receipt=self.backup()
        slug="vishtuti-scratch-restore-1234"
        input_root=Path(self.temp.name)/"input"
        input_root.mkdir()
        dest=input_root/slug
        c.restore(self.store,dest,OWNER,REF,self.digest,receipt["archive_index_sha256"])
        settings={"profile":"starter","max_length":512,"max_steps":1,"memory_budget_gib":15,
                  "timeout_seconds":3600,"optimizer":"adafactor","resume_next_stage":False}
        params={"owner":OWNER,"run_id":"125","commit":COMMIT,"mode":"plan","parent_kernel_ref":REF,
                "parent_manifest_sha256":self.digest,"dataset_ref":OWNER+"/approved-corpus",
                "manifests_sha256":BUNDLE,"settings":settings}
        req=k.make_resume_request(**params,parent_restore_dataset_ref=OWNER+"/"+slug,
                                  parent_archive_index_sha256=receipt["archive_index_sha256"])
        self.assertEqual(req["resume"]["parent_restore_dataset_ref"],OWNER+"/"+slug)
        namespace={"REQUEST":req,"hashlib":hashlib,"json":json}
        f=k.BOOTSTRAP[k.BOOTSTRAP.index("def bounded_json("):k.BOOTSTRAP.index("\ntry:\n")]
        exec(f,namespace)
        self.assertEqual(namespace["verified_parent"](input_root,Path(self.temp.name)),dest)
        (dest/c.INDEX).write_bytes(b'{}')
        with self.assertRaises(ValueError):
            namespace["verified_parent"](input_root,Path(self.temp.name))
        with self.assertRaises(ValueError):
            k.make_resume_request(**params,parent_restore_dataset_ref=OWNER+"/"+slug)
        with self.assertRaises(ValueError):
            k.make_resume_request(**params,parent_restore_dataset_ref="another/"+slug,
                                  parent_archive_index_sha256=receipt["archive_index_sha256"])

    def test_bucket_configuration_errors_do_not_echo_value(self):
        with patch.dict(os.environ,{"AWS_ACCESS_KEY_ID":"fixture","AWS_SECRET_ACCESS_KEY":"fixture"}):
            with self.assertRaisesRegex(ValueError,"R2_BUCKET is missing"):
                c.R2("a"*32,"")
            invalid="https://private-endpoint.example"
            with self.assertRaisesRegex(ValueError,"exact lowercase bucket name") as error:
                c.R2("a"*32,invalid)
            self.assertNotIn(invalid,str(error.exception))
            self.assertEqual(c.R2("a"*32," sample-bucket ").bucket,"sample-bucket")

    def test_connection_check_reports_kaggle_even_when_bucket_missing(self):
        env={"GITHUB_REF":"refs/heads/main","OPERATION":"check","R2_ACCOUNT_ID":"a"*32,
             "R2_MODEL_BUCKET":"","KAGGLE_API_TOKEN":"fixture-token"}
        with patch.dict(os.environ,env,clear=True), patch.object(c.subprocess,"run",return_value=SimpleNamespace(returncode=0)) as run, patch.object(c,"write_new") as write:
            with self.assertRaises(ValueError):
                c.workflow()
            run.assert_called_once()
            report=write.call_args.args[1]
            self.assertTrue(report["kaggle_api_reachable"])
            self.assertFalse(report["r2_bucket_reachable"])
            self.assertIn("R2_BUCKET is missing",report["r2_error"])
            self.assertNotIn("fixture-token",json.dumps(report))

    def test_connection_report_serialized_and_sanitized_after_unexpected_error(self):
        invalid="https://private-endpoint.example"
        token="fixture-token"
        env={"GITHUB_REF":"refs/heads/main","OPERATION":"check","R2_ACCOUNT_ID":"a"*32,
             "R2_MODEL_BUCKET":invalid,"KAGGLE_API_TOKEN":token}
        with tempfile.TemporaryDirectory() as temp:
            old_cwd=os.getcwd()
            try:
                os.chdir(temp)
                with patch.dict(os.environ,env,clear=True), patch.object(
                    c.subprocess,"run",return_value=SimpleNamespace(returncode=0)):
                    with self.assertRaises(ValueError):
                        c.workflow()
                raw=Path("connection-report.json").read_text()
                report=json.loads(raw)
                self.assertTrue(report["kaggle_api_reachable"])
                self.assertFalse(report["r2_bucket_reachable"])
                self.assertEqual(report["r2_error"],c.R2_BUCKET_INVALID)
                self.assertNotIn(invalid,raw)
                self.assertNotIn(token,raw)
                Path("connection-report.json").unlink()
                with patch.dict(os.environ,env,clear=True), patch.object(
                    c,"R2",side_effect=TypeError(token)), patch.object(
                    c.subprocess,"run",return_value=SimpleNamespace(returncode=0)):
                    with self.assertRaises(ValueError):
                        c.workflow()
                raw=Path("connection-report.json").read_text()
                report=json.loads(raw)
                self.assertEqual(report["r2_error"],"R2 check failed")
                self.assertTrue(report["kaggle_api_reachable"])
                self.assertNotIn(token,raw)
            finally:
                os.chdir(old_cwd)

    def test_r2_write_is_conditional_and_readback_required(self):
        local=self.candidate/"model.safetensors"
        store=object.__new__(c.R2)
        observed=[]
        def fake_call(operation,key,*args):
            observed.append((operation,args))
            if operation=="head-object":
                return {"ContentLength":local.stat().st_size,"ETag":'"fixture"'}
            if operation=="get-object":
                Path(args[-1]).write_bytes(local.read_bytes())
                return {}
            return {}
        store.call=fake_call
        store.put_once("approved-key",local)
        self.assertIn("--if-none-match",observed[0][1])
        self.assertIn("*",observed[0][1])
        self.assertEqual([x[0] for x in observed],["put-object","head-object","get-object"])
        self.assertIn("--if-match",observed[2][1])


if __name__ == "__main__":
    unittest.main()
