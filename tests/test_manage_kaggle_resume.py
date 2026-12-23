import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import manage_kaggle_scratch as control

SETTINGS={"profile":"starter","max_length":512,"max_steps":2,"memory_budget_gib":15,
          "timeout_seconds":3600,"optimizer":"adafactor","resume_next_stage":False}

# No model/GPU/Kaggle access: execute the real generated bootstrap against
# synthetic mount layout and a tiny fixture CLI with verified resume args.
TRAINER = r'''
import json, pathlib, sys, hashlib
a=sys.argv
assert "--train" in a and "--resume-from" in a and "--resume-manifest-sha256" in a
parent=pathlib.Path(a[a.index("--resume-from")+1])
assert hashlib.sha256((parent/"RESUME_CHECKPOINT.json").read_bytes()).hexdigest()==a[a.index("--resume-manifest-sha256")+1]
assert a[a.index("--max-steps")+1]=="2"
assert a[a.index("--run-id")+1]=="vishtuti-scratch-123"
assert ("--resume-next-stage" in a)==(a[a.index("--max-length")+1]=="1024")
out=pathlib.Path(a[a.index("--output")+1]);out.mkdir()
(out/"RESUME_CHECKPOINT.json").write_text("fixture child manifest")
'''

class ResumeControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.input=self.root/"input";self.input.mkdir()
        self.work=self.root/"working";self.work.mkdir()
        self.repo=self.root/"repo";self.repo.mkdir()
        for rel in control.SOURCE_FILES:
            path=self.repo/rel;path.parent.mkdir(parents=True,exist_ok=True)
            if rel=="tools/train_scratch.py":
                path.write_text(TRAINER)
            elif rel.endswith(".json"):
                path.write_text('{"curriculum":[512,1024,2048]}')
            else:
                path.write_text("# fixture\n")
        data=self.input/"datasets"/"navasanganakah"/"corpus"
        data.mkdir(parents=True)
        for key,rel in control.FLAT_DATA_FILES.items():
            (data/rel).write_text(json.dumps({"key":key}))
        self.bundle_hash=control.bundle_hash(data)
        self.parent=self.input/"notebooks"/"navasanganakah"/"vishtuti-scratch-122"
        self.candidate=self.parent/"candidate-vishtuti-scratch-122"
        self.candidate.mkdir(parents=True)
        manifest=self.candidate/"RESUME_CHECKPOINT.json"
        manifest.write_text("approved parent manifest")
        self.sha=control.sha256_bytes(manifest.read_bytes())
        self.parent_request={"schema":"vishtuti-kaggle-request-v1","kernel_ref":"navasanganakah/vishtuti-scratch-122",
            "source_commit":"a"*40,"training_requested":True,"profile":"starter","actual_training_length":512,
            "optimizer":"adafactor","dataset_ref":"navasanganakah/corpus","manifest_bundle_sha256":self.bundle_hash}
        self.parent_status={"schema":"vishtuti-kaggle-status-v1","kernel_ref":self.parent_request["kernel_ref"],
             "source_commit":"a"*40,"training_requested":True,"state":"completed_candidate_not_promoted",
             "production_approved":False,"resume_checkpoint_manifest_sha256":self.sha}
        self.write_meta()

    def write_meta(self):
        (self.parent/"KAGGLE_RUN_REQUEST.json").write_text(json.dumps(self.parent_request))
        (self.parent/"KAGGLE_RUN_STATUS.json").write_text(json.dumps(self.parent_status))

    def request(self,**overrides):
        kwargs=dict(owner="navasanganakah",run_id="123",commit="b"*40,mode="submit",
                    parent_kernel_ref=self.parent_request["kernel_ref"],parent_manifest_sha256=self.sha,
                    dataset_ref="navasanganakah/corpus",manifests_sha256=self.bundle_hash,
                    settings=dict(SETTINGS),confirm_submit=True)
        kwargs.update(overrides)
        return control.make_resume_request(**kwargs)

    def bootstrap(self,req):
        out=self.root/"package"
        control.package(self.repo,out,req)
        metadata=json.loads((out/"kernel-metadata.json").read_text())
        self.assertEqual(metadata["kernel_sources"],[req["resume"]["parent_kernel_ref"]])
        self.assertTrue(metadata["is_private"]);self.assertFalse(metadata["enable_internet"])
        code=(out/"kernel.py").read_text().replace('"/kaggle/working"',repr(str(self.work))).replace('"/kaggle/input"',repr(str(self.input)))
        return subprocess.run([sys.executable,"-c",code],capture_output=True,text=True)

    def test_real_bootstrap_resume_with_pinned_parent_and_digest(self):
        r=self.bootstrap(self.request())
        self.assertEqual(r.returncode,0,r.stderr)
        child=self.work/"candidate-vishtuti-scratch-123/RESUME_CHECKPOINT.json"
        self.assertTrue(child.exists())
        status=json.loads((self.work/"KAGGLE_RUN_STATUS.json").read_text())
        self.assertEqual(status["resume_checkpoint_manifest_sha256"],control.sha256_bytes(child.read_bytes()))
        control.validate_collected("navasanganakah","navasanganakah/vishtuti-scratch-123",self.work)
        report=json.loads((self.work/"verified-status.json").read_text())
        self.assertEqual(report["resume_checkpoint_manifest_sha256"],status["resume_checkpoint_manifest_sha256"])
        self.assertFalse(report["production_approved"])

    def test_next_stage_requires_exact_progression(self):
        r=self.bootstrap(self.request(settings=dict(SETTINGS,max_length=1024,resume_next_stage=True)))
        self.assertEqual(r.returncode,0,r.stderr)

    def test_skip_stage_refused_before_trainer(self):
        r=self.bootstrap(self.request(settings=dict(SETTINGS,max_length=2048,resume_next_stage=True)))
        self.assertNotEqual(r.returncode,0)
        self.assertIn("exactly one stage",r.stderr)
        self.assertFalse((self.work/"candidate-vishtuti-scratch-123").exists())

    def test_reject_mutated_checkpoint_digest(self):
        (self.candidate/"RESUME_CHECKPOINT.json").write_text("tampered")
        r=self.bootstrap(self.request())
        self.assertNotEqual(r.returncode,0)
        self.assertIn("differs from approved digest",r.stderr)
        self.assertFalse((self.work/"candidate-vishtuti-scratch-123").exists())

    def test_reject_parent_status_without_manifest_digest(self):
        del self.parent_status["resume_checkpoint_manifest_sha256"]
        self.write_meta()
        r=self.bootstrap(self.request())
        self.assertNotEqual(r.returncode,0)
        self.assertIn("differs from approved digest",r.stderr)
        self.assertFalse((self.work/"candidate-vishtuti-scratch-123").exists())

    def test_reject_incomplete_parent(self):
        self.parent_status["state"]="failed";self.write_meta()
        r=self.bootstrap(self.request())
        self.assertNotEqual(r.returncode,0)
        self.assertIn("metadata differs",r.stderr)

    def test_safety_request_guards_and_no_run_stage(self):
        for kwargs in ({"confirm_submit":False},{"run_attempt":2},{"parent_manifest_sha256":"bad"},
                {"parent_kernel_ref":"thirdparty/vishtuti-scratch-122"},{"run_id":"122"},
                {"settings":dict(SETTINGS,max_steps=0)},{"settings":dict(SETTINGS,resume_next_stage="yes")}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                self.request(**kwargs)
        plan=self.request(mode="plan",settings=dict(SETTINGS,max_length=4096,resume_next_stage=True))
        self.assertFalse(plan["training_requested"])
        with self.assertRaises(ValueError):control.push_command(self.root,plan)
        stage=self.request(mode="stage")
        self.assertEqual(control.push_command(self.root,stage)[-1],"--no-run")

    def test_workflow_local_plan_only(self):
        env={"GITHUB_REF":"refs/heads/main","GITHUB_RUN_ID":"123","GITHUB_SHA":"b"*40,
             "OPERATION":"plan","KAGGLE_OWNER":"navasanganakah","PARENT_KERNEL_REF":self.parent_request["kernel_ref"],
             "PARENT_MANIFEST_SHA256":self.sha,"DATASET_REF":"navasanganakah/corpus","MANIFESTS_SHA256":self.bundle_hash,
             "RESUME_SETTINGS":json.dumps(SETTINGS)}
        estimate={"mode":"dry-run","profile":"starter","model_allocated":False,
           "estimate":{"configured_max_positions":200000,"actual_stage_length":512,"optimizer":"adafactor",
             "fits_device_budget":True,"fits_host_budget":True}}
        from types import SimpleNamespace
        with patch.dict(os.environ,env,clear=True),patch.object(Path,"cwd",return_value=self.repo),patch.object(control.subprocess,"run") as run:
            run.side_effect=[SimpleNamespace(stdout="--resume-from --resume-manifest-sha256 --resume-next-stage"),
                             SimpleNamespace(stdout=json.dumps(estimate))]
            control.resume_workflow()
            self.assertEqual(run.call_count,2)
        request=json.loads((self.repo/"kaggle-scratch-package/run-request.json").read_text())
        self.assertFalse(request["training_requested"])
        self.assertEqual(request["resume"]["parent_manifest_sha256"],self.sha)

if __name__=="__main__":
    unittest.main()
