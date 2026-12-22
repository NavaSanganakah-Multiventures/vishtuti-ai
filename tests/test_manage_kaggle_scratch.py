import importlib.util
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

P = Path(__file__).resolve().parents[1] / "tools/manage_kaggle_scratch.py"
SPEC = importlib.util.spec_from_file_location("manage_kaggle_scratch", P)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class KaggleOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def request(self, **overrides):
        options = dict(owner="navasanganakah", run_id="12345", commit="a"*40,
                       profile="starter", max_length=1024, mode="plan")
        options.update(overrides)
        return m.make_request(**options)

    def fake_repo(self):
        repo = self.root / "repo"; repo.mkdir()
        for rel in m.SOURCE_FILES:
            p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("print('fixture')\n" if rel.endswith(".py") else "{}")
        return repo

    def test_plan_no_remote_command(self):
        p = self.request()
        self.assertEqual(p["target_context"], 200000)
        self.assertFalse(p["training_requested"])
        with self.assertRaisesRegex(ValueError, "never calls"):
            m.push_command(self.root, p)

    def test_stage_no_run(self):
        p = self.request(mode="stage")
        self.assertEqual(m.push_command(self.root,p)[-1],"--no-run")

    def test_submit_requires_explicit_approval_and_exact_manifest(self):
        with self.assertRaisesRegex(ValueError,"explicit confirmation"):
            self.request(mode="submit", dataset_ref="owner/corpus", manifests_sha256="b"*64,max_steps=1)
        with self.assertRaisesRegex(ValueError,"dataset reference"):
            self.request(mode="submit", confirm_submit=True,max_steps=1)
        with self.assertRaisesRegex(ValueError,"fresh dispatch"):
            self.request(mode="submit", confirm_submit=True, dataset_ref="owner/corpus",manifests_sha256="b"*64,max_steps=1,run_attempt=2)
        p=self.request(mode="submit",confirm_submit=True,dataset_ref="owner/corpus",manifests_sha256="b"*64,max_steps=20)
        cmd=m.push_command(self.root,p)
        self.assertIn("--accelerator",cmd)
        self.assertIn("NvidiaTeslaT4",cmd)
        self.assertNotIn("--no-run",cmd)

    def test_smoke_cap_and_initial_submission_stage(self):
        self.assertEqual(self.request(profile="smoke",max_length=32)["actual_training_length"],32)
        with self.assertRaisesRegex(ValueError,"smoke"):
            self.request(profile="smoke",max_length=512)
        with self.assertRaisesRegex(ValueError,"initial scratch"):
            self.request(mode="submit",max_length=4096,confirm_submit=True,dataset_ref="owner/corpus",
                         manifests_sha256="b"*64,max_steps=1)

    def test_over_budget_submit_fails_before_kaggle(self):
        request=self.request(mode="submit",confirm_submit=True,dataset_ref="owner/corpus",manifests_sha256="b"*64,
                             max_steps=1)
        report={"mode":"dry-run","profile":"starter","model_allocated":False,
                "estimate":{"configured_max_positions":200000,"actual_stage_length":1024,
                            "optimizer":"adafactor","fits_device_budget":False,"fits_host_budget":True}}
        with self.assertRaisesRegex(ValueError,"over-budget"):
            m.validate_preflight(report,request)
        m.validate_preflight(report,self.request())
        report["estimate"]["actual_stage_length"]=512
        with self.assertRaisesRegex(ValueError,"does not match"):
            m.validate_preflight(report,self.request())

    def test_bound_gpu_resources_and_reject_bad_refs(self):
        for flags in ({"owner":"../../x"}, {"run_id":"1;whoami"}, {"commit":"main"},
                      {"max_length":999}, {"memory_budget_gib":32}, {"timeout_seconds":999999}):
            with self.subTest(flags=flags),self.assertRaises(ValueError):
                self.request(**flags)
        with self.assertRaises(ValueError):m.validate_dataset_ref("owner/../../other")
        with self.assertRaises(ValueError):m.status_command("navasanganakah","thirdparty/vishtuti-scratch-1")

    def test_metadata_private_and_source_bundle_no_secret(self):
        with patch.dict(os.environ, {"KAGGLE_API_TOKEN":"not-a-real-token-test"}):
            repo=self.fake_repo();out=self.root/"package"
            req=self.request(mode="submit",confirm_submit=True,dataset_ref="owner/corpus",manifests_sha256="b"*64,max_steps=2)
            made=m.package(repo,out,req)
            meta=json.loads((out/"kernel-metadata.json").read_text())
            self.assertEqual(meta["id"],"navasanganakah/vishtuti-scratch-12345")
            self.assertTrue(meta["is_private"])
            self.assertFalse(meta["enable_internet"])
            self.assertTrue(meta["enable_gpu"])
            self.assertEqual(meta["dataset_sources"],["owner/corpus"])
            self.assertEqual(set(made["packaged_source_sha256"]),set(m.SOURCE_FILES))
            for file in out.iterdir():
                self.assertNotIn("not-a-real-token-test",file.read_text())
            compile((out/"kernel.py").read_text(),"kernel.py","exec")
            with self.assertRaises(FileExistsError):m.package(repo,out,req)

    def test_bundle_digest_changes_when_manifest_changes(self):
        for key in m.MANIFEST_KEYS:
            p=self.root/m.DATA_FILES[key];p.parent.mkdir(exist_ok=True);p.write_text("{}")
        h=m.bundle_hash(self.root)
        self.assertEqual(len(h),64)
        (self.root/m.DATA_FILES["train_manifest"]).write_text('{"changed":true}')
        self.assertNotEqual(m.bundle_hash(self.root),h)

    def test_flat_and_nested_bundle_hashes_are_equal(self):
        for key in m.MANIFEST_KEYS:
            p=self.root/m.DATA_FILES[key];p.parent.mkdir(exist_ok=True);p.write_text('{"key":"'+key+'"}')
        expected=m.bundle_hash(self.root)
        flat=self.root/"flat";flat.mkdir()
        for key in m.MANIFEST_KEYS:
            (flat/m.FLAT_DATA_FILES[key]).write_bytes((self.root/m.DATA_FILES[key]).read_bytes())
        self.assertEqual(m.bundle_hash(flat),expected)
        for key in m.MANIFEST_KEYS:
            (self.root/m.FLAT_DATA_FILES[key]).write_bytes((flat/m.FLAT_DATA_FILES[key]).read_bytes())
        with self.assertRaisesRegex(ValueError,"exactly one"):
            m.bundle_hash(self.root)

    def test_collection_narrow_status_and_unverified_output_rejected(self):
        ref="navasanganakah/vishtuti-scratch-12345"
        cmd=m.collect_command("navasanganakah",ref,self.root)
        self.assertEqual(cmd[-1],m.STATUS_FILE_PATTERN)
        (self.root/"KAGGLE_RUN_REQUEST.json").write_text(json.dumps({"schema":"vishtuti-kaggle-request-v1","kernel_ref":ref,"source_commit":"a"*40,"training_requested":True}))
        (self.root/"KAGGLE_RUN_STATUS.json").write_text(json.dumps({"schema":"vishtuti-kaggle-status-v1","kernel_ref":ref,"source_commit":"a"*40,
            "state":"completed_candidate_not_promoted","training_requested":True,"production_approved":False,"untrusted":"DO NOT RE-SHARE"}))
        m.validate_collected("navasanganakah",ref,self.root)
        self.assertNotIn("DO NOT RE-SHARE",(self.root/"verified-status.json").read_text())
        s=json.loads((self.root/"KAGGLE_RUN_STATUS.json").read_text());s["state"]="dry_run_completed"
        (self.root/"KAGGLE_RUN_STATUS.json").write_text(json.dumps(s))
        with self.assertRaisesRegex(ValueError,"contradicts"):m.validate_collected("navasanganakah",ref,self.root)
        s["production_approved"]=True
        (self.root/"KAGGLE_RUN_STATUS.json").write_text(json.dumps(s))
        with self.assertRaises(ValueError):m.validate_collected("navasanganakah",ref,self.root)

    def test_workflow_plan_executes_only_local_preflight_and_packages(self):
        repo = self.fake_repo()
        env = {"GITHUB_REF":"refs/heads/main","GITHUB_RUN_ID":"1357","GITHUB_SHA":"a"*40,
               "OPERATION":"plan","PROFILE":"large","OPTIMIZER":"adafactor","MAX_LENGTH":"512"}
        with patch.dict(os.environ, env, clear=True), patch.object(Path,"cwd",return_value=repo), patch.object(m.subprocess,"run") as run:
            run.return_value.stdout=json.dumps({"mode":"dry-run","profile":"large","model_allocated":False,
                "estimate":{"configured_max_positions":200000,"actual_stage_length":512,
                            "optimizer":"adafactor","fits_device_budget":True,"fits_host_budget":True}})
            m.workflow()
            self.assertEqual(run.call_count,1)
            args=run.call_args.args[0]
            self.assertIn("train_scratch.py",args[1])
            self.assertIn("adafactor",args)
            self.assertNotIn("kaggle",args)
            packaged=json.loads((repo/"kaggle-scratch-package/run-request.json").read_text())
            self.assertFalse(packaged["training_requested"])
            self.assertEqual(packaged["profile"],"large")

    def test_empty_monitor_registry_and_invalid_owner(self):
        p=self.root/"runs.json"
        p.write_text('{"schema":"vishtuti-kaggle-runs-v1","active":[]}')
        self.assertEqual(m.active_refs(p,"navasanganakah"),[])
        p.write_text('{"schema":"vishtuti-kaggle-runs-v1","active":["other/vishtuti-scratch-1"]}')
        with self.assertRaises(ValueError):m.active_refs(p,"navasanganakah")
