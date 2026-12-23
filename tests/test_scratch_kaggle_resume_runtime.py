"""Real CPU fixture for source-packaged Kaggle parent and child (no remote call)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import manage_kaggle_scratch as control
import data_ledger as ledger
try:
    import torch
    import tokenizers
    import safetensors
except (ImportError,OSError):
    torch=None


@unittest.skipIf(torch is None,"Optional packaged runtime fixture needs CPU PyTorch/tokenizers/safetensors")
class PackagedContinuationRuntimeTests(unittest.TestCase):
    def test_packaged_parent_and_child_actual_cpu_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            inputs=root/"input"
            corpus=inputs/"datasets"/"navasanganakah"/"fixture"
            corpus.mkdir(parents=True)
            datasets={"train":[{"text":"First local training sentence नमस्ते।","group_id":"a"},
                               {"text":"Second training sentence with braces { } and tab\t.","group_id":"b"},
                               {"text":"Third training 1 + 2 = 3.","group_id":"c"}],
                      "validation":[{"text":"Independent holdout अवलोकन।","group_id":"d"}],
                      "test":[{"text":"Final evaluation never mounted as text.","group_id":"e"}]}
            for split,rows in datasets.items():
                raw=(corpus/control.FLAT_DATA_FILES[split+"_data"]) if split!="test" else root/"test.jsonl"
                raw.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows),encoding="utf-8")
                manifest=ledger.build_manifest(raw,dataset_id="packaged-fixture",version="v1",split=split,
                    source_ref="generated fixture",license_label="owner-generated fixture",
                    training_use_declared=split=="train")
                (corpus/control.FLAT_DATA_FILES[split+"_manifest"]).write_text(json.dumps(manifest),encoding="utf-8")
                if split=="test":
                    raw.unlink()
            # The final evaluation text is deliberately unavailable during both
            # real runs; only the audit-only manifest is mounted.
            self.assertEqual({p.name for p in corpus.iterdir()},set(control.FLAT_DATA_FILES.values()))
            self.assertFalse((root/"test.jsonl").exists())
            train_ids={r["record_id"] for r in ledger.load_json(corpus/"train-manifest.json")["records"]}
            test_ids={r["record_id"] for r in ledger.load_json(corpus/"test-manifest.json")["records"]}
            digest=control.bundle_hash(corpus)
            parent=root/"parent-working";parent.mkdir()
            child=root/"child-working";child.mkdir()
            def execute(request,working,package):
                control.package(ROOT,package,request)
                program=(package/"kernel.py").read_text().replace('"/kaggle/working"',repr(str(working))).replace('"/kaggle/input"',repr(str(inputs)))
                # Production remains explicitly CUDA. The test substitutes CPU
                # and only ever uses the development smoke profile.
                self.assertIn('"--device", "cuda"',program)
                program=program.replace('"--device", "cuda"','"--device", "cpu"')
                run=subprocess.run([sys.executable,"-c",program],capture_output=True,text=True,timeout=180)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                return json.loads((working/"KAGGLE_RUN_STATUS.json").read_text())
            first=control.make_request(owner="navasanganakah",run_id="100",commit="a"*40,
                profile="smoke",max_length=32,mode="submit",optimizer="adafactor",
                dataset_ref="navasanganakah/fixture",manifests_sha256=digest,max_steps=1,confirm_submit=True)
            parent_status=execute(first,parent,root/"parent-package")
            self.assertEqual(parent_status["state"],"completed_candidate_not_promoted")
            prior=inputs/"notebooks"/"navasanganakah"/"vishtuti-scratch-100"
            prior.parent.mkdir(parents=True);parent.rename(prior)
            candidate=prior/"candidate-vishtuti-scratch-100"
            parent_hash=ledger.sha_file(candidate/"RESUME_CHECKPOINT.json")
            self.assertEqual(parent_status["resume_checkpoint_manifest_sha256"],parent_hash)
            req=control.make_resume_request(owner="navasanganakah",run_id="101",commit="b"*40,mode="submit",
                parent_kernel_ref="navasanganakah/vishtuti-scratch-100",parent_manifest_sha256=parent_hash,
                dataset_ref="navasanganakah/fixture",manifests_sha256=digest,confirm_submit=True,
                settings={"profile":"smoke","max_length":32,"max_steps":1,"memory_budget_gib":15,
                          "timeout_seconds":3600,"optimizer":"adafactor","resume_next_stage":False})
            child_status=execute(req,child,root/"child-package")
            output=child/"candidate-vishtuti-scratch-101"
            run=ledger.load_json(output/"completed-run.json")
            self.assertEqual(run["base_checkpoint_sha256"],ledger.sha_file(candidate/"model.safetensors"))
            self.assertEqual(run["actual_training_metrics"]["optimizer_steps_total"],2)
            self.assertEqual(child_status["resume_checkpoint_manifest_sha256"],ledger.sha_file(output/"RESUME_CHECKPOINT.json"))
            self.assertEqual(ledger.sha_file(candidate/"RESUME_CHECKPOINT.json"),parent_hash)
            for session in (candidate,output):
                events=[json.loads(line) for line in (session/"consumption.jsonl").read_text().splitlines()]
                presented={e["record_id"] for e in events}
                self.assertTrue(presented)
                self.assertTrue(presented<=train_ids)
                self.assertTrue(presented.isdisjoint(test_ids))
                self.assertIs(ledger.load_json(session/"validation.json")["test_data_read"],False)
            self.assertFalse(child_status["production_approved"])

if __name__=="__main__":
    unittest.main()
