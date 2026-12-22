"""A true local CPU random-init smoke step; skipped only when ML runtime absent."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import data_ledger as ledger

HAS_RUNTIME = all(importlib.util.find_spec(x) is not None for x in ("torch","tokenizers","safetensors","numpy"))


@unittest.skipUnless(HAS_RUNTIME, "install scratch CPU test dependencies to run real model fixture")
class ScratchRuntimeIntegration(unittest.TestCase):
    def test_random_init_one_step_and_real_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            rows={
                "train":[{"text":"नमस्ते संसार। Hello world.","group_id":"train-1"},
                         {"text":"गणित 2 + 3 = 5। tab\tbrace{x}.","group_id":"train-2"}],
                "validation":[{"text":"सत्यं वद। Truth is important.","group_id":"val-1"}],
                "test":[{"text":"Unseen fixture row.", "group_id":"test-1"}],
            }
            manifests={}
            for split, values in rows.items():
                data=root/(split+".jsonl")
                data.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in values),encoding="utf-8")
                manifest=ledger.build_manifest(data,dataset_id="scratch-test-fixture",version="v1",split=split,
                    source_ref="generated CPU smoke fixture",license_label="internal fixture",
                    group_namespace="scratch-test-fixture",training_use_declared=split=="train")
                path=root/(split+"-manifest.json")
                path.write_text(json.dumps(manifest),encoding="utf-8")
                manifests[split]=manifest
            # Physically remove test text: only audit its metadata.
            (root/"test.jsonl").unlink()
            output=root/"candidate"
            code_commit=os.environ.get("GITHUB_SHA","a"*40)
            cmd=[sys.executable,str(ROOT/"tools/train_scratch.py"),"--profile","smoke","--max-length","32",
                 "--train-data",str(root/"train.jsonl"),"--train-manifest",str(root/"train-manifest.json"),
                 "--validation-data",str(root/"validation.jsonl"),"--validation-manifest",str(root/"validation-manifest.json"),
                 "--test-manifest",str(root/"test-manifest.json"),"--train","--max-steps","1",
                 "--output",str(output),"--code-commit",code_commit,"--device","cpu","--optimizer","adafactor"]
            env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
            proc=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,timeout=180)
            self.assertEqual(proc.returncode,0,proc.stdout[-3000:]+proc.stderr[-3000:])
            run=json.loads((output/"completed-run.json").read_text())
            self.assertEqual(run["status"],"completed")
            self.assertIsNone(run["base_checkpoint_sha256"])
            self.assertEqual(run["initialization"]["type"],"random")
            self.assertTrue(run["initialization"]["initial_weights_sha256"])
            self.assertEqual(sum(x["count"] for x in run["consumption"]["presentations"]),1)
            validated=ledger.validate_run(run,list(manifests.values()),output/"consumption.jsonl")
            self.assertFalse(validated["learning_verified"])
            self.assertTrue((output/"model.safetensors").is_file())
            self.assertFalse((root/"test.jsonl").exists())
