"""Resume checkpoint contract and tiny real CPU equivalence fixture."""
import contextlib
import base64
import io
import subprocess
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
try:
    import scratch_resume as resume
    import manage_kaggle_scratch as kaggle
    import train_scratch as runner
    import data_ledger as ledger
finally:
    sys.path.pop(0)

try:
    import torch
    import tokenizers
    import safetensors
except (ImportError,OSError):
    torch=None


class ResumeContractTests(unittest.TestCase):
    def test_packaged_trainer_contains_resume_dependency_and_dry_runs(self):
        payload=kaggle.source_payload(ROOT)
        self.assertIn("tools/scratch_resume.py",payload)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for rel,item in payload.items():
                destination=root/rel
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(base64.b64decode(item["base64"],validate=True))
                self.assertEqual(ledger.sha_file(destination),item["sha256"])
            completed=subprocess.run([sys.executable,str(root/"tools/train_scratch.py"),
                                      "--profile","smoke","--max-length","32"],
                                     cwd=root,capture_output=True,text=True,timeout=20)
            self.assertEqual(completed.returncode,0,completed.stderr)
            report=json.loads(completed.stdout)
            self.assertEqual(report["mode"],"dry-run")
            self.assertFalse(report["model_allocated"])

    def test_parent_events_exact_cursor_and_span(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            segments=[("a",0,4,[1,2,3,4]),("b",3,6,[4,5,6])]
            parent={"directory":root,"manifest":{"stage_segment_count":2,
                    "session_start_cursor":1,"next_segment_cursor":2}}
            with (root/"consumption.jsonl").open("w",encoding="utf-8") as stream:
                runner.log_successful_step(stream,"b",3,6,2)
            resume.verify_parent_events(parent,segments)
            with (root/"consumption.jsonl").open("w",encoding="utf-8") as stream:
                runner.log_successful_step(stream,"a",0,4,2)
            with self.assertRaisesRegex(ValueError,"ordered consumption"):
                resume.verify_parent_events(parent,segments)

    def test_completion_manifest_hashes_every_required_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in resume.PAYLOADS:
                (root/name).write_bytes(name.encode("utf-8"))
            manifest=resume.completion_manifest(root,32,1,2,10,"a"*64,5)
            self.assertEqual(set(manifest["payload_sha256"]),set(resume.PAYLOADS))
            self.assertEqual(manifest["next_segment_cursor"],2)
            self.assertEqual(manifest["cumulative_successful_steps"],5)
            (root/"optimizer-state.pt").unlink()
            with self.assertRaisesRegex(ValueError,"checkpoint payload"):
                resume.completion_manifest(root,32,1,2,10,"a"*64,5)


@unittest.skipIf(torch is None,"Optional runtime fixture needs CPU PyTorch/tokenizers/safetensors")
class ScratchResumeRuntimeTests(unittest.TestCase):
    def test_same_stage_exact_resume_and_explicit_next_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows={"train":[{"text":"First local sentence: क ख ग.","group_id":"a"},
                           {"text":"Second text with tab\tand braces{x}.","group_id":"b"},
                           {"text":"Third text 1 + 2 = 3.","group_id":"c"}],
                  "validation":[{"text":"Held-out Hindi नमस्ते।","group_id":"d"}],
                  "test":[{"text":"Never opened after manifest construction.","group_id":"e"}]}
            inputs={}
            for split,data in rows.items():
                raw=root/(split+".jsonl")
                raw.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in data),encoding="utf-8")
                manifest=ledger.build_manifest(raw,dataset_id="resume-fixture",version="v1",split=split,
                     source_ref="generated fixture",license_label="internal fixture",
                     group_namespace="resume-fixture",training_use_declared=split=="train")
                index=root/(split+".json")
                index.write_text(json.dumps(manifest),encoding="utf-8")
                inputs[split]=(raw,index)
            inputs["test"][0].unlink()
            flags=["--profiles",str(ROOT/"configs/scratch_profiles.json"),
                   "--profile","smoke","--device","cpu","--optimizer","adafactor",
                   "--cpu-threads","1","--train-data",str(inputs["train"][0]),"--train-manifest",str(inputs["train"][1]),
                   "--validation-data",str(inputs["validation"][0]),"--validation-manifest",str(inputs["validation"][1]),
                   "--test-manifest",str(inputs["test"][1]),"--code-commit","a"*40]
            def call(extra,expected=0):
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()) as stderr:
                    result=runner.main(flags+extra)
                self.assertEqual(result,expected,stderr.getvalue())
            full=root/"full";first=root/"first";second=root/"second";later=root/"later"
            def train_flags(output,length,steps):
                return ["--train","--max-length",str(length),"--max-steps",str(steps),
                        "--output",str(output),"--run-id",output.name]
            call(train_flags(full,32,2))
            call(train_flags(first,32,1))
            parent_hash=ledger.sha_file(first/resume.MANIFEST)
            resume_flags=["--resume-from",str(first),"--resume-manifest-sha256",parent_hash]
            call(train_flags(second,32,1)+resume_flags)
            full_run=ledger.load_json(full/"completed-run.json")
            second_run=ledger.load_json(second/"completed-run.json")
            self.assertEqual(full_run["tokenizer_sha256"],second_run["tokenizer_sha256"])
            self.assertEqual(full_run["output_tensor_state_sha256"],second_run["output_tensor_state_sha256"])
            self.assertEqual((full/"consumption.jsonl").read_text(),
                             (first/"consumption.jsonl").read_text()+(second/"consumption.jsonl").read_text())
            self.assertEqual(second_run["base_checkpoint_sha256"],ledger.sha_file(first/"model.safetensors"))
            self.assertEqual(second_run["actual_training_metrics"]["optimizer_steps_total"],2)
            m=ledger.load_json(second/resume.MANIFEST)
            self.assertEqual(m["next_segment_cursor"],2)
            self.assertEqual(m["cumulative_successful_steps"],2)
            # Parent metadata alone cannot allow next-stage repetition.
            call(["--max-length","64"]+resume_flags,2)
            call(train_flags(later,64,1)+resume_flags+["--resume-next-stage"])
            later_run=ledger.load_json(later/"completed-run.json")
            self.assertEqual(later_run["resume"]["mode"],"explicit-next-stage-reprocess-verified-corpus")
            self.assertEqual(later_run["resume"]["stage_start_cursor"],0)
            self.assertEqual(later_run["actual_training_metrics"]["optimizer_steps_total"],2)
            self.assertFalse(inputs["test"][0].exists())
            # A changed payload or wrong external digest must refuse in dry-run.
            call(["--max-length","32","--resume-from",str(first),"--resume-manifest-sha256","0"*64],2)
            with (first/"optimizer-state.pt").open("ab") as stream:
                stream.write(b"tampered")
            call(["--max-length","32"]+resume_flags,2)


if __name__=="__main__":
    unittest.main()
