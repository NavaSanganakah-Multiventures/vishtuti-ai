"""Offline scratch-runner contracts; no model download or ML dependency."""
import argparse
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
try:
    import train_scratch as runner
    import data_ledger as ledger
finally:
    sys.path.pop(0)


class ScratchProfilesTests(unittest.TestCase):
    def test_profiles_have_200k_capacity_and_large_estimate(self):
        path=ROOT/"configs/scratch_profiles.json"
        for name,expected in [("starter",100092672),("medium",385076480),("large",1161660416)]:
            p,c=runner.load_profile(path,name)
            self.assertEqual(p["max_position_embeddings"],200000)
            self.assertEqual(c[-1],200000)
            self.assertEqual(runner.parameter_count(p),expected)
            self.assertGreaterEqual(runner.receptive_range(p),200000)
        large,_=runner.load_profile(path,"large")
        self.assertGreater(runner.estimate_memory(large,200000)["estimated_device_gib"],16)
        self.assertFalse(runner.estimate_memory(large,1024)["empirical_long_context_quality_verified"])
        adam=runner.estimate_memory(large,512,optimizer="adamw")
        afa=runner.estimate_memory(large,512,optimizer="adafactor")
        self.assertGreater(adam["estimated_device_gib"],16)
        self.assertLess(afa["estimated_device_bytes"],adam["estimated_device_bytes"])
        self.assertGreater(runner.estimate_memory(large,512,optimizer="adafactor",amp=True)["estimated_device_bytes"],afa["estimated_device_bytes"])

    def test_dryrun_default_without_model_or_dataset(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            rc=runner.main(["--profile","large","--max-length","200000"])
        self.assertEqual(rc,0)
        data=json.loads(stdout.getvalue())
        self.assertEqual(data["mode"],"dry-run")
        self.assertFalse(data["model_allocated"])
        self.assertFalse(data["estimate"]["fits_device_budget"])
        self.assertFalse(data["test_data_read"])

    def test_train_needs_all_manifests_and_sources(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(runner.main(["--profile","smoke","--max-length","32","--train"]),2)

    def test_token_segments_cover_each_next_token_once(self):
        class Tokenizer:
            def encode(self,text,add_special_tokens):
                return argparse.Namespace(ids=[ord(c)+6 for c in text])
            def decode(self,ids,skip_special_tokens):
                return "".join(chr(i-6) for i in ids)
        segments=runner.token_segments([("rid","abcdefgh")],Tokenizer(),4)
        self.assertEqual([(s,e) for _,s,e,_ in segments],[(0,4),(3,7),(6,10)])
        all_targets=[i for _,_,_,ids in segments for i in ids[1:]]
        self.assertEqual(all_targets,[ord(c)+6 for c in "abcdefgh"]+[0])
        self.assertEqual(segments[0][3][0],2)

    def test_lossy_tokenizer_is_refused(self):
        class Lossy:
            def encode(self,text,add_special_tokens):
                return argparse.Namespace(ids=[9])
            def decode(self,ids,skip_special_tokens):
                return "wrong"
        with self.assertRaisesRegex(ValueError,"roundtrip"):
            runner.token_segments([("id","text")],Lossy(),4)


class ScratchDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def corpus(self,split,row):
        path=self.root/(split+".jsonl")
        path.write_text(json.dumps(row,ensure_ascii=False)+"\n",encoding="utf-8")
        manifest=ledger.build_manifest(path,dataset_id="text-fixture",version="v1",
            split=split,source_ref="owner fixture",license_label="internal fixture",
            group_namespace="fixture",training_use_declared=(split=="train"))
        proof=self.root/(split+".json")
        proof.write_text(json.dumps(manifest),encoding="utf-8")
        return path,proof,manifest

    def test_verify_source_bytes_and_records(self):
        path,_,manifest=self.corpus("train",{"text":" नमस्ते\tcode\n","group_id":"g"})
        rows,size=runner.verify_text_file(path,manifest,10000)
        self.assertEqual(rows[0][1]," नमस्ते\tcode\n")
        self.assertEqual(rows[0][0],manifest["records"][0]["record_id"])
        self.assertEqual(size,path.stat().st_size)
        with path.open("a",encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError,"Source bytes"):
            runner.verify_text_file(path,manifest,10000)

    def test_instruction_qa_refused_in_base_pretraining(self):
        path,_,manifest=self.corpus("train",{"question":"q","answer":"a"})
        with self.assertRaisesRegex(ValueError,"TEXT only"):
            runner.verify_text_file(path,manifest,10000)

    def test_test_manifest_is_audit_only(self):
        train,tm,_=self.corpus("train",{"text":"train","group_id":"1"})
        val,vm,_=self.corpus("validation",{"text":"held","group_id":"2"})
        test,xm,_=self.corpus("test",{"text":"never opened","group_id":"3"})
        test.unlink()  # Test data must not be needed or read.
        args=argparse.Namespace(train_data=train,train_manifest=tm,
             validation_data=val,validation_manifest=vm,test_manifest=xm,
             max_corpus_bytes=10000,train=True)
        _,report,rows,held,_=runner.audit_inputs(args)
        self.assertEqual(report["record_counts"],{"train":1,"validation":1,"test":1})
        self.assertEqual((rows[0][1],held[0][1]),("train","held"))

    def test_test_manifest_must_describe_text_not_qa(self):
        train,tm,_=self.corpus("train",{"text":"train","group_id":"1"})
        val,vm,_=self.corpus("validation",{"text":"held","group_id":"2"})
        test,xm,_=self.corpus("test",{"question":"q","answer":"a","group_id":"3"})
        test.unlink()
        args=argparse.Namespace(train_data=train,train_manifest=tm,
             validation_data=val,validation_manifest=vm,test_manifest=xm,
             max_corpus_bytes=10000,train=True)
        with self.assertRaisesRegex(ValueError,"TEXT manifests"):
            runner.audit_inputs(args)

    def test_group_leakage_rejected_before_training(self):
        train,tm,_=self.corpus("train",{"text":"train","group_id":"shared"})
        val,vm,_=self.corpus("validation",{"text":"held","group_id":"other"})
        _,xm,_=self.corpus("test",{"text":"test","group_id":"shared"})
        args=argparse.Namespace(train_data=train,train_manifest=tm,
             validation_data=val,validation_manifest=vm,test_manifest=xm,
             max_corpus_bytes=10000,train=True)
        with self.assertRaisesRegex(ValueError,"group crosses"):
            runner.audit_inputs(args)

    def test_logged_segment_is_precise_and_immutable_file_refuses_overwrite(self):
        events=self.root/"events.jsonl"
        with events.open("x",encoding="utf-8") as stream:
            runner.log_successful_step(stream,"a"*64,3,7,1)
        event=json.loads(events.read_text())
        self.assertEqual((event["count"],event["step"],event["supervised_next_tokens"]),(1,1,3))
        self.assertEqual((event["token_start"],event["token_end_exclusive"]),(3,7))
        path=self.root/"run.json"
        runner.write_json_new(path,{"status":"planned"})
        with self.assertRaises(FileExistsError):
            runner.write_json_new(path,{"status":"completed"})
        self.assertEqual(json.loads(path.read_text()),{"status":"planned"})


if __name__=="__main__":
    unittest.main()
