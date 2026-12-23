import importlib.util
import json
import os
from types import SimpleNamespace
from unittest.mock import patch
import sys
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import pack_kaggle_corpus as pack
import data_ledger as ledger
import manage_kaggle_scratch as control
from train_scratch import SPECIALS

class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.files={}
        for split in ("train","validation","test"):
            f=self.root/(split+".jsonl")
            f.write_text(json.dumps({"text":f"{split} नमस्ते।", "group_id":split},ensure_ascii=False)+"\n")
            m=ledger.build_manifest(f,dataset_id="corpus",version="v1",split=split,
                source_ref="owner fixture",license_label="owner generated",training_use_declared=split=="train")
            mf=self.root/(split+"-manifest.json");mf.write_text(json.dumps(m,ensure_ascii=False))
            if split!="test":self.files[control.DATA_FILES[split+"_data"]]=f
            self.files[control.DATA_FILES[split+"_manifest"]]=mf

    def archive(self,extra=None):
        z=self.root/"corpus.zip"
        with zipfile.ZipFile(z,"w") as a:
            for name,p in self.files.items():a.write(p,name)
            if extra:a.writestr(extra,b"not allowed")
        return z

    def stage(self,z,digest=None):
        return pack.stage_zip(z,digest or ledger.sha_file(z),self.root/"out",
                              "navasanganakah/vishtuti-scratch-data-123","other")

    def test_r2_corpus_read_normalizes_bucket_whitespace(self):
        dest=self.root/"download"
        calls=[]
        def fake_run(args, **kwargs):
            calls.append(args)
            if args[2]=="head-object":
                return SimpleNamespace(returncode=0,stdout=json.dumps({"ContentLength":1,"ETag":"fixture"}))
            dest.write_bytes(b"x")
            return SimpleNamespace(returncode=0,stdout="")
        with patch.dict(os.environ,{"AWS_ACCESS_KEY_ID":"fixture","AWS_SECRET_ACCESS_KEY":"fixture"}), patch.object(pack.subprocess,"run",side_effect=fake_run):
            pack.fetch_r2(dest,account_id="a"*32,bucket=" fixture-bucket ",object_key="scratch-corpus/test.zip")
        self.assertEqual(len(calls),2)
        for args in calls:
            self.assertEqual(args[args.index("--bucket")+1],"fixture-bucket")

    def test_validated_private_flat_bundle_never_contains_test_text(self):
        z=self.archive();r=self.stage(z);out=self.root/"out"
        self.assertEqual(r["record_counts"],{"train":1,"validation":1,"test":1})
        self.assertEqual(r["manifest_bundle_sha256"],control.bundle_hash(out))
        self.assertFalse((out/"test.jsonl").exists())
        self.assertEqual(r["status"],"validated_local_not_uploaded")
        self.assertNotIn("--public",pack.private_create_command(out))

    def test_reject_extra_test_or_path_traversal(self):
        for name in ("test/test.jsonl","../../outside"):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"exactly five"):
                self.stage(self.archive(name))

    def test_raw_test_content_cannot_hide_in_extra_manifest_fields(self):
        p=self.files[control.DATA_FILES["test_manifest"]]
        m=json.loads(p.read_text());m["raw_test_text"]="not allowed"
        m["manifest_sha256"]=ledger.hash_value({k:v for k,v in m.items() if k!="manifest_sha256"})
        p.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,"unexpected manifest"):
            self.stage(self.archive())

    def test_reject_wrong_approved_archive_hash(self):
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            self.stage(self.archive(),"a"*64)

    def test_train_content_tamper_rejected(self):
        p=self.files[control.DATA_FILES["train_data"]]
        p.write_text('{"text":"changed","group_id":"train"}\n')
        with self.assertRaisesRegex(ValueError,"record identity"):
            self.stage(self.archive())

    def test_reserved_tokens_rejected_before_private_creation(self):
        for split in ("train","validation"):
            for token in SPECIALS:
                with self.subTest(split=split, token=token):
                    p=self.files[control.DATA_FILES[split+"_data"]]
                    original=p.read_bytes()
                    mf=self.files[control.DATA_FILES[split+"_manifest"]]
                    original_manifest=mf.read_bytes()
                    try:
                        p.write_text(json.dumps({"text":f"example {token}", "group_id":split})+"\n")
                        m=ledger.build_manifest(p,dataset_id="corpus",version="v1",split=split,
                            source_ref="owner fixture",license_label="owner generated",training_use_declared=split=="train")
                        mf.write_text(json.dumps(m))
                        with self.assertRaisesRegex(ValueError,"reserved special-token"):
                            self.stage(self.archive())
                    finally:
                        p.write_bytes(original)
                        mf.write_bytes(original_manifest)
                        import shutil
                        shutil.rmtree(self.root/"out",ignore_errors=True)

    def test_q_and_a_not_scratch_text(self):
        p=self.files[control.DATA_FILES["train_data"]]
        p.write_text('{"question":"Q","answer":"A"}\n')
        m=ledger.build_manifest(p,dataset_id="corpus",version="v1",split="train",
            source_ref="owner fixture",license_label="owner generated",training_use_declared=True)
        self.files[control.DATA_FILES["train_manifest"]].write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,"TEXT"):
            self.stage(self.archive())

if __name__ == "__main__":
    unittest.main()
