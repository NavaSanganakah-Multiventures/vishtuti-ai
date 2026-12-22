import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import data_ledger as ledger
import prepare_text_corpus as prep
import pack_kaggle_corpus as pack
import manage_kaggle_scratch as control

class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.source=self.root/"approved.jsonl"
        self.rows=[]
        # Find stable fixture groups for each split, two related excerpts each.
        for split in prep.SPLITS:
            group=next(f"group-{i}" for i in range(1000) if prep.group_split(f"group-{i}")==split)
            for part in (1,2):
                self.rows.append({"text":f"{split} नमस्ते। excerpt {part}","source_ref":"fixture-reviewed", "group_id":group})
        self.write_rows()

    def write_rows(self):
        self.source.write_bytes(b"".join(ledger.canonical_json(r)+b"\n" for r in self.rows))

    def prepare(self,name="approved.zip",sha=None):
        return prep.prepare(self.source, sha or ledger.sha_file(self.source), self.root/name,"owner-generated")

    def test_deterministic_private_training_package_and_groups(self):
        one=self.prepare(); two=self.prepare("two.zip")
        self.assertEqual(one["corpus_zip_sha256"],two["corpus_zip_sha256"])
        self.assertEqual(one["record_counts"],dict.fromkeys(prep.SPLITS,2))
        with zipfile.ZipFile(self.root/"approved.zip") as z:
            self.assertEqual(set(z.namelist()),set(control.DATA_FILES.values()))
            self.assertNotIn("test/test.jsonl",z.namelist())
            self.assertTrue(all(b"test " not in z.read(n) for n in ("train/train.jsonl","validation/validation.jsonl")))
        report=pack.stage_zip(self.root/"approved.zip",one["corpus_zip_sha256"],self.root/"staged",
                              "navasanganakah/vishtuti-scratch-data-123","other")
        self.assertEqual(report["record_counts"],one["record_counts"])

    def test_wrong_digest_fails_without_output(self):
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            self.prepare(sha="a"*64)
        self.assertFalse((self.root/"approved.zip").exists())

    def test_duplicate_canonical_text_rejected(self):
        self.rows.append(dict(self.rows[0],group_id="different-group"))
        self.write_rows()
        with self.assertRaisesRegex(ValueError,"duplicate canonical"):
            self.prepare()

    def test_reserved_token_and_no_missing_split(self):
        self.rows[0]["text"]="<|user|>";self.write_rows()
        with self.assertRaisesRegex(ValueError,"reserved special-token"):
            self.prepare()
        self.rows=self.rows[2:];self.write_rows()
        with self.assertRaisesRegex(ValueError,"all splits"):
            self.prepare()

    def test_current_trainer_limit(self):
        with patch.object(prep,"MAX_SPLIT_BYTES",20):
            with self.assertRaisesRegex(ValueError,"partition exceeds"):
                self.prepare()
        approved=self.prepare()
        with patch.object(pack,"MAX_SPLIT_BYTES",20):
            with self.assertRaisesRegex(ValueError,"64 MiB"):
                pack.stage_zip(self.root/"approved.zip",approved["corpus_zip_sha256"],self.root/"staged",
                               "navasanganakah/vishtuti-scratch-data-123","other")

    def test_test_partition_not_limited_by_training_cap(self):
        for row in self.rows:
            if prep.group_split(row["group_id"])=="test":
                row["text"] += " extra held-out content" * 30
        self.write_rows()
        with patch.object(prep,"MAX_SPLIT_BYTES",400):
            report=self.prepare()
        self.assertGreater(report["partition_bytes"]["test"],400)
        self.assertLessEqual(report["partition_bytes"]["train"],400)
        self.assertLessEqual(report["partition_bytes"]["validation"],400)

    def test_actions_approved_text_validate_no_external_upload(self):
        env={"GITHUB_REF":"refs/heads/main","DATA_OPERATION":"validate",
             "GITHUB_RUN_ID":"123","KAGGLE_OWNER":"navasanganakah",
             "CORPUS_ZIP_SHA256":ledger.sha_file(self.source),"KAGGLE_DATA_LICENSE":"other",
             "CORPUS_FORMAT":"approved-text-jsonl","R2_ACCOUNT_ID":"a"*32,
             "R2_CORPUS_BUCKET":"fixture-bucket","R2_OBJECT_KEY":"scratch-corpus/approved.jsonl"}
        old=Path.cwd()
        try:
            os.chdir(self.root)
            with patch.dict(os.environ,env,clear=True), patch.object(pack,"fetch_r2",side_effect=lambda path,**kw:shutil.copyfile(self.source,path)), patch.object(control,"execute") as upload:
                pack.workflow()
            upload.assert_not_called()
            report=json.loads((self.root/"corpus-stage-report.json").read_text())
            self.assertEqual(report["source_preparation"]["source_sha256"],env["CORPUS_ZIP_SHA256"])
            self.assertEqual(report["status"],"validated_local_not_uploaded")
            self.assertFalse((self.root/"private-kaggle-corpus/test.jsonl").exists())
        finally:
            os.chdir(old)

    def test_malformed_or_unlabelled_rows_refused(self):
        del self.rows[0]["source_ref"];self.write_rows()
        with self.assertRaisesRegex(ValueError,"requires exactly"):
            self.prepare()

if __name__=="__main__":
    unittest.main()
