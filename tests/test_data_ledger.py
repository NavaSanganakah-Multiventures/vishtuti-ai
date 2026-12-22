import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

P = Path(__file__).resolve().parents[1] / "tools/data_ledger.py"
SPEC = importlib.util.spec_from_file_location("data_ledger", P)
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def manifest(self, name, rows, split="train", version="v1", dataset="math", approve=True):
        file = self.root / (name + ".jsonl")
        file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return d.build_manifest(file,dataset_id=dataset,version=version,split=split,
            source_ref="original generated examples",license_label="owner-declared internal use",
            training_use_declared=approve,group_namespace="math-family")

    def pair(self):
        return [self.manifest("train", [{"question":"2+3","answer":"5","group_id":"add:2:3"}]),
                self.manifest("test", [{"question":"4+3","answer":"7","group_id":"add:3:4"}], split="test")]

    def make_run(self, manifests):
        return {"schema":"vishtuti-training-run-v1","run_id":"candidate-1","phase":"experiment",
                "code_commit":"1"*40,"base_checkpoint_sha256":"a"*64,"tokenizer_sha256":"b"*64,
                "dataset_manifest_sha256":[m["manifest_sha256"] for m in manifests],
                "status":"planned","consumption":{"status":"not_run"},"output_checkpoint_sha256":None}

    def test_normalization_preserves_code_whitespace(self):
        self.assertEqual(d.normalize_content("e\u0301\r\n\tcode"), "é\n\tcode")
        self.assertNotEqual(d.hash_value(d.content_of({"text":" x"})),d.hash_value(d.content_of({"text":"x"})))

    def test_manifest_has_hashes_not_raw_record_content(self):
        m=self.manifest("a",[{"question":"private question","answer":"private response"}])
        self.assertIn("record_id",m["records"][0])
        self.assertNotIn("private question",json.dumps(m))
        d.validate_manifest(m)

    def test_exact_duplicate_rejected_within_file(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.manifest("dup",[{"text":"é"},{"text":"e\u0301"}])

    def test_exact_duplicate_rejected_across_splits(self):
        a=self.manifest("a",[{"text":"same"}])
        b=self.manifest("b",[{"text":"same"}],split="test")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            d.audit_selection([a,b])

    def test_conflicting_same_question_cannot_cross_splits(self):
        a=self.manifest("a",[{"question":"e\u0301?","answer":"one"}])
        b=self.manifest("b",[{"question":"é?","answer":"two"}],split="test")
        with self.assertRaisesRegex(ValueError,"same canonical question"):
            d.audit_selection([a,b])

    def test_conflicting_question_in_single_file_rejected(self):
        with self.assertRaisesRegex(ValueError,"repeated or conflicting question"):
            self.manifest("a",[{"question":"Q","answer":"A"},{"question":"Q","answer":"B"}])

    def test_relation_groups_cannot_cross_splits(self):
        a=self.manifest("a",[{"text":"2+3=5","group_id":"family"}])
        b=self.manifest("b",[{"text":"5-3=2","group_id":"family"}],split="test")
        with self.assertRaisesRegex(ValueError,"group crosses"):
            d.audit_selection([a,b])

    def test_inconsistent_group_namespace_cannot_hide_split_leakage(self):
        a=self.manifest("a",[{"text":"2+3=5","group_id":"family"}])
        b=self.manifest("b",[{"text":"5-3=2","group_id":"family"}],split="test")
        b["group_namespace"]="other"
        b["records"][0]["group_sha256"]=d.hash_value(["other","family"])
        b["manifest_sha256"]=d.hash_value({k:v for k,v in b.items() if k!="manifest_sha256"})
        with self.assertRaisesRegex(ValueError,"namespace"):
            d.audit_selection([a,b])

    def test_mixed_versions_fail(self):
        a=self.manifest("a",[{"text":"first"}])
        b=self.manifest("b",[{"text":"second"}],split="test",version="v2")
        with self.assertRaisesRegex(ValueError,"mixed versions"):
            d.audit_selection([a,b])

    def test_tampering_detected(self):
        a=self.manifest("a",[{"text":"first"}]);a["record_count"]=4
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            d.validate_manifest(a)

    def test_missing_training_use_declaration_rejected(self):
        with self.assertRaisesRegex(ValueError,"explicitly declared"):
            self.manifest("a",[{"text":"first"}],approve=False)

    def test_planned_is_not_learned(self):
        m=self.pair();r=self.make_run(m)
        self.assertFalse(d.validate_run(r,m)["learning_verified"])
        r["consumption"]={"status":"recorded","presentations":[]}
        with self.assertRaisesRegex(ValueError,"planned"):
            d.validate_run(r,m)

    def test_completed_counts_and_log_must_match(self):
        m=self.pair();r=self.make_run(m);rid=m[0]["records"][0]["record_id"]
        log=self.root/"log.jsonl"
        log.write_text(json.dumps({"record_id":rid,"count":1})+"\n"+json.dumps({"record_id":rid,"count":2})+"\n")
        r.update(status="completed",output_checkpoint_sha256="c"*64,
            consumption={"status":"recorded","presentations":[{"record_id":rid,"count":3}],"log_sha256":d.sha_file(log)})
        self.assertEqual(d.validate_run(r,m,log)["status"],"completed")
        with self.assertRaisesRegex(ValueError,"actual JSONL"):
            d.validate_run(r,m)
        r["consumption"]["presentations"][0]["count"]=2
        with self.assertRaisesRegex(ValueError,"mismatch"):
            d.validate_run(r,m,log)

    def test_random_init_planned_does_not_require_fake_checkpoint(self):
        m=self.pair();r=self.make_run(m)
        r.update(base_checkpoint_sha256=None, initialization={"type":"random","seed":42,
            "config_sha256":"c"*64,"initial_weights_sha256":None})
        self.assertEqual(d.validate_run(r,m)["status"],"planned")
        r["base_checkpoint_sha256"]="a"*64
        with self.assertRaisesRegex(ValueError,"also claim"):
            d.validate_run(r,m)

    def test_completed_random_init_requires_actual_initial_weights_hash(self):
        m=self.pair();r=self.make_run(m);rid=m[0]["records"][0]["record_id"]
        log=self.root/"log.jsonl";log.write_text(json.dumps({"record_id":rid,"count":1}))
        r.update(base_checkpoint_sha256=None,initialization={"type":"random","seed":42,
            "config_sha256":"c"*64,"initial_weights_sha256":None},status="completed",
            output_checkpoint_sha256="d"*64,consumption={"status":"recorded",
            "presentations":[{"record_id":rid,"count":1}],"log_sha256":d.sha_file(log)})
        with self.assertRaisesRegex(ValueError,"initial weights digest"):
            d.validate_run(r,m,log)
        r["initialization"]["initial_weights_sha256"]="e"*64
        self.assertEqual(d.validate_run(r,m,log)["status"],"completed")

    def test_completed_cannot_consume_eval(self):
        m=self.pair();r=self.make_run(m);rid=m[1]["records"][0]["record_id"]
        log=self.root/"log.jsonl";log.write_text(json.dumps({"record_id":rid,"count":1}))
        r.update(status="completed",output_checkpoint_sha256="c"*64,
            consumption={"status":"recorded","presentations":[{"record_id":rid,"count":1}],"log_sha256":d.sha_file(log)})
        with self.assertRaisesRegex(ValueError,"non-training"):
            d.validate_run(r,m,log)

    def test_repository_prepared_index_reproduces(self):
        root = P.parents[1]
        index = json.loads((root / "registry/foundation-arithmetic-v1.json").read_text())
        spec = importlib.util.spec_from_file_location("foundation_arithmetic_for_ledger", root / "tools/foundation_arithmetic.py")
        f = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(f)
        path = self.root / "foundation"
        f.write_dataset(path, index["seed"])
        manifests = []
        for split, expected in index["splits"].items():
            sub = "train" if split == "train" else "evaluation"
            m = d.build_manifest(path / sub / (split + ".jsonl"), dataset_id=index["dataset_id"],
                version=index["dataset_version"], split=split, source_ref=index["source_ref"],
                license_label=index["license_label"], group_namespace=index["group_namespace"],
                training_use_declared=(split == "train"))
            self.assertEqual({k:m[k] for k in expected}, expected)
            manifests.append(m)
        self.assertEqual(d.audit_selection(manifests)["record_counts"], {"train":720,"validation":120,"test":120})
        self.assertEqual(index["status"], "prepared_not_trained")
        self.assertIsNone(index["training_run"])

    def test_historical_unknown_is_not_zero_records(self):
        r={"schema":"vishtuti-training-run-v1","run_id":"historical","phase":"instruction",
           "code_commit":None,"base_checkpoint_sha256":None,"tokenizer_sha256":None,
           "dataset_manifest_sha256":[],"status":"historical_unknown",
           "consumption":{"status":"unknown","reason":"old trace not saved"}}
        result=d.validate_run(r,[])
        self.assertIsNone(result["record_counts"])
        self.assertFalse(result["learning_verified"])
