import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / ("tools/" + name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
ev = load("evaluate_foundation")
fa = load("foundation_arithmetic")


class FoundationEvaluationTests(unittest.TestCase):
    def test_numeric_score_is_strict(self):
        for answer in ("13", " १३\n", "१3"):
            self.assertTrue(ev.exact_number(answer, 13))
        for answer in ("14", "उत्तर 13", "13 14", "013", "13.0", "13?", "13\n14", ""):
            self.assertFalse(ev.exact_number(answer, 13))

    def test_only_known_absent_decoder_is_repaired(self):
        self.assertTrue(ev.decoder_repair_needed({"decoder":None,"pre_tokenizer":{"type":"ByteLevel"}}))
        self.assertFalse(ev.decoder_repair_needed({"decoder":{"type":"Metaspace"},"pre_tokenizer":{"type":"Metaspace"}}))
        self.assertFalse(ev.decoder_repair_needed({"decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"ByteLevel"}}))
        self.assertFalse(ev.decoder_repair_needed({"decoder":None,"pre_tokenizer":{"type":"Whitespace"}}))

    def test_eos_removed_by_configured_id_not_hardcoded_text(self):
        self.assertEqual(ev.trim_terminating_eos([3, 7, 42], 7), [3])
        self.assertEqual(ev.trim_terminating_eos([3, 8, 42], [7, 8]), [3])
        self.assertEqual(ev.trim_terminating_eos([3, 7], None), [3, 7])
        self.assertEqual(ev.trim_terminating_eos([3, 4], 7), [3, 4])

    def test_generation_requires_termination_to_count_as_complete(self):
        class FakeTokenizer:
            def decode(self, ids, skip_special_tokens=False):
                return "".join({1:"13", 2:"\n### END", 3:"extra"}[i] for i in ids)
        tok = FakeTokenizer()
        self.assertEqual(ev.decode_completion(tok, [1], 99, "legacy-v6"), ("13", False))
        self.assertEqual(ev.decode_completion(tok, [1,99], 99, "legacy-v6"), ("13", True))
        self.assertEqual(ev.decode_completion(tok, [1,2,3], 99, "legacy-v6"), ("13", True))
        self.assertEqual(ev.decode_completion(tok, [1,2,3], 99, "plain-qa-hypothesis"), ("13\n### ENDextra", False))

    def test_checkpoint_file_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "f"
            p.write_bytes(b"abc")
            self.assertEqual(ev.sha256_file(p), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_templates_are_explicit(self):
        self.assertEqual(ev.format_prompt("Q", "legacy-v6", "S"), "### SYSTEM:\nS\n### USER:\nQ\n### ASSISTANT:\n")
        with self.assertRaises(ValueError):
            ev.format_prompt("Q", "legacy-v6")
        with self.assertRaises(ValueError):
            ev.format_prompt("Q", "unspecified")

    def test_manifest_read_only_validation_test(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "data"
            fa.write_dataset(p)
            for name in ("validation", "test"):
                self.assertEqual(len(ev.load_eval(p / "manifest.json", name)), 120)
            with self.assertRaises(ValueError):
                ev.load_eval(p / "manifest.json", "train")
            path = p / "evaluation/test.jsonl"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "hash"):
                ev.load_eval(p / "manifest.json", "test")

    def test_manifest_escape_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "data"
            fa.write_dataset(p)
            m = p / "manifest.json"
            j = json.loads(m.read_text())
            j["files"]["test"]["filename"] = "../other.jsonl"
            m.write_text(json.dumps(j))
            with self.assertRaisesRegex(ValueError, "path"):
                ev.load_eval(m, "test")

    def test_summary(self):
        rows = [{"operation":"add","language":"hi","exact":True},
                {"operation":"add","language":"hi","exact":False},
                {"operation":"divide","language":"en","exact":False}]
        s = ev.summarize(rows)
        self.assertEqual((s["total"],s["exact"]), (3,1))
        self.assertEqual(s["by_operation_language"][0]["total"],2)
