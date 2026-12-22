import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("foundation_arithmetic", HERE / "tools/foundation_arithmetic.py")
fa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fa)


class FoundationArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fa.generate()

    def test_counts_and_balanced_groups(self):
        self.assertEqual({k: len(v) for k, v in self.rows.items()}, {"train": 720, "validation": 120, "test": 120})
        fa.validate(self.rows)

    def test_reproducible_and_seed_changes(self):
        self.assertEqual(self.rows, fa.generate())
        self.assertNotEqual(self.rows, fa.generate(10))

    def test_no_duplicate_question_or_inverse_group(self):
        every = sum(self.rows.values(), [])
        self.assertEqual(len({r["group_id"] for r in every}), 960)
        self.assertEqual(len({r["question"] for r in every}), 960)

    def test_arithmetic_examples(self):
        self.assertEqual(fa.relation("add", 8, 9), (8, 9, 17))
        self.assertEqual(fa.relation("subtract", 8, 9), (17, 9, 8))
        self.assertEqual(fa.relation("multiply", 8, 9), (8, 9, 72))
        self.assertEqual(fa.relation("divide", 8, 9), (72, 9, 8))

    def test_wrong_answer_fails_closed(self):
        bad = copy.deepcopy(self.rows)
        bad["train"][0]["answer"] = "999999"
        with self.assertRaisesRegex(ValueError, "answer mismatch"):
            fa.validate(bad)

    def test_wrong_question_fails_closed(self):
        bad = copy.deepcopy(self.rows)
        bad["train"][0]["question"] += " 999"
        with self.assertRaisesRegex(ValueError, "prompt"):
            fa.validate(bad)

    def test_duplicate_family_fails_closed(self):
        bad = copy.deepcopy(self.rows)
        bad["train"][1] = copy.deepcopy(bad["train"][0])
        with self.assertRaises(ValueError):
            fa.validate(bad)

    def test_disjoint_output_manifest_hashes_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            m = fa.write_dataset(path)
            for split, item in m["files"].items():
                file = path / item["filename"]
                self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), item["sha256"])
                self.assertEqual(len(file.read_text().splitlines()), item["rows"])
                self.assertEqual(file.parent.name, "train" if split == "train" else "evaluation")
            with self.assertRaises(FileExistsError):
                fa.write_dataset(path)


if __name__ == "__main__":
    unittest.main()
