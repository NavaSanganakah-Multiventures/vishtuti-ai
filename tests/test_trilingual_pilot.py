import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import prepare_trilingual_pilot as pilot
import prepare_text_corpus as prep
import manage_kaggle_scratch as control


class OriginalPilotTests(unittest.TestCase):
    def test_all_languages_in_all_splits(self):
        report=pilot.coverage(pilot.SOURCE)
        self.assertEqual(set(report),{"train","validation","test"})
        self.assertEqual(sum(sum(x.values()) for x in report.values()),108)
        for counts in report.values():
            self.assertEqual(set(counts),{"hi","en","sa"})
            self.assertEqual(len(set(counts.values())),1)
            self.assertGreater(min(counts.values()),0)

    def test_approved_stage_has_no_test_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"dataset"
            report=pilot.build(pilot.SOURCE,out,"testowner/vishtuti-scratch-pilot-1")
            self.assertTrue(report["pilot"])
            self.assertFalse(report["production_approved"])
            self.assertEqual(report["manifest_bundle_sha256"],control.bundle_hash(out))
            self.assertFalse(report["test_text_included"])
            self.assertEqual(set(p.name for p in out.iterdir()),
                             set(control.FLAT_DATA_FILES.values())|{"dataset-metadata.json"})
            self.assertEqual(report["record_counts"],
                             {k:sum(v.values()) for k,v in report["language_record_counts"].items()})
            source=[json.loads(line) for line in pilot.SOURCE.read_text().splitlines()]
            test_texts={row["text"] for row in source if prep.group_split(row["group_id"])=="test"}
            for split in ("train","validation"):
                rows=[json.loads(line) for line in (out/control.FLAT_DATA_FILES[split+"_data"]).read_text().splitlines()]
                self.assertTrue(test_texts.isdisjoint({row["text"] for row in rows}))

    def test_duplicate_or_missing_language_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.jsonl"
            rows=pilot.SOURCE.read_text().splitlines()
            path.write_text("\n".join(rows[:-1]+[rows[0]])+"\n")
            with self.assertRaises(ValueError):
                pilot.coverage(path)
            path.write_text("\n".join(rows[:-1])+"\n")
            with self.assertRaises(ValueError):
                pilot.coverage(path)


if __name__=="__main__":
    unittest.main()
