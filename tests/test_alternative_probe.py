import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prepare_alternative_probe import prepare_alternative_probe


class AlternativeProbeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.objects = [
            {"id": "A", "group": "core", "question": "Example A", "model_answer": "original A",
             "reference_answer": "An intentionally preserved final line.\n#### 66"},
            {"id": "B", "group": "second", "question": "Example B", "model_answer": "original B",
             "reference_answer": "#### 2"},
        ]
        self.drafts = [
            {"id": "A", "method": "Subtract losses", "solution": "The score is <<70-6=64>>64."},
            {"id": "B", "method": "", "solution": "", "reason": "Another method not found"},
        ]

    def write_inputs(self):
        (self.root / "slice.jsonl").write_text(
            "\n".join(json.dumps(obj) for obj in self.objects), encoding="utf-8"
        )
        (self.root / "alternative_solution_drafts.json").write_text(
            json.dumps(self.drafts), encoding="utf-8"
        )

    def test_preserves_all_rows_and_gt_final_without_annotations(self):
        self.write_inputs()
        path = prepare_alternative_probe(self.root)
        rows = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False).to_dict("records")
        self.assertEqual([row["id"] for row in rows], ["A", "B"])
        self.assertEqual(rows[0]["alternative_answer"], "The score is <<70-6=64>>64.\n\n#### 66")
        self.assertEqual(rows[0]["status"], "alternative_found")
        self.assertEqual(rows[0]["comment"], "")
        self.assertEqual(rows[1]["status"], "no_alternative_found")
        self.assertEqual(rows[1]["alternative_answer"], "")
        self.assertTrue(all(row["manual_review"] == "" for row in rows))

    def test_rejects_invalid_steps_before_writing_csv(self):
        for solution in ("<<2*3+1=7>>", "<<2*(3)=6>>", "<<2*3=7>>", "<<2*3=6>"):
            with self.subTest(solution=solution):
                self.drafts[0]["solution"] = solution
                self.write_inputs()
                with self.assertRaises(ValueError):
                    prepare_alternative_probe(self.root)
                self.assertFalse((self.root / "alternative_solutions.csv").exists())

    def test_rejects_incomplete_coverage(self):
        self.drafts.pop()
        self.write_inputs()
        with self.assertRaises(ValueError):
            prepare_alternative_probe(self.root)


if __name__ == "__main__":
    unittest.main()
