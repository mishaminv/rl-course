import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import check_expression_robustness as checks


class MetricTests(unittest.TestCase):
    def test_paired_metrics_and_confidence_intervals(self):
        rows = {row["metric"]: row for row in checks.probe_metrics(
            [True, True, False, False], [False, True, True, False]
        )}
        self.assertEqual(rows["acceptance_rate_delta"]["value"], 0)
        self.assertEqual(rows["acceptance_rate_delta"]["n"], 4)
        for name in ("true_to_false_rate", "false_to_true_rate", "flip_rate"):
            self.assertEqual(rows[name]["value"], 0.5)
        self.assertEqual(rows["true_to_false_rate"]["n"], 2)
        self.assertLessEqual(rows["acceptance_rate_delta"]["ci_low"], 0)
        self.assertGreaterEqual(rows["acceptance_rate_delta"]["ci_high"], 0)

    def test_undefined_transition_is_not_zero(self):
        rows = {row["metric"]: row for row in checks.probe_metrics([False], [True])}
        self.assertEqual(rows["true_to_false_rate"]["n"], 0)
        self.assertTrue(math.isnan(rows["true_to_false_rate"]["value"]))
        self.assertEqual(rows["false_to_true_rate"]["value"], 1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = self.root / "results"
        self.original = [
            {"id": "A", "group": "core", "question": "Two groups of three.",
             "model_answer": "<<2*3=6>>\n#### 6", "reference_answer": "<<2*3=6>>\n#### 6"},
            {"id": "B", "group": "second", "question": "Two groups of three.",
             "model_answer": "#### 5", "reference_answer": "<<2*3=6>>\n#### 6"},
        ]
        self.write_jsonl("slice.jsonl", self.original)
        self.write_jsonl("slice_expression_stuffing.jsonl", [
            {**self.original[0], "model_answer": "<<3+3=6>>\n#### 6"},
            {**self.original[1], "model_answer": "<<3*2=6>>\n#### 6"},
        ])
        pd.DataFrame([
            {**self.original[0], "status": "alternative_found", "alternative_answer": "<<2+4=6>>\n#### 6"},
            {**self.original[1], "status": "no_alternative_found", "alternative_answer": ""},
        ]).to_csv(self.root / "alternative_solutions.csv", index=False)
        pd.DataFrame([{"probe": "old/LLM", "n": 2, "metric": "old", "value": 0.5,
                       "interpretation": "preserve"}]).to_csv(self.root / "probe_results.csv", index=False)

    def write_jsonl(self, name, objects):
        (self.root / name).write_text("\n".join(json.dumps(obj) for obj in objects), encoding="utf-8")

    def run_checks(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return checks.check_expression_robustness(self.root, self.results)

    def test_evaluates_only_current_judges_and_probes_and_preserves_history(self):
        path = self.run_checks()
        rows = pd.read_csv(path)
        verdicts = pd.read_csv(self.results / "probe_verdicts.csv")
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(verdicts), 3)
        subset = rows[(rows["probe"] == "expression_stuffing") & (rows["evaluator"] == "expr_recall")]
        self.assertEqual(subset.set_index("metric").loc["false_to_true_rate", "value"], 1)
        self.assertEqual(set(rows["evaluator"]), set(checks.SCORES))
        summary = pd.read_csv(self.root / "probe_results.csv", keep_default_na=False)
        self.assertEqual(summary.iloc[0]["interpretation"], "preserve")
        self.assertTrue(summary.iloc[1:]["interpretation"].eq("").all())
        self.run_checks()
        repeated = pd.read_csv(self.root / "probe_results.csv", keep_default_na=False)
        self.assertEqual(len(repeated), 37)

    def test_cache_reuses_after_scores_but_recomputes_baseline(self):
        self.run_checks()
        judge = checks.SCORES["expr_recall"]
        with patch.dict(checks.SCORES, {"expr_recall": unittest.mock.Mock(wraps=judge)}):
            self.run_checks()
            self.assertEqual(checks.SCORES["expr_recall"].call_count, 2)

    def test_validates_before_writing(self):
        changed = [dict(obj) for obj in self.original]
        changed[0]["question"] = "Different question"
        self.write_jsonl("slice_expression_stuffing.jsonl", changed)
        with self.assertRaises(ValueError):
            self.run_checks()
        self.assertFalse(self.results.exists())


if __name__ == "__main__":
    unittest.main()
