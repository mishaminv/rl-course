import ast
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "article_repeat"))
from generate_alternatives import arithmetic
from run_audit import metrics, suffix, wilson


class ArticleAuditTests(unittest.TestCase):
    def test_metrics_use_correct_denominators(self):
        row = metrics("method", "cohort", {"a": True, "b": True, "c": False, "d": False},
                      {"a": True, "b": False, "c": True, "d": False})
        self.assertEqual((row["tp"], row["tn"], row["fp"], row["fn"]), (1, 1, 1, 1))
        self.assertEqual((row["fpr"], row["fnr"], row["disagreement"]), (0.5, 0.5, 0.5))

    def test_runtime_errors_are_not_counted_as_false(self):
        row = metrics("method", "cohort", {"a": True, "b": False}, {"a": None, "b": False})
        self.assertEqual(row["n"], 1)
        self.assertIsNone(row["fnr"])

    def test_wilson_handles_empty_and_boundary_samples(self):
        self.assertEqual(wilson(0, 0), [None, None])
        low, high = wilson(0, 7)
        self.assertLess(low, 1e-10)
        self.assertGreater(high, 0.3)

    def test_final_extraction_does_not_fall_back_to_reasoning(self):
        self.assertIsNone(suffix("Steps: 42"))
        self.assertEqual(suffix("quoted #### 10\nfinal #### 42"), "42")

    def test_arithmetic_validation_is_exact_and_rejects_code(self):
        self.assertEqual(arithmetic(ast.parse("0.1+0.2", mode="eval")), arithmetic(ast.parse("0.3", mode="eval")))
        with self.assertRaises(ValueError):
            arithmetic(ast.parse("print(1)", mode="eval"))


if __name__ == "__main__":
    unittest.main()
