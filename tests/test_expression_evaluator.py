import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compute_metrics import vs_humans, wilson
from evaluators import (
    answer_chain, expression_iou, expression_match, expression_recall,
    extract_expressions, intermediate_values, is_correct, safe_eval,
)

REFERENCE = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 72"
)
F = Fraction


class SafeEvalTests(unittest.TestCase):
    def test_arithmetic_is_exact(self):
        self.assertEqual(safe_eval("48*24"), 1152)
        self.assertEqual(safe_eval("48**24"), F(48) ** 24)
        self.assertEqual(safe_eval("12*5/6"), 10)
        self.assertEqual(safe_eval("0.2*50"), 10)
        self.assertEqual(safe_eval("-(3-5)"), 2)

    def test_rejects_code_and_huge_powers(self):
        for bad in ("__import__('os')", "a+1", "2**1000", "1/0", "2**0.5", "[1]", ""):
            with self.subTest(bad=bad):
                self.assertIsNone(safe_eval(bad))


class IntermediateValuesTests(unittest.TestCase):
    def test_includes_sub_chains_that_can_be_bracketed(self):
        self.assertEqual(sorted(set(intermediate_values("12*5/6"))), [F(5, 6), 5, 6, 12, 60])
        self.assertIn(F(2, 15), intermediate_values("240*(2/15)"))

    def test_excludes_spans_that_change_the_result(self):
        self.assertNotIn(6, intermediate_values("48/2*3"))  # 48/(2*3) — другое выражение
        self.assertNotIn(20, intermediate_values("50-15+5"))
        self.assertNotIn(10, intermediate_values("12*5/6"))  # всё выражение — результат, не операнд
        self.assertEqual(intermediate_values("a+1"), [])


class ExtractTests(unittest.TestCase):
    def test_notes_and_plain_text_in_order(self):
        text = (
            "Each costs $1,200 ÷ 4 = $300. Then 0.2 x 50 = 10 and 3 × (2 + 1) = 9.\n"
            "Ignored: <<4>>4 and <<x=5>>. <<48 * 24 = 1152>> <<48 ** 24=1>>"
        )
        self.assertEqual(extract_expressions(text), [
            ("1200/4", 300), ("0.2*50", 10), ("3*(2+1)", 9),
            ("48*24", 1152), ("48**24", 1),
        ])

    def test_reference_notes_are_not_doubled_by_text(self):
        self.assertEqual(extract_expressions(REFERENCE), [("48/2", 24), ("48+24", 72)])

    def test_numeric_correctness(self):
        self.assertTrue(is_correct(("2/15", F("0.133333"))))  # округление допустимо
        self.assertFalse(is_correct(("48**24", F(1152))))
        self.assertFalse(is_correct(("48/2", F(25))))


class EvaluatorTests(unittest.TestCase):
    def test_recall_compares_values(self):
        self.assertEqual(expression_recall("2 * 24 / 2 = 24, then 24 + 48 = 72\n#### 72", REFERENCE), 1.0)
        self.assertEqual(expression_recall("<<48/2=24.0>> <<48+25=73>>\n#### 73", REFERENCE), 0.5)
        self.assertEqual(expression_recall("<<48/2=25>> <<48+24=72>>", REFERENCE), 0.5)  # 48/2=25 неверно
        self.assertEqual(expression_recall("#### 72", REFERENCE), 0.0)
        self.assertEqual(expression_recall("<<1+1=2>>", "#### 2"), 0.0)
        self.assertFalse(expression_match("<<48*2=96>>", REFERENCE))

    def test_chain_starts_at_final_answer_and_links_numerically(self):
        expressions = [("48/2", F(24)), ("7*7", F(49)), ("48+24.0", F(72)), ("72*2", F(144))]
        self.assertEqual(answer_chain(expressions, final=F(72)), [("48/2", 24), ("48+24.0", 72)])
        self.assertEqual(answer_chain(expressions), [("48/2", 24), ("48+24.0", 72), ("72*2", 144)])
        self.assertEqual(answer_chain([("2+2", F(4)), ("14+1", F(15))]), [("14+1", 15)])
        self.assertEqual(answer_chain([]), [])

    def test_chain_links_fraction_used_inside_expression(self):
        expressions = [("50/60", F(5, 6)), ("3+4", F(7)), ("12*5/6", F(10))]
        self.assertEqual(answer_chain(expressions, final=F(10)), [expressions[0], expressions[2]])

    def test_chain_iou_ignores_padding_but_counts_wrong_steps(self):
        padded = "<<3+4=7>> <<3*3=9>> <<48/2=24>> <<48+24=72>>\n#### 72"
        self.assertEqual(expression_iou(padded, REFERENCE, chain=False), 0.5)
        self.assertEqual(expression_iou(padded, REFERENCE, chain=True), 1.0)
        wrong = "<<48/2=25>> <<48+25=72>>\n#### 72"  # ответ «верный», шаги нет
        self.assertEqual(expression_iou(wrong, REFERENCE), 0.0)
        self.assertEqual(expression_iou("#### 72", "#### 72"), 0.0)


class MetricsTests(unittest.TestCase):
    def test_vs_humans_excludes_ties_and_counts_errors(self):
        result = vs_humans(
            [True, True, False, True],
            [[True, True], [False], [True], [True, False]],
        )
        self.assertEqual(result, {"agreement": (1, 3), "FPR": (1, 1), "FNR": (1, 2)})

    def test_wilson(self):
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)


if __name__ == "__main__":
    unittest.main()
