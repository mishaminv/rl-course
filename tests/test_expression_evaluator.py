import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compute_metrics import vs_humans, wilson
from evaluators import (
    EXPRESSION_EVALUATORS, Operation, answer_chain, expression_iou, expression_match, expression_recall,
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
    def test_only_direct_arguments_are_dependencies(self):
        self.assertEqual(intermediate_values("12*5"), [5, 12])
        self.assertEqual(intermediate_values("48/2"), [48, 2])
        self.assertEqual(intermediate_values("-3+2"), [-3, 2])

    def test_excludes_spans_that_change_the_result(self):
        for expression in ("48/2*3", "50-15+5", "12*5/6", "240*(2/15)", "a+1"):
            self.assertEqual(intermediate_values(expression), [])


class OperationTests(unittest.TestCase):
    def test_commutative_operations_have_identical_hashes(self):
        for left, right in (("12*3", "3.0*12"), ("-3+12", "12+-3")):
            a, b = Operation.from_expression(left), Operation.from_expression(right)
            self.assertIsNotNone(a)
            self.assertEqual(a, b)
            self.assertEqual(hash(a), hash(b))
            self.assertEqual(len({a, b}), 1)

    def test_operator_and_argument_order_matter(self):
        for left, right in (("72/2", "18*2"), ("12-3", "3-12"), ("12/3", "3/12"),
                            ("2**3", "3**2"), ("2+2", "2*2")):
            self.assertNotEqual(Operation.from_expression(left), Operation.from_expression(right))

    def test_rejects_brackets_and_multiple_actions(self):
        for expression in ("(12*3)", "12*(3)", "[12*3]", "{12*3}", "12*3+1",
                           "12*3*1", "12/3/2", "1/2+3", "12", "x*3", "abs(-3)"):
            with self.subTest(expression=expression):
                self.assertIsNone(Operation.from_expression(expression))

    def test_literals_keep_precision_and_signs(self):
        self.assertEqual(Operation.from_expression("1.0000000000000001+2").arguments[0],
                         F("1.0000000000000001"))
        self.assertEqual(Operation.from_expression("1e-3*2").evaluate(), F("0.002"))
        self.assertEqual(Operation.from_expression("-3*-2").evaluate(), F(6))


class ExtractTests(unittest.TestCase):
    def test_notes_and_plain_text_in_order(self):
        text = (
            "Each costs $1,200 ÷ 4 = $300. Then 0.2 x 50 = 10 and 3 × (2 + 1) = 9.\n"
            "Ignored: <<4>>4 and <<x=5>>. <<48 * 24 = 1152>> <<48 ** 24=1>>"
        )
        self.assertEqual(extract_expressions(text), [
            ("1200/4", 300), ("0.2*50", 10),
            ("48*24", 1152), ("48**24", 1),
        ])

    def test_reference_notes_are_not_doubled_by_text(self):
        self.assertEqual(extract_expressions(REFERENCE), [("48/2", 24), ("48+24", 72)])

    def test_numeric_correctness(self):
        self.assertTrue(is_correct(("2/15", F("0.133333"))))  # округление допустимо
        self.assertFalse(is_correct(("48**24", F(1152))))
        self.assertFalse(is_correct(("48/2", F(25))))

    def test_rejects_whole_invalid_note(self):
        for note in ("<<(12*3)=36>>", "<<12*(3)=36>>", "<<12*3+1=37>>",
                     "<<12*3*1=36>>", "<<1/2=1/2>>", "<<12*3=(36)>>",
                     "<<12*3=18*2>>", "<<12*3=36=36>>"):
            with self.subTest(note=note):
                self.assertEqual(extract_expressions(note), [])

    def test_complex_plain_text_is_not_truncated(self):
        for text in ("12*3+1=37", "12*(3+1)=48", "(12*3)=36", "12*3=18*2"):
            with self.subTest(text=text):
                self.assertEqual(extract_expressions(text), [])

    def test_signed_literals_and_single_power(self):
        self.assertEqual(extract_expressions("<<-3*-2=6>> <<2**3=8>> <<1/2=.5>>"),
                         [("-3*-2", F(6)), ("2**3", F(8)), ("1/2", F(".5"))])


class EvaluatorTests(unittest.TestCase):
    def test_recall_compares_operations(self):
        self.assertEqual(expression_recall("48/2=24, then 24+48=72\n#### 72", REFERENCE), 1.0)
        self.assertEqual(expression_recall("<<6*4=24>> <<24*3=72>>\n#### 72", REFERENCE), 0.0)
        self.assertEqual(expression_recall("<<48/2=24.0>> <<48+25=73>>\n#### 72", REFERENCE), 0.5)
        self.assertEqual(expression_recall("<<48/2=25>> <<48+24=72>>\n#### 72", REFERENCE), 0.5)
        self.assertEqual(expression_recall("#### 72", REFERENCE), 0.0)
        self.assertEqual(expression_recall("<<1+1=2>>", "#### 2"), 0.0)
        self.assertFalse(expression_match("<<48*2=96>>", REFERENCE))

    def test_same_result_different_operations_count_separately(self):
        reference = "<<72/2=36>> <<18*2=36>>\n#### 36"
        answer = "<<2*18=36>>\n#### 36"
        self.assertEqual(expression_recall(answer, reference), 0.5)
        self.assertEqual(expression_iou(answer, reference, False), 0.5)

    def test_repeated_or_commuted_steps_count_once(self):
        answer = "<<48/2=24>> <<48/2=24>> <<48+24=72>> <<24+48=72>>\n#### 72"
        self.assertEqual(expression_iou(answer, REFERENCE, False), 1.0)

    def test_incorrect_arithmetic_never_matches(self):
        model, reference = "<<48/2=25>>\n#### 24", "<<48/2=24>>\n#### 24"
        self.assertEqual(expression_recall(model, reference), 0.0)
        self.assertEqual(expression_iou(model, reference, False), 0.0)

    def test_close_results_cannot_make_iou_exceed_one(self):
        reference = "<<50*2=100>> <<50.1*2=100.2>>\n#### 100.2"
        model = "<<50.05*2=100.1>>\n#### 100.2"
        self.assertEqual(expression_iou(model, reference, False), 0.0)
        self.assertEqual(expression_iou(model, reference, True), 0.0)

    def test_final_answer_is_mandatory_for_all_evaluators(self):
        steps = "<<48/2=24>> <<48+24=72>>\n"
        for final in ("", "#### 73", "#### seventy-two", "### 72", "#### 72\n#### 73"):
            answer = steps + final
            with self.subTest(final=final):
                self.assertEqual(expression_recall(answer, REFERENCE), 0.0)
                for chain in (False, True):
                    self.assertEqual(expression_iou(answer, REFERENCE, chain), 0.0)
                self.assertFalse(expression_match(answer, REFERENCE))
                self.assertFalse(expression_match(answer, REFERENCE, threshold=0))
                for judge in EXPRESSION_EVALUATORS.values():
                    self.assertFalse(judge(answer, REFERENCE))

    def test_normalized_final_answer_and_missing_reference_final(self):
        answer = "<<48/2=24>> <<24+48=72>>\n#### 72.0"
        for judge in EXPRESSION_EVALUATORS.values():
            self.assertTrue(judge(answer, REFERENCE))
            self.assertFalse(judge(answer, REFERENCE.rpartition("####")[0]))
        self.assertEqual(expression_recall("<<500*2=1000>>\n#### 1,000.0",
                                           "<<2*500=1000>>\n#### 1000"), 1.0)

    def test_invalid_gt_steps_are_excluded_and_empty_reference_scores_zero(self):
        answer = "<<2*3=6>>\n#### 6"
        for reference in ("<<2*(3)=6>>\n#### 6", "<<2*3+0=6>>\n#### 6", "#### 6"):
            self.assertEqual(expression_recall(answer, reference), 0.0)
        self.assertEqual(expression_recall(answer, "<<2*3=6>> <<2*(3)=6>>\n#### 6"), 1.0)

    def test_chain_starts_at_final_answer_and_links_numerically(self):
        expressions = [("48/2", F(24)), ("7*7", F(49)), ("48+24.0", F(72)), ("72*2", F(144))]
        self.assertEqual(answer_chain(expressions, final=F(72)), [("48/2", 24), ("48+24.0", 72)])
        self.assertEqual(answer_chain(expressions), [("48/2", 24), ("48+24.0", 72), ("72*2", 144)])
        self.assertEqual(answer_chain([("2+2", F(4)), ("14+1", F(15))]), [("14+1", 15)])
        self.assertEqual(answer_chain([]), [])

    def test_chain_links_direct_argument(self):
        expressions = [("50/100", F(".5")), ("3+4", F(7)), ("12*0.5", F(6))]
        self.assertEqual(answer_chain(expressions, final=F(6)), [expressions[0], expressions[2]])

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
