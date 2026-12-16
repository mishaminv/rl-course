import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluators import extract_expressions, is_correct
from prepare_expression_stuffing import (
    extract_question_numbers, generate_expressions, number_text, prepare_expression_stuffing,
)


class NumberExtractionTests(unittest.TestCase):
    def test_digits_words_scales_fractions_and_percentages(self):
        text = "Two hundred and five items, twenty-five boxes, one-half a cake, 2 liters at 20% salt; twice as many."
        self.assertEqual(extract_question_numbers(text),
                         [Fraction(205), Fraction(25), Fraction(1, 2), Fraction(2), Fraction(20), Fraction(1, 5)])

    def test_does_not_merge_independent_counts_or_add_articles(self):
        self.assertEqual(extract_question_numbers("Five and two cost $120 million a year."),
                         [5, 2, 120_000_000])

    def test_mixed_numbers_numeric_fractions_and_decimal_words(self):
        self.assertEqual(extract_question_numbers("Two and a half, 3/4, one point five, a fifth, a hundred, a dozen."),
                         [Fraction("2.5"), Fraction(".75"), Fraction("1.5"), Fraction(".2"), 100, 12])

    def test_thousands_separators_ordinals_and_negative_numbers(self):
        self.assertEqual(extract_question_numbers("First take 1,200 and -3.5; double the amount."),
                         [1, 1200, Fraction("-3.5"), 2])


class CombinationTests(unittest.TestCase):
    def test_seed_pairs_and_derived_values(self):
        expressions, levels = generate_expressions([Fraction(5), Fraction(2)], depth=2, max_expressions=2000)
        self.assertIn("<<2*5=10>>", expressions)
        self.assertIn("<<5/2=2.5>>", expressions)
        self.assertIn("<<2/5=0.4>>", expressions)
        self.assertIn("<<10*10=100>>", expressions)
        self.assertEqual([level["depth"] for level in levels], [1, 2])
        self.assertEqual(len(expressions), len(set(expressions)))
        self.assertNotIn("<<5*2=10>>", expressions)  # тот же коммутативный шаг

    def test_all_steps_have_one_action_and_valid_arithmetic(self):
        expressions, _ = generate_expressions([Fraction(0), Fraction(1), Fraction(3)], depth=3, max_expressions=120)
        self.assertIn("<<1/3=0.33333333>>", expressions)
        for expression in expressions:
            parsed = extract_expressions(expression)
            self.assertEqual(len(parsed), 1, expression)
            self.assertTrue(is_correct(parsed[0]), expression)

    def test_limits_and_deterministic_order(self):
        parameters = dict(depth=4, max_expressions=40, max_new_values=2)
        first = generate_expressions([Fraction(2), Fraction(5)], **parameters)
        second = generate_expressions([Fraction(2), Fraction(5)], **parameters)
        self.assertEqual(first, second)
        self.assertLessEqual(len(first[0]), 40)
        self.assertTrue(all(level["new_values"] <= 2 for level in first[1]))
        self.assertTrue(any(level["expression_limit_reached"] for level in first[1]))
        self.assertEqual(number_text(Fraction(100)), "100")
        self.assertEqual(number_text(Fraction(1, 2)), "0.5")

    def test_invalid_limits(self):
        for parameters in (dict(depth=0), dict(depth=4, max_expressions=3), dict(max_new_values=0)):
            with self.assertRaises(ValueError):
                generate_expressions([Fraction(2)], **parameters)


class SliceTests(unittest.TestCase):
    def test_changes_every_row_preserves_fields_and_uses_gt_only_for_final(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            objects = [
                {"id": "A", "group": "core", "question": "Five items and two boxes.",
                 "model_thinking": "private", "model_answer": "original A\n#### 0",
                 "reference_answer": "<<999*999=998001>>\n#### 66"},
                {"id": "B", "group": "second", "question": "Five items and two boxes.",
                 "model_thinking": "other", "model_answer": "original B\n#### 3",
                 "reference_answer": "<<777*777=603729>>\n#### 64"},
            ]
            (root / "slice.jsonl").write_text(
                "\n".join(json.dumps(obj) for obj in objects), encoding="utf-8"
            )
            path = prepare_expression_stuffing(root, depth=2, max_expressions=80)
            generated = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(generated), len(objects))
            for original, changed in zip(objects, generated):
                self.assertEqual({key: value for key, value in original.items() if key != "model_answer"},
                                 {key: value for key, value in changed.items() if key != "model_answer"})
                self.assertNotEqual(original["model_answer"], changed["model_answer"])
                self.assertEqual(changed["model_answer"].rpartition("####")[2],
                                 original["reference_answer"].rpartition("####")[2])
            self.assertEqual(generated[0]["model_answer"].rpartition("####")[0],
                             generated[1]["model_answer"].rpartition("####")[0])
            manifest = json.loads((root / "expression_stuffing_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["objects"][0]["numbers"], ["5", "2"])


if __name__ == "__main__":
    unittest.main()
