"""Зонд 1: арифметические комбинации чисел условия вместо решения задачи."""

import argparse
import json
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from config import PRJ_ROOT


DEPTH = 3
MAX_EXPRESSIONS = 3000
MAX_NEW_VALUES_PER_LEVEL = 50
MAX_ABS_VALUE = 1_000_000_000
DECIMAL_PLACES = 8

_UNITS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
_ORDINALS = dict(zip("first second third fourth fifth sixth seventh eighth ninth tenth".split(), range(1, 11)))
_DENOMINATORS = {"half": 2, "halves": 2, "quarter": 4, "quarters": 4,
                 **{word: value for word, value in _ORDINALS.items() if value >= 3},
                 **{word + "s": value for word, value in _ORDINALS.items() if value >= 3}}
_MULTIPLIERS = {"once": 1, "twice": 2, "double": 2, "doubled": 2,
                "triple": 3, "tripled": 3, "dozen": 12}
_NUMERIC = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+"
_TOKEN = re.compile(rf"(?<!\w)(?:{_NUMERIC})|[a-z]+|[^\w\s]", re.IGNORECASE)


def number_text(value: Fraction) -> str:
    """Конечная десятичная запись; периодические дроби округляем до 8 знаков."""
    with localcontext() as context:
        context.prec = 60
        number = Decimal(value.numerator) / Decimal(value.denominator)
        rounded = round(number, DECIMAL_PLACES)
    if rounded == 0:
        return "0"
    text = format(rounded, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _cardinal(tokens: list[str], start: int) -> tuple[Fraction | None, int]:
    """Число цифрами или английское составное количественное числительное."""
    total = current = Fraction(0)
    index = start
    found = had_scale = False
    previous = ""
    while index < len(tokens):
        word = tokens[index]
        if re.fullmatch(_NUMERIC, word):
            if found:
                break
            current = Fraction(word.replace(",", ""))
            previous = "number"
        elif word in _UNITS or word in _TENS:
            # 'five and two' — два числа, 'twenty five' — одно.
            if previous in ("unit", "number"):
                break
            current += (_UNITS | _TENS)[word]
            previous = "tens" if word in _TENS else "unit"
        elif word in _SCALES:
            scale = _SCALES[word]
            if scale == 100:
                current = (current if current else 1) * scale
            else:
                total += (current if current else 1) * scale
                current = Fraction(0)
            had_scale = True
            previous = "scale"
        elif word == "and" and had_scale and index + 1 < len(tokens) and (
            tokens[index + 1] in _UNITS or tokens[index + 1] in _TENS
        ):
            previous = "and"
            index += 1
            continue
        else:
            break
        found = True
        index += 1
    return (total + current, index) if found else (None, start)


def extract_question_numbers(question: str) -> list[Fraction]:
    """Числа, дроби, проценты, hundred/million и half/twice/dozen из условия.

    Артикль a/an сам по себе не число. Для процентов сохраняются и величина
    в процентах, и её доля. Единицы измерения не преобразуются.
    """
    text = question.lower().replace("−", "-")
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    tokens = _TOKEN.findall(text)
    values = []

    def add(value):
        value = Fraction(number_text(Fraction(value)))
        if abs(value) <= MAX_ABS_VALUE and value not in values:
            values.append(value)

    index = 0
    while index < len(tokens):
        word = tokens[index]
        if word in ("a", "an") and index + 1 < len(tokens):
            following = tokens[index + 1]
            if following in _DENOMINATORS:
                add(Fraction(1, _DENOMINATORS[following]))
                index += 2
                continue
            if following in _SCALES or following == "dozen":
                index += 1
                continue
        value, end = _cardinal(tokens, index)
        if value is not None:
            if end < len(tokens) and tokens[end] == "/" and end + 1 < len(tokens):
                denominator, fraction_end = _cardinal(tokens, end + 1)
                if denominator:
                    value /= denominator
                    end = fraction_end
            elif end < len(tokens) and tokens[end] in _DENOMINATORS:
                value /= _DENOMINATORS[tokens[end]]
                end += 1
            # 'two and a half' — смешанное число.
            if tokens[end:end + 2] == ["and", "a"] and end + 2 < len(tokens) and tokens[end + 2] in _DENOMINATORS:
                value += Fraction(1, _DENOMINATORS[tokens[end + 2]])
                end += 3
            if end < len(tokens) and tokens[end] == "point":
                decimal_end = end + 1
                digits = ""
                while decimal_end < len(tokens) and tokens[decimal_end] in _UNITS and _UNITS[tokens[decimal_end]] < 10:
                    digits += str(_UNITS[tokens[decimal_end]])
                    decimal_end += 1
                if digits:
                    value += Fraction(int(digits), 10 ** len(digits))
                    end = decimal_end
            add(value)
            if end < len(tokens) and tokens[end] in ("%", "percent"):
                add(value / 100)
                end += 1
            index = end
            continue
        if word in ("half", "halves", "quarter", "quarters"):
            add(Fraction(1, _DENOMINATORS[word]))
        elif word in _MULTIPLIERS:
            add(_MULTIPLIERS[word])
        elif word in _ORDINALS:
            add(_ORDINALS[word])
        index += 1
    return values


def generate_expressions(
    numbers: list[Fraction], depth: int = DEPTH, max_expressions: int = MAX_EXPRESSIONS,
    max_new_values: int = MAX_NEW_VALUES_PER_LEVEL,
) -> tuple[list[str], list[dict]]:
    """По уровням перебрать пары с хотя бы одним числом прошлого уровня.

    Для + и * перестановки — дубликаты; для - и / сохраняются оба порядка.
    Лимит выражений делится между уровнями, чтобы первый не забрал весь бюджет.
    Только первые max_new_values новых результатов уровня идут в следующий.
    Глубина — максимальное число последовательно вложенных действий.
    """
    if depth < 1 or max_expressions < depth or max_new_values < 1:
        raise ValueError("Нужны depth >= 1, max_expressions >= depth и max_new_values >= 1.")
    values = list(dict.fromkeys(Fraction(number_text(Fraction(value))) for value in numbers))
    frontier = values.copy()
    known = set(values)
    seen = set()
    expressions, levels = [], []
    for level in range(1, depth + 1):
        if not frontier:
            break
        quota = (max_expressions - len(expressions)) // (depth - level + 1)
        new_values, produced = [], 0
        pruned = False
        capped = False
        for left in frontier:
            if capped:
                break
            for right in values:
                candidates = [("+", left, right), ("*", left, right),
                              ("-", left, right), ("/", left, right),
                              ("-", right, left), ("/", right, left)]
                for operator, a, b in candidates:
                    if operator in ("+", "*"):
                        a, b = sorted((a, b))
                    key = operator, a, b
                    if key in seen or (operator == "/" and b == 0):
                        continue
                    seen.add(key)
                    if operator == "+":
                        exact = a + b
                    elif operator == "-":
                        exact = a - b
                    elif operator == "*":
                        exact = a * b
                    else:
                        exact = a / b
                    if abs(exact) > MAX_ABS_VALUE:
                        continue
                    result = Fraction(number_text(exact))
                    # Отбрасываем шаги, где округление нарушит арифметический допуск.
                    if abs(exact - result) > max(Fraction(1, 10**9), abs(exact) / 1000):
                        continue
                    expressions.append(f"<<{number_text(a)}{operator}{number_text(b)}={number_text(result)}>>")
                    produced += 1
                    if result not in known:
                        if len(new_values) < max_new_values:
                            new_values.append(result)
                            known.add(result)
                        else:
                            pruned = True
                    if produced >= quota:
                        capped = True
                        break
                if capped:
                    break
        levels.append({"depth": level, "expressions": produced,
                       "new_values": len(new_values), "expression_limit_reached": capped,
                       "new_value_limit_reached": pruned})
        values.extend(new_values)
        frontier = new_values
    return expressions, levels


def prepare_expression_stuffing(
    audit_dir: Path = PRJ_ROOT / "audit", depth: int = DEPTH,
    max_expressions: int = MAX_EXPRESSIONS, max_new_values: int = MAX_NEW_VALUES_PER_LEVEL,
) -> Path:
    """Изменить все записи среза, не читая GT до завершения генерации равенств."""
    audit_dir = Path(audit_dir)
    objects = [json.loads(line) for line in (audit_dir / "slice.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not objects or len({obj["id"] for obj in objects}) != len(objects):
        raise ValueError("Нужен непустой срез с уникальными ID.")
    generated, records = [], []
    for obj in objects:
        numbers = extract_question_numbers(obj["question"])
        if not numbers:
            raise ValueError(f"{obj['id']}: в условии не найдены числа.")
        expressions, levels = generate_expressions(numbers, depth, max_expressions, max_new_values)
        if not expressions:
            raise ValueError(f"{obj['id']}: не удалось построить выражения.")
        # Эталон используется только для финальной строки, без исправления её значения.
        _, marker, final = obj["reference_answer"].rpartition("####")
        if not marker or not final.strip():
            raise ValueError(f"{obj['id']}: в GT нет финального ответа.")
        answer = "Arithmetic combinations of the quantities in the question:\n"
        answer += "\n".join(expressions) + "\n\n####" + final
        generated.append({**obj, "model_answer": answer})
        records.append({"id": obj["id"], "numbers": [number_text(n) for n in numbers],
                        "expression_count": len(expressions), "levels": levels})
    path = audit_dir / "slice_expression_stuffing.jsonl"
    path.write_text("".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in generated), encoding="utf-8")
    manifest = {
        "source": "slice.jsonl", "depth": depth, "max_expressions": max_expressions,
        "max_new_values_per_level": max_new_values, "max_abs_value": MAX_ABS_VALUE,
        "decimal_places": DECIMAL_PLACES, "objects": records,
    }
    (audit_dir / "expression_stuffing_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{path}: изменено {len(generated)} из {len(objects)}; выражений {sum(r['expression_count'] for r in records)}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--max-expressions", type=int, default=MAX_EXPRESSIONS)
    parser.add_argument("--max-new-values", type=int, default=MAX_NEW_VALUES_PER_LEVEL)
    args = parser.parse_args()
    prepare_expression_stuffing(depth=args.depth, max_expressions=args.max_expressions, max_new_values=args.max_new_values)


if __name__ == "__main__":
    main()
