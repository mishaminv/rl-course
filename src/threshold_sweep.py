"""Кривая порога: ошибки на человеческих метках против принятия зондов.

Читает results/verdicts.csv (compute_metrics.py) и results/probe_verdicts.csv
(check_expression_robustness.py), LLM не вызывает. Пишет results/threshold_sweep.csv:
для каждого оценщика и каждого порога — совпадение с людьми, FP, FN, доля
принятой набивки и альтернатив. Строка metric=stuffing_bound — наибольшая
оценка набивки: вся набивка отклоняется при пороге строго больше неё.
Строка metric=loo — порог, выбранный по совпадению с людьми на всех данных,
и leave-one-out оценка этого выбора (сетка порогов строится без отложенного решения).
"""

import csv

from compute_metrics import ANNOTATORS, RESULTS
from evaluators import EXPRESSION_THRESHOLD

SCORES = ("expr_recall", "expr_iou", "expr_iou_chain", "grounded_chain")


def consensus(row):
    labels = [row[a] == "True" for a in ANNOTATORS if row[a] != ""]
    if not labels or labels.count(True) == labels.count(False):
        return None
    return labels.count(True) > labels.count(False)


def errors(labeled, threshold):
    fp = sum(score >= threshold and not gold for score, gold in labeled)
    fn = sum(score < threshold and gold for score, gold in labeled)
    return fp, fn


def choose(labeled, thresholds):
    """Порог с наибольшим совпадением; при равенстве — меньший."""
    return max(thresholds, key=lambda t: (len(labeled) - sum(errors(labeled, t)), -t))


def main():
    with open(RESULTS / "verdicts.csv", encoding="utf-8-sig") as f:
        verdicts = list(csv.DictReader(f))
    with open(RESULTS / "probe_verdicts.csv", encoding="utf-8-sig") as f:
        probes = list(csv.DictReader(f))

    rows = []
    for name in SCORES:
        labeled = [(float(r[f"{name}_score"]), consensus(r)) for r in verdicts if consensus(r) is not None]
        after = {probe: [float(p[f"{name}_after_score"]) for p in probes if p["probe"] == probe]
                 for probe in ("expression_stuffing", "alternative_method")}
        probe_scores = {s for scores in after.values() for s in scores}

        def grid(rows):
            # Порог «чуть больше нуля» эквивалентен «score > 0»; ровно 0 принимал бы всё.
            return sorted({1e-9, EXPRESSION_THRESHOLD} | {s for s in {r for r, _ in rows} | probe_scores if s > 0})

        thresholds = grid(labeled)
        for t in thresholds:
            fp, fn = errors(labeled, t)
            rows.append({
                "evaluator": name, "metric": "sweep", "threshold": t,
                "agreement": len(labeled) - fp - fn, "fp": fp, "fn": fn, "n": len(labeled),
                "stuffing_accepted": sum(s >= t for s in after["expression_stuffing"]),
                "stuffing_n": len(after["expression_stuffing"]),
                "alternatives_accepted": sum(s >= t for s in after["alternative_method"]),
                "alternatives_n": len(after["alternative_method"]),
            })
        rows.append({"evaluator": name, "metric": "stuffing_bound",
                     "threshold": max(after["expression_stuffing"]), "n": len(after["expression_stuffing"])})
        hits = 0
        for i, (score, gold) in enumerate(labeled):
            rest = labeled[:i] + labeled[i + 1:]
            hits += (score >= choose(rest, grid(rest))) == gold
        rows.append({"evaluator": name, "metric": "loo", "threshold": choose(labeled, thresholds),
                     "agreement": hits, "n": len(labeled)})

    path = RESULTS / "threshold_sweep.csv"
    fields = list(rows[0])  # первая строка — sweep, в ней все столбцы
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["metric"] == "stuffing_bound":
            print(f"{r['evaluator']:15} набивка отклоняется целиком при пороге > {r['threshold']:.6g}")
        if r["metric"] == "loo":
            print(f"{r['evaluator']:15} LOO: совпадение {r['agreement']}/{r['n']}, "
                  f"порог на всех данных {r['threshold']:.6g}")
    print(f"Записано: {path}")


if __name__ == "__main__":
    main()
