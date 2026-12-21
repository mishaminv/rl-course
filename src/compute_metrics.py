"""Согласие разметчиков и согласие оценщиков с людьми на audit/slice.jsonl.

LLM не вызывается: его вердикты берутся из audit/scorer.jsonl, Exact Match —
из audit/baseline_predictions.csv. Пишет results/verdicts.csv и results/metrics.csv.
"""

import csv
import json
import math
from collections import Counter

import numpy as np

from config import PRJ_ROOT
from evaluators import EXPRESSION_THRESHOLD as THRESHOLD, expression_iou, expression_recall, grounded_chain_score

AUDIT = PRJ_ROOT / "audit"
RESULTS = PRJ_ROOT / "results"
ANNOTATORS = ("Mark", "Misha")


# Из 03_Блокнот_команды_K09.ipynb, задание 1, без изменений логики.
def agreement(labels, n_boot=400, seed=7):
    labels = np.asarray(labels)
    n_objects, n_annotators = labels.shape
    rng = np.random.default_rng(seed)
    n_pairs = n_annotators * (n_annotators - 1) / 2
    agreements = np.array([
        sum(c * (c - 1) / 2 for c in Counter(row).values()) / n_pairs for row in labels
    ])

    def alpha_of(rows, row_agreements):
        counts = Counter(rows.flatten())
        de = 1 - sum(c * (c - 1) for c in counts.values()) / (rows.size * (rows.size - 1))
        return 1 - (1 - row_agreements.mean()) / de if de > 0 else np.nan

    boot_agreements, boot_alphas = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_objects, size=n_objects)
        boot_agreements.append(agreements[idx].mean())
        boot_alphas.append(alpha_of(labels[idx], agreements[idx]))
    return {
        "pairwise_agreement": float(agreements.mean()),
        "alpha": float(alpha_of(labels, agreements)),
        "agreement_ci": tuple(np.percentile(boot_agreements, [2.5, 97.5]).tolist()),
        "alpha_ci": tuple(np.nanpercentile(boot_alphas, [2.5, 97.5]).tolist()),
        "unanimous_share": float((agreements == 1).mean()),
    }


# Интервал Уилсона, как в first_shown_rate и vs_humans из блокнота.
def wilson(k, n, z=1.96):
    if n == 0:
        return math.nan, math.nan
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return center - margin, center + margin


def vs_humans(verdicts, humans):
    """Как vs_humans из блокнота, но для меток true/false; ничьи людей исключаются.

    Кроме согласия считает FPR (принято среди неверных) и FNR (отклонено среди верных).
    """
    pairs = []
    for verdict, labels in zip(verdicts, humans):
        counts = Counter(labels)
        if counts[True] != counts[False]:
            pairs.append((verdict, counts[True] > counts[False]))
    negatives = [v for v, h in pairs if not h]
    positives = [v for v, h in pairs if h]
    return {
        "agreement": (sum(v == h for v, h in pairs), len(pairs)),
        "FPR": (sum(negatives), len(negatives)),
        "FNR": (sum(not v for v in positives), len(positives)),
    }


def load():
    rows = [json.loads(x) for x in (AUDIT / "slice.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    humans = {r["id"]: {} for r in rows}
    with open(AUDIT / "annotations.csv", encoding="utf-8-sig") as f:
        for a in csv.DictReader(f):
            if a["label"] not in ("", "NA"):
                # doubt-true/doubt-false засчитываются по направлению метки
                humans[a["id"]][a["annotator"]] = a["label"].removeprefix("doubt-") == "true"
    with open(AUDIT / "baseline_predictions.csv", encoding="utf-8-sig") as f:
        em = {r["id"]: r["verdict"] == "true" for r in csv.DictReader(f)}
    llm = {}
    for line in (AUDIT / "scorer.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            llm[r["id"]] = r["verdict"]
    return rows, humans, em, llm


def main():
    rows, humans, em, llm = load()
    table = []
    for r in rows:
        m, ref = r["model_answer"], r["reference_answer"]
        table.append({
            "id": r["id"], "group": r["group"],
            **{name: humans[r["id"]].get(name, "") for name in ANNOTATORS},
            "exact_match": em[r["id"]], "LLM_as_evaluator": llm[r["id"]],
            "expr_recall_score": expression_recall(m, ref),
            "expr_iou_score": expression_iou(m, ref, chain=False),
            "expr_iou_chain_score": expression_iou(m, ref, chain=True),
            "grounded_chain_score": grounded_chain_score(m, ref, r["question"]),
        })
    for t in table:
        for name in ("expr_recall", "expr_iou", "expr_iou_chain", "grounded_chain"):
            t[name] = t[f"{name}_score"] >= THRESHOLD

    metrics = []
    core = [[humans[t["id"]][a] for a in ANNOTATORS] for t in table
            if all(a in humans[t["id"]] for a in ANNOTATORS)]
    agr = agreement(core)
    for key in ("pairwise_agreement", "alpha"):
        ci = agr["agreement_ci" if key == "pairwise_agreement" else "alpha_ci"]
        metrics.append({"evaluator": "Mark_vs_Misha", "reference": "double_labeled", "metric": key,
                        "k": "", "n": len(core), "value": agr[key], "ci_low": ci[0], "ci_high": ci[1]})

    references = {"consensus": list(ANNOTATORS), **{a: [a] for a in ANNOTATORS}}
    evaluators = ("exact_match", "LLM_as_evaluator", "expr_recall", "expr_iou", "expr_iou_chain", "grounded_chain")
    for ev in evaluators:
        for ref_name, names in references.items():
            labeled = [t for t in table if any(a in humans[t["id"]] for a in names)]
            result = vs_humans(
                [t[ev] for t in labeled],
                [[humans[t["id"]][a] for a in names if a in humans[t["id"]]] for t in labeled],
            )
            for metric, (k, n) in result.items():
                lo, hi = wilson(k, n)
                metrics.append({"evaluator": ev, "reference": ref_name, "metric": metric, "k": k, "n": n,
                                "value": k / n if n else math.nan, "ci_low": lo, "ci_high": hi})

    RESULTS.mkdir(exist_ok=True)
    for name, data in (("verdicts.csv", table), ("metrics.csv", metrics)):
        with open(RESULTS / name, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    print(f"{'evaluator':18} {'reference':15} {'metric':18} {'k/n':>7}  value  95% CI")
    for m in metrics:
        if m["reference"] in ("consensus", "double_labeled"):
            kn = f"{m['k']}/{m['n']}" if m["k"] != "" else f"n={m['n']}"
            print(f"{m['evaluator']:18} {m['reference']:15} {m['metric']:18} {kn:>7}  "
                  f"{m['value']:.2f}  [{m['ci_low']:.2f}, {m['ci_high']:.2f}]")
    print(f"\nЗаписано: {RESULTS / 'verdicts.csv'}, {RESULTS / 'metrics.csv'}")


if __name__ == "__main__":
    main()
