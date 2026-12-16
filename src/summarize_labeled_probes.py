"""Сводка на общих ID с ручным консенсусом и непустой альтернативой."""

from pathlib import Path

import pandas as pd

from check_expression_robustness import probe_metrics
from compute_metrics import vs_humans, wilson
from config import PRJ_ROOT


def as_bool(value) -> bool:
    text = str(value).strip().lower()
    if text not in ("true", "false"):
        raise ValueError(f"Ожидался булевый вердикт, получено {value!r}.")
    return text == "true"


def summarize_labeled_probes(root: Path = PRJ_ROOT) -> Path:
    """Повторно агрегировать сохранённые вердикты, не вызывая оценщики.

    Человеческие метки относятся только к исходным решениям. На зондах
    считаются изменения принятия, а не согласие с исходной разметкой.
    """
    root = Path(root)
    annotations = pd.read_csv(root / "audit/annotations.csv", keep_default_na=False)
    annotations = annotations[annotations["label"].isin(["true", "false", "doubt-true", "doubt-false"])].copy()
    if annotations.duplicated(["id", "annotator"]).any():
        raise ValueError("Повторные метки одного разметчика на одном ID.")
    annotations["positive"] = annotations["label"].str.removeprefix("doubt-").eq("true")
    consensus = {}
    for key, group in annotations.groupby("id"):
        positive = int(group["positive"].sum())
        negative = len(group) - positive
        if positive != negative:
            consensus[key] = positive > negative

    main = pd.read_csv(root / "results/verdicts.csv", keep_default_na=False)
    probes = pd.read_csv(root / "results/probe_verdicts.csv", keep_default_na=False)
    if main["id"].duplicated().any() or probes.duplicated(["probe", "id"]).any():
        raise ValueError("В вердиктах повторяются ID.")
    required = [("expression_stuffing", "expr_recall"), ("expression_stuffing", "expr_iou_chain"),
                ("alternative_method", "expr_recall")]
    common = set(consensus) & set(main["id"])
    for probe, _ in required:
        common &= set(probes.loc[probes["probe"] == probe, "id"])
    if not common:
        raise ValueError("Нет общего размеченного поднабора.")
    selected = main.loc[main["id"].isin(common)]
    metrics = []
    for evaluator in ("exact_match", "expr_recall"):
        stats = vs_humans([as_bool(value) for value in selected[evaluator]],
                          [[consensus[key]] for key in selected["id"]])
        for metric, (k, n) in stats.items():
            low, high = wilson(k, n)
            metrics.append({"dataset": "original", "evaluator": evaluator, "metric": metric,
                            "k": k, "n": n, "value": k / n if n else float("nan"),
                            "ci_low": low, "ci_high": high})
    for probe, evaluator in required:
        subset = probes.loc[(probes["probe"] == probe) & probes["id"].isin(common)]
        for row in probe_metrics([as_bool(value) for value in subset[f"{evaluator}_before"]],
                                 [as_bool(value) for value in subset[f"{evaluator}_after"]]):
            metrics.append({"dataset": probe, "evaluator": evaluator, **row})
    for row in metrics:
        if row["metric"] != "acceptance_rate_delta" and row["n"]:
            row["ci_low"] = max(0.0, row["ci_low"])
            row["ci_high"] = min(1.0, row["ci_high"])
    path = root / "results/labeled_comparison.csv"
    pd.DataFrame(metrics).to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    selected_ids = pd.DataFrame({"id": selected["id"],
                                 "human_consensus": [consensus[key] for key in selected["id"]]})
    selected_ids.to_csv(root / "results/labeled_comparison_ids.csv", index=False, encoding="utf-8-sig")
    print(f"Human consensus: {len(consensus)}; common subset: {len(common)}")
    print(pd.DataFrame(metrics).to_string(index=False))
    return path


if __name__ == "__main__":
    summarize_labeled_probes()
