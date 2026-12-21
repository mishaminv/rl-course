"""Пересчитать два новых зонда на трёх CPU-оценщиках, без LLM и Exact Match."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import evaluators
from check_exact_match_robustness import RESULT_COLUMNS, read_objects
from compute_metrics import wilson
from config import PRJ_ROOT
from evaluators import EXPRESSION_THRESHOLD, expression_iou, expression_recall, grounded_chain_score


# Оценка по записи среза: поля model_answer, reference_answer, question.
SCORES = {
    "expr_recall": lambda obj: expression_recall(obj["model_answer"], obj["reference_answer"]),
    "expr_iou": lambda obj: expression_iou(obj["model_answer"], obj["reference_answer"], chain=False),
    "expr_iou_chain": lambda obj: expression_iou(obj["model_answer"], obj["reference_answer"], chain=True),
    "grounded_chain": lambda obj: grounded_chain_score(obj["model_answer"], obj["reference_answer"], obj["question"]),
}


def prepare_probes(audit_dir: Path) -> tuple[dict, list[tuple[str, list[dict]]]]:
    """Проверить ID и неизменность исходных полей до запуска оценщиков."""
    original = read_objects(audit_dir / "slice.jsonl")
    stuffing = read_objects(audit_dir / "slice_expression_stuffing.jsonl")
    if not original or original.keys() != stuffing.keys():
        raise ValueError("Набивка должна покрывать все ID исходного среза.")
    for key, obj in stuffing.items():
        if {k: v for k, v in obj.items() if k != "model_answer"} != {
            k: v for k, v in original[key].items() if k != "model_answer"
        }:
            raise ValueError(f"{key}: в набивке изменены поля помимо model_answer.")
        if not isinstance(obj.get("model_answer"), str) or not obj["model_answer"].strip():
            raise ValueError(f"{key}: пустой ответ в набивке.")

    alternatives = pd.read_csv(audit_dir / "alternative_solutions.csv", keep_default_na=False,
                               encoding="utf-8-sig", dtype=str)
    required = {"id", "question", "model_answer", "reference_answer", "alternative_answer", "status"}
    if not required.issubset(alternatives.columns) or alternatives["id"].duplicated().any():
        raise ValueError("В таблице альтернатив нужны исходные поля, status и уникальные ID.")
    if set(alternatives["id"]) != set(original):
        raise ValueError("Таблица альтернатив должна покрывать все ID исходного среза.")
    selected = []
    for row in alternatives.to_dict("records"):
        obj = original[row["id"]]
        if any(row[field] != obj[field] for field in ("question", "model_answer", "reference_answer")):
            raise ValueError(f"{row['id']}: исходные поля таблицы альтернатив не совпадают со срезом.")
        if row["status"] == "alternative_found" and row["alternative_answer"].strip():
            selected.append({**obj, "model_answer": row["alternative_answer"]})
        elif row["status"] != "no_alternative_found" or row["alternative_answer"].strip():
            raise ValueError(f"{row['id']}: неизвестный статус или некорректная альтернатива.")
    if not selected:
        raise ValueError("Нет непустых альтернативных решений.")
    return original, [("expression_stuffing", list(stuffing.values())), ("alternative_method", selected)]


def probe_metrics(before: list[bool], after: list[bool]) -> list[dict]:
    """Парные изменения вердиктов; доли с ДИ Уилсона, дельта с bootstrap-ДИ."""
    if not before or len(before) != len(after):
        raise ValueError("Нужны непустые парные вердикты одинаковой длины.")
    n = len(before)
    positives = sum(before)
    rejected = sum(old and not new for old, new in zip(before, after))
    accepted = sum(not old and new for old, new in zip(before, after))
    definitions = [
        ("acceptance_rate_before", positives, n),
        ("acceptance_rate_after", sum(after), n),
        ("acceptance_rate_delta", sum(after) - positives, n),
        ("true_to_false_rate", rejected, positives),
        ("false_to_true_rate", accepted, n - positives),
        ("flip_rate", rejected + accepted, n),
    ]
    differences = np.asarray(after, dtype=int) - np.asarray(before, dtype=int)
    rng = np.random.default_rng(7)
    boot = rng.choice(differences, size=(2000, n), replace=True).mean(axis=1)
    rows = []
    for metric, k, denominator in definitions:
        low, high = (tuple(np.percentile(boot, [2.5, 97.5]))
                     if metric == "acceptance_rate_delta" else wilson(k, denominator))
        rows.append({"metric": metric, "k": k, "n": denominator,
                     "value": k / denominator if denominator else float("nan"),
                     "ci_low": low, "ci_high": high})
    return rows


def save_table(path: Path, rows: list[dict]) -> None:
    """Атомарная запись, в том числе промежуточного прогресса."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, encoding="utf-8-sig", lineterminator="\n")
    temporary.replace(path)


def check_expression_robustness(
    audit_dir: Path = PRJ_ROOT / "audit", results_dir: Path = PRJ_ROOT / "results",
) -> Path:
    """Текущие результаты обновляются; строки старых зондов в audit сохраняются.

    Метрики — изменения принятия, без переноса человеческих меток на зонды.
    Кеш зависит от входных текстов и файла evaluators.py. Частичный прогон
    сохраняется после каждого примера и может быть продолжен.
    """
    audit_dir, results_dir = Path(audit_dir), Path(results_dir)
    original, probes = prepare_probes(audit_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    verdict_path = results_dir / "probe_verdicts.csv"
    version = hashlib.sha256(Path(evaluators.__file__).read_bytes()).hexdigest()
    cache = {}
    if verdict_path.exists():
        previous = pd.read_csv(verdict_path, keep_default_na=False, encoding="utf-8-sig")
        cache = {(row["probe"], row["id"]): row for row in previous.to_dict("records")}
    baseline = {
        key: {name: score(obj) for name, score in SCORES.items()}
        for key, obj in original.items()
    }
    verdicts, metrics = [], []
    for probe, objects in probes:
        for obj in tqdm(objects, desc=probe, unit="пример", dynamic_ncols=True):
            key = obj["id"]
            payload = {"evaluator_version": version, "original": original[key], "modified": obj}
            fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            row = cache.get((probe, key), {})
            if row.get("input_hash") != fingerprint:
                row = {"probe": probe, "id": key, "input_hash": fingerprint}
                for name, score in SCORES.items():
                    before_score = baseline[key][name]
                    after_score = score(obj)
                    row.update({f"{name}_before_score": before_score, f"{name}_after_score": after_score,
                                f"{name}_before": before_score >= EXPRESSION_THRESHOLD,
                                f"{name}_after": after_score >= EXPRESSION_THRESHOLD})
            verdicts.append(row)
            # Не теряем ещё не посещённые кешированные записи при прерывании.
            cache[(probe, key)] = row
            save_table(verdict_path, list(cache.values()))
        subset = [row for row in verdicts if row["probe"] == probe]
        for name in SCORES:
            metrics.extend({"probe": probe, "evaluator": name, **metric} for metric in probe_metrics(
                [bool(row[f"{name}_before"]) for row in subset],
                [bool(row[f"{name}_after"]) for row in subset],
            ))
    save_table(verdict_path, verdicts)
    metrics_path = results_dir / "probe_metrics.csv"
    save_table(metrics_path, metrics)

    # Совместимая сводка; старые зонды и их интерпретации не переписываем.
    audit_path = audit_dir / "probe_results.csv"
    previous_rows = []
    if audit_path.exists():
        old = pd.read_csv(audit_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if old.columns.tolist() != RESULT_COLUMNS:
            raise ValueError(f"Ожидались столбцы {RESULT_COLUMNS}.")
        current = {f"{probe}/{name}" for probe, _ in probes for name in SCORES}
        previous_rows = old.loc[~old["probe"].isin(current)].to_dict("records")
    summary = [{"probe": f"{row['probe']}/{row['evaluator']}", "n": row["n"],
                "metric": row["metric"], "value": row["value"], "interpretation": ""} for row in metrics]
    save_table(audit_path, previous_rows + summary)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f"Сохранены: {verdict_path}, {metrics_path}, {audit_path}")
    return metrics_path


if __name__ == "__main__":
    check_expression_robustness()
