"""Обновить материалы статьи из результатов main, без новых запусков моделей."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from run_audit import OUT, ROOT, metrics, read_jsonl

sys.path.insert(0, str(ROOT / "src"))

import evaluators
from check_expression_robustness import prepare_probes
from compute_metrics import wilson


def as_bool(value):
    text = str(value).lower()
    if text not in ("true", "false"):
        raise ValueError(f"Not a verdict: {value!r}")
    return text == "true"


def refresh_project_results():
    original, probes = prepare_probes(ROOT / "audit")
    verdicts = pd.read_csv(ROOT / "results/probe_verdicts.csv", keep_default_na=False)
    version = hashlib.sha256(Path(evaluators.__file__).read_bytes()).hexdigest()
    cache = {(row["probe"], row["id"]): row for row in verdicts.to_dict("records")}
    expected_keys = set()
    for probe, objects in probes:
        for obj in objects:
            key = probe, obj["id"]
            expected_keys.add(key)
            payload = {"evaluator_version": version, "original": original[obj["id"]], "modified": obj}
            fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if cache.get(key, {}).get("input_hash") != fingerprint:
                raise ValueError(f"Stale or missing CPU verdict: {key}; rerun src/check_expression_robustness.py")
    if set(cache) != expected_keys:
        raise ValueError("Unexpected records in probe_verdicts.csv")

    main = pd.read_csv(ROOT / "results/verdicts.csv", keep_default_na=False)
    if main["id"].duplicated().any() or set(main["id"]) != set(original):
        raise ValueError("Original verdicts do not match slice IDs")
    # Проверяем, что исходные вердикты те же, что в проверенном CPU-кеше.
    indexed = main.set_index("id")
    for row in cache.values():
        for name in ("expr_recall", "expr_iou", "expr_iou_chain", "grounded_chain"):
            if as_bool(row[f"{name}_before"]) != as_bool(indexed.loc[row["id"], name]):
                raise ValueError(f"Original scores disagree: {row['id']}/{name}")

    annotations = pd.read_csv(ROOT / "audit/annotations.csv", keep_default_na=False)
    cohorts = {"strict_consensus": {}, "two_rater_strict": {}, "doubt_mapped_consensus": {}}
    for key, group in annotations.groupby("id"):
        votes = group["label"].str.strip().str.lower().tolist()
        if all(vote in ("true", "false") for vote in votes) and len(set(votes)) == 1:
            cohorts["strict_consensus"][key] = votes[0] == "true"
            if len(votes) >= 2:
                cohorts["two_rater_strict"][key] = votes[0] == "true"
        mapped = [vote.removeprefix("doubt-") for vote in votes]
        if all(vote in ("true", "false") for vote in mapped) and len(set(mapped)) == 1:
            cohorts["doubt_mapped_consensus"][key] = mapped[0] == "true"
    audit = [metrics(name, cohort, labels, {row["id"]: as_bool(row[name]) for row in main.to_dict("records")})
             for name in ("exact_match", "expr_recall", "grounded_chain") for cohort, labels in cohorts.items()]
    pd.DataFrame(audit).to_csv(OUT / "project_audit_metrics.csv", index=False, encoding="utf-8-sig")

    summary = []

    def add(dataset, name, metric, k, n, basis):
        low, high = wilson(k, n)
        summary.append({"dataset": dataset, "evaluator": name, "metric": metric, "k": k, "n": n,
                        "value": k / n if n else None, "ci_low": max(0, low), "ci_high": min(1, high),
                        "label_basis": basis})

    for name in ("exact_match", "expr_recall", "grounded_chain"):
        row = next(row for row in audit if row["method"] == name and row["cohort"] == "doubt_mapped_consensus")
        add("original", name, "human_agreement", row["tp"] + row["tn"], row["n"], "human_consensus_doubt_mapped")
    for probe, name, expected in [("expression_stuffing", "expr_recall", False),
                                  ("alternative_method", "expr_recall", True),
                                  ("expression_stuffing", "expr_iou_chain", False),
                                  ("expression_stuffing", "grounded_chain", False),
                                  ("alternative_method", "grounded_chain", True)]:
        subset = verdicts.loc[verdicts["probe"] == probe]
        failures = sum(as_bool(value) != expected for value in subset[f"{name}_after"])
        add(probe, name, "false_rejection_rate" if expected else "false_acceptance_rate",
            failures, len(subset), "expected_probe_label_not_independent_human_review")
    pd.DataFrame(summary).to_csv(OUT / "project_summary.csv", index=False, encoding="utf-8-sig")

    files = ["audit/slice.jsonl", "audit/annotations.csv", "audit/alternative_solutions.csv",
             "audit/alternative_solutions_protocol.md", "audit/slice_expression_stuffing.jsonl",
             "audit/expression_stuffing_manifest.json", "audit/expression_stuffing_protocol.md",
             "results/verdicts.csv", "results/metrics.csv", "results/probe_verdicts.csv",
             "results/probe_metrics.csv", "src/evaluators.py", "src/check_expression_robustness.py"]
    manifest = {"source": "merged main", "evaluator_sha256": version,
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
                "verified_probe_records": len(verdicts), "main_n": len(original),
                "human_cohort_n": {name: len(labels) for name, labels in cohorts.items()},
                "probe_n": {name: len(objects) for name, objects in probes},
                "notes": "Current project results reused. No new LLM or library inference. Probe labels are protocol expectations."}
    (OUT / "project_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(audit).to_string(index=False))
    return summary


if __name__ == "__main__":
    refresh_project_results()
