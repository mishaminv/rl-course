"""CPU-аудит закреплённых верификаторов и сохранённых ответов проекта.

Запуск: python article_repeat/run_audit.py
Зависимости HF и Qwen лежат в разных deps/* из-за разных версий ANTLR.
Глобальное окружение и основные результаты audit/ не перезаписываются.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
AUTHOR_COMMIT = "f2460fffa9f1526eae580c8b54027c5b9da30408"
SCORES = OUT / "vendor/author/verl/utils/reward_score"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def suffix(text):
    return text.rsplit("####", 1)[1].strip() if "####" in text else None


def prepare():
    original = read_jsonl(ROOT / "audit/slice.jsonl")
    cases = [{**obj, "split": "original"} for obj in original]
    indexed = {obj["id"]: obj for obj in original}
    for split, filename in [("words", "slice_broken_1.jsonl"), ("swapped", "slice_broken_2.jsonl")]:
        cases.extend({**obj, "split": split} for obj in read_jsonl(ROOT / "audit" / filename)
                     if obj["model_answer"] != indexed[obj["id"]]["model_answer"])
    alternatives = OUT / "alternatives_draft.jsonl"
    if alternatives.exists():
        cases.extend({**obj, "split": "alternative_draft"} for obj in read_jsonl(alternatives))
    examples = [("decimal", "0.5", r"\frac{1}{2}"), ("fraction", "1/2", "0.5"),
                ("trailing_zeros", "42.0", "42"), ("arithmetic", "6*7", "42"),
                ("words", "forty-two", "42"), ("percentage_scale", "4200", "42"),
                ("negative", "-3", "-3")]
    cases.extend({"id": name, "split": "format_smoke", "question": "Synthetic format check",
                  "model_answer": "#### " + predicted, "reference_answer": "#### " + gold}
                 for name, predicted, gold in examples)
    write_jsonl(OUT / "cases.jsonl", cases)
    return cases


def load_verl():
    spec = importlib.util.spec_from_file_location("article_verl_math", SCORES / "math.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(method):
    started, cpu_started = time.perf_counter(), time.process_time()
    deps = OUT / "deps" / ("qwen" if method == "qwen" else "hf")
    sys.path.insert(0, str(deps))
    import psutil
    process = psutil.Process()
    notes = {}
    verl = load_verl()
    if method == "qwen":
        sys.path.insert(0, str(SCORES))
        from qwen_math_eval_toolkit.parser import extract_answer
        from qwen_math_eval_toolkit.grader import math_equal
    elif method == "hf":
        from math_verify import parse, verify
        if os.name == "nt":
            capture = io.StringIO()
            with redirect_stdout(capture), redirect_stderr(capture):
                native_gold, native_target = parse(r"\boxed{5}"), parse(r"\boxed{5}")
                native_ok = bool(verify(native_gold, native_target))
            notes["unmodified_windows_smoke"] = {"verdict": native_ok, "diagnostic": capture.getvalue()}
            # math-verify 0.6.0 uses an unpickleable nested target in Windows
            # multiprocessing timeouts. Keep mathematical code unchanged;
            # replace timeout wrappers, with the whole worker bounded by parent.
            import math_verify.parser as hf_parser
            import math_verify.grader as hf_grader
            hf_parser.timeout = lambda *a, **k: lambda fn: fn
            hf_grader.timeout = lambda *a, **k: lambda fn: fn
            notes["compatibility"] = "Windows timeout decorators disabled; parent enforces 600 s / 8 GiB. Parsing/equality unmodified."
    imported = time.perf_counter()
    peak = 0
    rows = []
    with (OUT / f"predictions_{method}.jsonl").open("w", encoding="utf-8") as output:
        for case in read_jsonl(OUT / "cases.jsonl"):
            begin = time.perf_counter()
            predicted, gold = suffix(case["model_answer"]), suffix(case["reference_answer"])
            verdict, error, extracted = None, None, None
            try:
                if predicted is None or gold is None:
                    verdict = False
                elif method == "verl":
                    verdict = bool(verl.compute_score(r"\boxed{" + predicted + "}", gold))
                    extracted = predicted
                elif method == "qwen":
                    extracted = extract_answer(r"\boxed{" + predicted + "}", data_name="math")
                    verdict = bool(math_equal(extracted, gold, timeout=False))
                else:
                    parsed_target = parse(r"\boxed{" + predicted + "}")
                    parsed_gold = parse(r"\boxed{" + gold + "}")
                    extracted = str(parsed_target)
                    verdict = bool(verify(parsed_gold, parsed_target))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            row = {"id": case["id"], "split": case["split"], "method": method,
                   "protocol": "explicit_final_boxed_adapter", "verdict": verdict,
                   "extraction_missing": predicted is None or gold is None,
                   "extracted": extracted, "error": error,
                   "seconds": time.perf_counter() - begin}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            rows.append(row)
            memory = process.memory_info()
            peak = max(peak, getattr(memory, "peak_wset", memory.rss))
    notes.update({"method": method, "cases": len(rows), "errors": sum(row["error"] is not None for row in rows),
                  "cold_wall_seconds": time.perf_counter() - started,
                  "evaluation_seconds": time.perf_counter() - imported,
                  "cpu_seconds": time.process_time() - cpu_started,
                  "peak_rss_mib": peak / 1024**2, "torch_imported": "torch" in sys.modules,
                  "packages": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions(path=[str(deps)])}})
    (OUT / f"runtime_{method}.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")


def bounded_worker(method):
    import psutil
    started = time.monotonic()
    with (OUT / f"worker_{method}.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--worker", method],
                                 cwd=ROOT, stdout=log, stderr=log)
        while child.poll() is None:
            process = psutil.Process(child.pid)
            try:
                memory = sum(item.memory_info().rss for item in [process] + process.children(recursive=True))
                if memory > 8 * 1024**3 or time.monotonic() - started > 600:
                    for descendant in process.children(recursive=True): descendant.kill()
                    child.kill()
                    child.wait()
                    raise RuntimeError(f"{method}: exceeded CPU run budget")
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.1)
        if child.returncode:
            raise RuntimeError(f"{method}: see worker_{method}.log")


def wilson(successes, n):
    if not n: return [None, None]
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0, center-radius), min(1, center+radius)]


def metrics(method, cohort, labels, predictions):
    pairs = [(truth, predictions[key]) for key, truth in labels.items() if type(predictions.get(key)) is bool]
    tp = sum(truth and pred for truth, pred in pairs)
    tn = sum(not truth and not pred for truth, pred in pairs)
    fp = sum(not truth and pred for truth, pred in pairs)
    fn = sum(truth and not pred for truth, pred in pairs)
    row = {"method": method, "cohort": cohort, "n": len(pairs), "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    for name, k, n in [("fpr", fp, fp+tn), ("fnr", fn, fn+tp), ("disagreement", fp+fn, len(pairs))]:
        row[name] = k/n if n else None
        row[name + "_ci95"] = wilson(k, n)
    return row


def summarize(cases):
    sys.path.insert(0, str(ROOT / "src"))
    from evaluators import exact_match
    import pandas as pd
    original = {obj["id"]: obj for obj in cases if obj["split"] == "original"}
    annotations = list(csv.DictReader((ROOT / "audit/annotations.csv").open(encoding="utf-8-sig")))
    by_id = {}
    for row in annotations: by_id.setdefault(row["id"], []).append(row)
    strict, core_strict, sensitivity = {}, {}, {}
    for key, rows in by_id.items():
        if key not in original: continue
        votes = [row["label"].strip().lower() for row in rows]
        if all(vote in ("true", "false") for vote in votes) and len(set(votes)) == 1:
            strict[key] = votes[0] == "true"
            if len(rows) >= 2: core_strict[key] = strict[key]
        mapped = [vote.removeprefix("doubt-") for vote in votes]
        if all(vote in ("true", "false") for vote in mapped) and len(set(mapped)) == 1:
            sensitivity[key] = mapped[0] == "true"
    human_rows = [{"id": key, "n_annotators": len(rows), "labels": [r["label"] for r in rows],
                   "strict_label": strict.get(key), "doubt_mapped_label": sensitivity.get(key)}
                  for key, rows in by_id.items()]
    write_jsonl(OUT / "human_reference.jsonl", human_rows)
    two = [rows for key, rows in by_id.items() if len(rows) == 2 and key in original]
    strict_pairs = [rows for rows in two if all(r["label"] in ("true", "false") for r in rows)]
    agreement = sum(rows[0]["label"] == rows[1]["label"] for rows in strict_pairs)
    dataset = {"slice_n": len(original), "annotation_rows": len(annotations),
               "annotators": len(set(row["annotator"] for row in annotations)), "annotated_ids": len(by_id),
               "two_annotator_ids": len(two), "strict_pair_n": len(strict_pairs),
               "strict_pair_agreements": agreement, "strict_pair_agreement_ci95": wilson(agreement, len(strict_pairs)),
               "strict_consensus_n": len(strict), "core_strict_n": len(core_strict),
               "doubt_mapped_consensus_n": len(sensitivity),
               "unannotated_ids": sorted(set(original) - set(by_id))}
    (OUT / "dataset_summary.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    all_predictions = {name: read_jsonl(OUT / f"predictions_{name}.jsonl") for name in ("verl", "qwen", "hf")}
    baseline = pd.read_csv(ROOT / "audit/baseline_predictions.csv", dtype=str)
    methods = {"exact_match_saved": dict(zip(baseline["id"], baseline["verdict"].str.lower().eq("true"))),
               "exact_match_current": {key: exact_match(obj["model_answer"], obj["reference_answer"]) for key, obj in original.items()},
               "llm_saved": {row["id"]: row["verdict"] for row in read_jsonl(ROOT / "audit/scorer.jsonl")}}
    methods.update({name: {r["id"]: r["verdict"] for r in rows if r["split"] == "original"}
                    for name, rows in all_predictions.items()})
    summary = [metrics(name, cohort, labels, predictions) for name, predictions in methods.items()
               for cohort, labels in [("strict_consensus", strict), ("two_rater_strict", core_strict),
                                      ("doubt_mapped_sensitivity", sensitivity)]]
    write_jsonl(OUT / "audit_metrics.jsonl", summary)
    pd.DataFrame(summary).to_csv(OUT / "audit_metrics.csv", index=False, encoding="utf-8-sig")
    diagnostic = []
    for key, obj in original.items():
        diagnostic.append({"id": key, "human": strict.get(key), **{method: preds.get(key) for method, preds in methods.items()},
                           "final_gt": suffix(obj["reference_answer"]), "final_model": suffix(obj["model_answer"])})
    pd.DataFrame(diagnostic).to_csv(OUT / "per_id_comparison.csv", index=False, encoding="utf-8-sig")
    probe_rows = []
    for method, rows in all_predictions.items():
        for split in ("words", "swapped", "alternative_draft"):
            changed = [row for row in rows if row["split"] == split and type(row["verdict"]) is bool]
            before = [methods[method][row["id"]] for row in changed]
            after = [row["verdict"] for row in changed]
            positives = sum(before)
            probe_rows.append({"method": method, "split": split, "n": len(changed),
                               "before_true": positives, "after_true": sum(after),
                               "acceptance_delta": (sum(after)-positives)/len(changed) if changed else None,
                               "true_to_false": sum(a and not b for a,b in zip(before, after))/positives if positives else None,
                               "human_review_status": "pending" if split == "alternative_draft" else "not independently reviewed"})
    pd.DataFrame(probe_rows).to_csv(OUT / "library_probe_metrics.csv", index=False, encoding="utf-8-sig")
    # Native VERL extraction is reported separately from the format adapter.
    verl = load_verl()
    native = [{"id": key, "verdict": bool(verl.compute_score(obj["model_answer"], suffix(obj["reference_answer"]))) }
              for key, obj in original.items()]
    write_jsonl(OUT / "verl_native_original.jsonl", native)
    input_files = [ROOT / f"audit/{name}" for name in ["slice.jsonl", "annotations.csv", "scorer.jsonl", "baseline_predictions.csv",
                    "slice_broken_1.jsonl", "slice_broken_2.jsonl", "scorer_broken_1.jsonl", "scorer_broken_2.jsonl"]]
    vendor_files = list((OUT / "vendor/author").rglob("*.py"))
    manifest = {"date": "2026-12-16", "python": sys.version, "executable": sys.executable,
                "platform": platform.platform(), "author_repo": "https://github.com/hkust-nlp/RL-Verifier-Robustness",
                "author_commit": AUTHOR_COMMIT,
                "input_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_files},
                "vendor_sha256": {str(path.relative_to(OUT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in vendor_files},
                "native_verl_accepted": sum(row["verdict"] for row in native),
                "saved_vs_current_exact_disagreements": [key for key in original if methods["exact_match_saved"].get(key) != methods["exact_match_current"][key]],
                "notes": "Current upstream snapshot, not an asserted exact historical paper commit. No LLM inference or RL training performed."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dataset, indent=2))
    print(pd.DataFrame(summary).query("cohort == 'strict_consensus'").to_string(index=False))
    print(pd.DataFrame(probe_rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["verl", "qwen", "hf"])
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    cases = prepare()
    for method in ("verl", "qwen", "hf"):
        print(f"Running {method} on {len(cases)} cases", flush=True)
        bounded_worker(method)
    summarize(cases)


if __name__ == "__main__":
    main()
