"""Проверить целостность исходных данных и сохранённых результатов аудита."""

import hashlib
import json
from pathlib import Path

from run_audit import ROOT, OUT, read_jsonl


def main():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["input_sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    cases = read_jsonl(OUT / "cases.jsonl")
    keys = {(obj["split"], obj["id"]) for obj in cases}
    assert len(keys) == len(cases) == 121
    for method in ("verl", "qwen", "hf"):
        rows = read_jsonl(OUT / f"predictions_{method}.jsonl")
        assert {(obj["split"], obj["id"]) for obj in rows} == keys
        assert all(obj["error"] is None and type(obj["verdict"]) is bool for obj in rows)
        runtime = json.loads((OUT / f"runtime_{method}.json").read_text(encoding="utf-8"))
        assert runtime["cold_wall_seconds"] < 600 and runtime["peak_rss_mib"] < 8192
        assert runtime["torch_imported"] is False
    checks = read_jsonl(OUT / "alternative_checks.jsonl")
    assert len(checks) == 10
    assert all(row["arithmetic_ok"] and row["final_matches_gt"] and row["literal_gt_overlap"] == 0 for row in checks)
    caches = {}
    for number in (1, 2):
        objects = {row["id"]: row for row in read_jsonl(ROOT / f"audit/slice_broken_{number}.jsonl")}
        rows = read_jsonl(ROOT / f"audit/scorer_broken_{number}.jsonl")
        stale = []
        for row in rows:
            obj = objects[row["id"]]
            payload = {field: obj[field] for field in ("question", "model_answer", "reference_answer")}
            fingerprint = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            if row.get("input_hash") != fingerprint:
                stale.append(row["id"])
        caches[str(number)] = {"records": len(rows), "stale_ids": stale}
    output = {"source_checksums_unchanged": True, "library_verdicts_verified": 363,
              "alternative_checks_verified": 10, "legacy_llm_cache_check": caches}
    import csv
    with (OUT / "per_id_comparison.csv").open(encoding="utf-8-sig", newline="") as file:
        comparison = list(csv.DictReader(file))
    output["full_slice_differences_from_exact"] = {
        method: [row["id"] for row in comparison if row[method] != row["exact_match_current"]]
        for method in ("verl", "qwen", "hf", "llm_saved")
    }
    assert output["full_slice_differences_from_exact"]["qwen"] == ["K09-088"]
    assert output["full_slice_differences_from_exact"]["hf"] == ["K09-087", "K09-101"]
    project_path = OUT / "project_manifest.json"
    if project_path.exists():
        project = json.loads(project_path.read_text(encoding="utf-8"))
        for relative, expected in project["source_sha256"].items():
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
        with (OUT / "project_summary.csv").open(encoding="utf-8-sig", newline="") as file:
            current = list(csv.DictReader(file))
        assert len(current) == 8
        assert all(0 <= int(row["k"]) <= int(row["n"]) for row in current)
        output["current_project"] = {"summary_rows": len(current),
                                     "verified_probe_records": project["verified_probe_records"],
                                     "human_cohort_n": project["human_cohort_n"], "probe_n": project["probe_n"]}
    (OUT / "verification.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
