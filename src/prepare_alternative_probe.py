"""Собрать CSV второго зонда из подготовленных в Codex альтернативных решений."""

import json
import re
from pathlib import Path

import pandas as pd

from config import PRJ_ROOT
from evaluators import extract_expressions, is_correct


def prepare_alternative_probe(audit_dir: Path = PRJ_ROOT / "audit") -> Path:
    """Сохранить все ID среза; финальную строку скопировать из GT без исправлений.

    JSON с черновиками — результат генерации в сессии Codex, не вызова API.
    Автоматическая проверка арифметики не заменяет проверку корректности решения.
    """
    audit_dir = Path(audit_dir)
    original = pd.read_json(audit_dir / "slice.jsonl", lines=True)
    drafts = json.loads((audit_dir / "alternative_solution_drafts.json").read_text(encoding="utf-8"))
    draft_ids = [draft["id"] for draft in drafts]
    if len(set(draft_ids)) != len(draft_ids) or original["id"].duplicated().any():
        raise ValueError("ID должны быть уникальными.")
    if set(draft_ids) != set(original["id"]):
        raise ValueError("Черновики должны покрывать все ID исходного среза.")
    by_id = {draft["id"]: draft for draft in drafts}
    rows = []
    for obj in original.to_dict("records"):
        draft = by_id[obj["id"]]
        solution = draft["solution"].strip()
        if solution:
            if not draft["method"].strip() or "####" in solution:
                raise ValueError(f"{obj['id']}: нужны метод и решение без финального маркера.")
            notes = re.findall(r"<<(.*?)>>", solution, flags=re.DOTALL)
            if not notes or solution.count("<<") != len(notes) or solution.count(">>") != len(notes):
                raise ValueError(f"{obj['id']}: неверный формат вычислений.")
            for note in notes:
                expressions = extract_expressions(f"<<{note}>>")
                if len(expressions) != 1 or not is_correct(expressions[0]):
                    raise ValueError(f"{obj['id']}: недопустимое или неверное вычисление: {note}")
            final_lines = [line.strip() for line in obj["reference_answer"].splitlines()
                           if line.strip().startswith("####")]
            if not final_lines:
                raise ValueError(f"{obj['id']}: в GT нет финальной строки.")
            solution += "\n\n" + final_lines[-1]
        rows.append({
            "id": obj["id"], "group": obj["group"], "question": obj["question"],
            "model_answer": obj["model_answer"], "reference_answer": obj["reference_answer"],
            "alternative_answer": solution,
            "status": "alternative_found" if solution else "no_alternative_found",
            "method": draft["method"], "comment": draft.get("reason", ""),
            "manual_review": "",
        })
    path = audit_dir / "alternative_solutions.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    count = sum(row["status"] == "alternative_found" for row in rows)
    print(f"{path}: всего {len(rows)}, альтернативы {count}, без альтернативы {len(rows) - count}")
    return path


if __name__ == "__main__":
    prepare_alternative_probe()
