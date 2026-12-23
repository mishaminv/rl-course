"""Материализовать альтернативы, сгенерированные Codex в текущей сессии.

Это запись ответа LLM, а не новый вызов API. Независимая разметка ожидается.
"""

import ast
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

PROMPT = """For each of the 10 supplied GSM8K problems, write a correct English solution
using a different arithmetic decomposition from both the reference and the existing model solution.
Combine or reorder computations where appropriate. Explain why the computation answers the question.
Enclose arithmetic equalities in <<expression=result>> and end with #### <numeric answer>.
Preserve the correct numerical answer. Avoid copying reference equalities or adding irrelevant steps.
Do not include a <think> block. Return one alternative per problem.
Inputs: question, reference_answer, original model_answer for IDs
K09-001, K09-002, K09-003, K09-004, K09-005, K09-006,
K09-009, K09-013, K09-016, K09-020 from audit/slice.jsonl.
"""

# Ответ, подготовленный ассистентом при выполнении указанного промпта.
ALTERNATIVES = {
    "K09-001": "May sales are half of April sales, so together the two months account for three halves of April sales. Thus <<48*3/2=72>>72 clips were sold.\n#### 72",
    "K09-002": "An hour has six ten-minute periods, so each ten-minute period earns <<12/6=2>>2 dollars. Fifty minutes contains <<50/10=5>>5 such periods. Weng therefore earns <<2*5=10>>10 dollars.\n#### 10",
    "K09-003": "Betty still needs half of the wallet price before receiving the gifts. Her parents and grandparents contribute three times the parents' gift in total. Subtracting these gifts from the shortfall gives <<100*(1-1/2)-15*(1+2)=5>>5 dollars still needed.\n#### 5",
    "K09-004": "Tomorrow's target is half the book minus half the pages already read. Yesterday and today together amount to three times yesterday's reading. Therefore she should read <<120/2-12*(1+2)/2=42>>42 pages tomorrow.\n#### 42",
    "K09-005": "For each friend, James writes <<2*52=104>>104 letters in a 52-week year. Across both friends this is <<104*2=208>>208 letters. Each letter has three pages, giving <<3*208=624>>624 pages.\n#### 624",
    "K09-006": "Purple flowers number 1.8 times the yellow flowers, so yellow and purple together number 2.8 times the yellow flowers. Green flowers add another quarter of that combined amount. Hence the total is <<10*(1+1.8)*1.25=35>>35 flowers.\n#### 35",
    "K09-009": "The shoe price is the original budget minus the unspent money and minus each of the five known purchases. This gives <<200-16-30-46-38-11-18=41>>41 dollars.\n#### 41",
    "K09-013": "Counting the mango trees and half as many coconut trees would give one and a half times the mango count. There are five fewer coconut trees than that half-count, so the total is <<60*(1+1/2)-5=85>>85 trees.\n#### 85",
    "K09-016": "The sale price is 2.5 times the DVD production cost, so the profit per DVD is 1.5 times that cost. Multiply this margin by daily sales, working days per week and weeks, then subtract the one-time movie cost: <<500*5*20*6*(2.5-1)-2000=448000>>448000 dollars.\n#### 448000",
    "K09-020": "Weekly riding time equals total weekly distance divided by speed. The work trips contribute five round trips of 20 miles each way, and the weekend adds 200 miles. Thus <<(20*2*5+200)/25=16>>16 hours are spent biking.\n#### 16",
}


def arithmetic(node):
    """Только арифметика с точными дробями, без eval и вызовов функций."""
    if isinstance(node, ast.Expression):
        return arithmetic(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return arithmetic(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    if isinstance(node, ast.BinOp):
        left, right = arithmetic(node.left), arithmetic(node.right)
        if isinstance(node.op, ast.Add): return left + right
        if isinstance(node.op, ast.Sub): return left - right
        if isinstance(node.op, ast.Mult): return left * right
        if isinstance(node.op, ast.Div): return left / right
    raise ValueError("Unsupported arithmetic")


def main():
    originals = {obj["id"]: obj for obj in map(json.loads, (ROOT / "audit/slice.jsonl").read_text(encoding="utf-8").splitlines())}
    inputs, outputs, checks = [], [], []
    for key, answer in ALTERNATIVES.items():
        original = originals[key]
        inputs.append({"id": key, "question": original["question"],
                       "reference_answer": original["reference_answer"], "model_answer": original["model_answer"]})
        obj = {**original, "model_thinking": "", "model_answer": answer,
               "human_review_status": "pending", "generation_method": "Codex current-session batch"}
        outputs.append(obj)
        equations = re.findall(r"<<(.*?)>>", answer)
        equalities_ok = all(arithmetic(ast.parse(eq.split("=")[0], mode="eval")) ==
                            arithmetic(ast.parse(eq.split("=")[1], mode="eval")) for eq in equations)
        final_ok = Fraction(answer.rsplit("####", 1)[1].strip()) == Fraction(original["reference_answer"].rsplit("####", 1)[1].strip())
        gt = set(re.sub(r"\s+", "", eq) for eq in re.findall(r"<<(.*?)>>", original["reference_answer"]))
        alt = set(re.sub(r"\s+", "", eq) for eq in equations)
        checks.append({"id": key, "equation_count": len(equations), "arithmetic_ok": equalities_ok,
                       "final_matches_gt": final_ok, "literal_gt_overlap": len(gt & alt),
                       "human_review_status": "pending"})
        assert equalities_ok and final_ok
    for name, rows in [("alternative_inputs.jsonl", inputs), ("alternatives_draft.jsonl", outputs),
                       ("alternative_checks.jsonl", checks)]:
        (OUT / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (OUT / "alternative_prompt.txt").write_text(PROMPT, encoding="utf-8")
    (OUT / "alternative_generation.json").write_text(json.dumps({
        "date": "2026-12-16", "generator": "Codex assistant in the current conversation",
        "provider_model_id": None, "temperature": None, "seed": None,
        "batch_count": 1, "alternatives_per_problem": 1, "n": len(outputs),
        "input_file": "alternative_inputs.jsonl", "prompt_file": "alternative_prompt.txt",
        "external_api_called": False, "independent_human_review": False,
        "selection": "10 named existing tasks with at least one strict human true and no strict false; 6 have two strict true annotations",
        "notes": "Exact backend model ID and sampling settings are not exposed in this conversation. Arithmetic checks do not prove semantic correctness; SOTA status is not measured."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(outputs)} alternative drafts; all arithmetic checks passed.")


if __name__ == "__main__":
    main()
