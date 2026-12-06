"""Re-score saved evaluation runs with the current metric code (no agent or LLM calls).

    python eval/rescore.py results/eval_llm_qwen2.5-7b.jsonl results/eval_rules.jsonl

Rewrites each run's *_summary.json; the per-question .jsonl is updated in place.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from run_eval import answer_correct, args_match, hallucinated  # noqa: E402

items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl")}


def rate(rs, k):
    return round(sum(r[k] for r in rs) / len(rs), 3) if rs else None


for path in sys.argv[1:]:
    p = Path(path)
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        it = items[r["id"]]
        r["tool_ok"] = r["tool"] == it["gold_tool"]
        r["args_ok"] = r["tool_ok"] and args_match(it, r)
        r["answer_ok"] = answer_correct(it, r)
        r["hallucination"] = hallucinated(it, r)
    summ_path = p.with_name(p.stem + "_summary.json")
    old = json.loads(summ_path.read_text())
    cats = sorted({r["category"] for r in rows})
    old.update({
        "tool_choice_acc": rate(rows, "tool_ok"),
        "arg_acc_given_tool": rate([r for r in rows if r["tool_ok"] and r["gold_tool"] != "none"], "args_ok"),
        "answer_acc": rate(rows, "answer_ok"),
        "hallucination_rate": rate(rows, "hallucination"),
        "by_category": {c: {"n": len(rs), "tool_choice_acc": rate(rs, "tool_ok"),
                            "answer_acc": rate(rs, "answer_ok"),
                            "hallucination_rate": rate(rs, "hallucination")}
                        for c in cats for rs in [[r for r in rows if r["category"] == c]]},
        "rescored": True,
    })
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    summ_path.write_text(json.dumps(old, indent=2))
    print(p.name, json.dumps({k: old[k] for k in ("tool_choice_acc", "arg_acc_given_tool", "answer_acc", "hallucination_rate")}))
    for r in rows:
        if r["hallucination"]:
            print("   hallucination:", r["id"], r["category"], "|", r["answer"][:120])
