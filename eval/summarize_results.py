"""Collect results/*_summary.json and the classifier AUC files into one
markdown table (results/RESULTS.md) for the paper."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
lines = ["# Results", "", "## Classifier (patient-grouped 5-fold CV, out-of-fold)", "",
         "| Model | OOF AUC | Fold AUC mean ± sd |", "|---|---|---|"]
m = json.loads((R / "metadata_baseline_auc.json").read_text())
for k in ("logreg", "hgb"):
    lines.append(f"| Metadata {k} | {m[k]['oof_auc']} | {m[k]['fold_auc_mean']} ± {m[k]['fold_auc_std']} |")
e = R / "efficientnet_auc.json"
if e.exists():
    e = json.loads(e.read_text())
    lines.append(f"| EfficientNet-B0 ({e['img_size']}px, {e['epochs']} ep) | {e['oof_auc']} | "
                 f"{e['fold_auc_mean']} ± {e['fold_auc_std']} |")
lines += ["", "## Agent (multi-agent, A2A + MCP)", "",
          "| Router | n | Tool-choice acc | Arg acc | Answer acc | Hallucination | Median A2A ms | A2A overhead ms |",
          "|---|---|---|---|---|---|---|---|"]
for f in sorted(R.glob("eval_*_summary.json")):
    s = json.loads(f.read_text())
    name = s["router"] + (f" ({s['model']})" if s.get("model") else "")
    L = s["latency_ms"]
    lines.append(f"| {name} | {s['n']} | {s['tool_choice_acc']} | {s['arg_acc_given_tool']} | {s['answer_acc']} | "
                 f"{s['hallucination_rate']} | {L['a2a_median']} | {L['a2a_overhead_median']} |")
lines += ["", "### By category (answer accuracy)", ""]
sums = [json.loads(f.read_text()) for f in sorted(R.glob("eval_*_summary.json"))]
if sums:
    cats = sorted(sums[0]["by_category"])
    lines.append("| Router | " + " | ".join(cats) + " |")
    lines.append("|---" * (len(cats) + 1) + "|")
    for s in sums:
        name = s["router"] + (f" ({s['model']})" if s.get("model") else "")
        lines.append(f"| {name} | " + " | ".join(str(s["by_category"][c]["answer_acc"]) for c in cats) + " |")
(R / "RESULTS.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
