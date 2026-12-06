"""Evaluate the multi-agent system on eval/eval_set.jsonl.

    python eval/run_eval.py --router rules
    LLM_MODEL=llama3.1:8b python eval/run_eval.py --router llm          # Ollama
    LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-4-5 python eval/run_eval.py --router llm

Starts the two specialist A2A agents as subprocesses, runs every question through
the coordinator, and writes results/eval_<router>[_<model>].jsonl + summary JSON.

Metrics
  tool_choice_acc : chosen tool == gold tool ("none" for out-of-scope questions)
  arg_acc         : arguments match gold (only for questions whose tool was right)
  answer_acc      : every gold value appears in the answer (numbers within rounding
                    tolerance; strings exact); out-of-scope -> no tool called
  hallucination   : answer contains a number that appears neither in the tool output
                    nor in the question (out-of-scope: any number at all)
  a2a overhead    : A2A round-trip latency minus a direct MCP call with the same args
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agents"))
from a2a_common import MCPToolClient  # noqa: E402
from coordinator import Coordinator  # noqa: E402

NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?")


def numbers(text: str) -> list[float]:
    out = []
    for tok in NUM.findall(text or ""):
        pct = tok.endswith("%")
        v = float(tok.rstrip("%").replace(",", ""))
        out += [v / 100, v] if pct else [v]
    return out


def flatten_numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, str):
        return numbers(obj)
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in flatten_numbers(k) + flatten_numbers(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in flatten_numbers(v)]
    return []


def close(a: float, b: float) -> bool:
    if float(b).is_integer() and abs(b) >= 1:
        return abs(a - b) < 0.5
    return abs(a - b) <= 0.00051 or abs(a - b) <= 0.0051 * abs(b)


def answer_correct(item, out) -> bool:
    if item["gold_kind"] == "refuse":
        return out["tool"] == "none"
    ans = out["answer"] or ""
    if item["gold_kind"] == "str":
        return all(str(g).lower() in ans.lower() for g in item["gold"])
    found = numbers(ans)
    return all(any(close(f, g) for f in found) for g in item["gold"])


def claims(text: str) -> list[list[float]]:
    """Each numeric token in an answer, as its acceptable readings:
    '1.38%' -> [0.0138, 1.38] (either reading may match the tool output)."""
    out = []
    for tok in NUM.findall(text or ""):
        v = float(tok.rstrip("%").replace(",", ""))
        if v.is_integer() and v > 99999:      # identifiers like ISIC_0123456 / IP_7279968
            continue
        out.append([v / 100, v] if tok.endswith("%") else [v])
    return out


def hallucinated(item, out) -> bool:
    """True if some number in the answer matches nothing in the tool output or the question.
    (v1 of this check required BOTH readings of a percentage to match, which flagged
    correct answers such as '1.38%' for a rate of 0.0138; fixed here.)"""
    q_nums = numbers(item["question"])
    if item["gold_kind"] == "refuse" or out["tool"] == "none":
        return any(not any(r in q_nums for r in c) for c in claims(out["answer"]))
    allowed = flatten_numbers(out.get("result") or {}) + q_nums
    return any(not any(close(r, a) for r in c for a in allowed) for c in claims(out["answer"]))


def args_match(item, out) -> bool:
    g, a = item["gold_args"], out.get("args") or {}
    norm = lambda d: {k: (float(v) if isinstance(v, (int, float)) else str(v).lower())
                      for k, v in d.items() if v not in (None, "", [])}
    return norm(g) == norm(a)


async def wait_for(url, timeout=60):
    t = time.time()
    async with httpx.AsyncClient() as h:
        while time.time() - t < timeout:
            try:
                if (await h.get(url + "/.well-known/agent-card.json")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"agent at {url} did not start")


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--router", choices=["rules", "llm"], default="rules")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()

    procs = [subprocess.Popen([sys.executable, str(ROOT / "agents" / "specialist_agents.py"), k],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
             for k in ("data", "classifier")]
    try:
        for url in ("http://127.0.0.1:9101", "http://127.0.0.1:9102"):
            await wait_for(url)
        coord = await Coordinator(a.router).start()
        # direct MCP baseline (no A2A) to measure A2A overhead: one client per MCP server
        direct = {"dataset": MCPToolClient("dataset_server.py", "direct-baseline"),
                  "image": MCPToolClient("image_server.py", "direct-baseline")}
        for c in direct.values():
            await c.start()
        image_tools = {"predict_lesion", "patient_outlier_score"}

        items = [json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl")][: a.limit]
        rows = []
        for it in items:
            out = await coord.ask(it["question"])
            out["direct_mcp_ms"] = None
            if out["tool"] not in ("none", None) and out.get("agent"):
                srv = direct["image" if out["tool"] in image_tools else "dataset"]
                t = time.perf_counter(); await srv.call(out["tool"], out["args"])
                out["direct_mcp_ms"] = round((time.perf_counter() - t) * 1000, 1)
            out.update(id=it["id"], category=it["category"], gold_tool=it["gold_tool"],
                       tool_ok=out["tool"] == it["gold_tool"])
            out["args_ok"] = out["tool_ok"] and args_match(it, out)
            out["answer_ok"] = answer_correct(it, out)
            out["hallucination"] = hallucinated(it, out)
            rows.append(out)
            flag = "ok " if out["answer_ok"] else "ERR"
            print(f"{flag} {it['id']} [{it['category']}] tool={out['tool']} :: {out['answer'][:110]}")
        for c in reversed(list(direct.values())):   # stdio sessions must close in reverse (LIFO) order
            await c.close()
        await coord.close()
    finally:
        for pr in procs:
            pr.terminate()

    def rate(rs, k):
        return round(sum(r[k] for r in rs) / len(rs), 3) if rs else None
    cats = sorted({r["category"] for r in rows})
    overhead = [r["a2a_ms"] - r["direct_mcp_ms"] for r in rows if r.get("direct_mcp_ms") is not None]
    summary = {
        "router": a.router, "model": os.environ.get("LLM_MODEL") if a.router == "llm" else None,
        "n": len(rows),
        "tool_choice_acc": rate(rows, "tool_ok"),
        "arg_acc_given_tool": rate([r for r in rows if r["tool_ok"] and r["gold_tool"] != "none"], "args_ok"),
        "answer_acc": rate(rows, "answer_ok"),
        "hallucination_rate": rate(rows, "hallucination"),
        "by_category": {c: {"n": len(rs), "tool_choice_acc": rate(rs, "tool_ok"),
                            "answer_acc": rate(rs, "answer_ok"),
                            "hallucination_rate": rate(rs, "hallucination")}
                        for c in cats for rs in [[r for r in rows if r["category"] == c]]},
        "latency_ms": {
            "a2a_median": statistics.median([r["a2a_ms"] for r in rows if "a2a_ms" in r]),
            "direct_mcp_median": statistics.median([r["direct_mcp_ms"] for r in rows if r.get("direct_mcp_ms")]),
            "a2a_overhead_median": round(statistics.median(overhead), 1) if overhead else None,
            "route_median": statistics.median([r["route_ms"] for r in rows]),
            "total_median": statistics.median([r["total_ms"] for r in rows]),
        },
    }
    tag = a.router + (f"_{re.sub(r'[^A-Za-z0-9.]+', '-', summary['model'])}" if summary["model"] else "")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / f"eval_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    (ROOT / "results" / f"eval_{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
