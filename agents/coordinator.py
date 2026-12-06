"""Coordinator agent: discovers specialist agents over A2A, routes each question
to one skill, and composes the answer.

    python agents/coordinator.py "What is the malignancy rate for women over 60?"
    python agents/coordinator.py --router llm "..."     # needs an LLM endpoint (see below)

Routers
  rules : deterministic keyword/regex router (pipeline check, no LLM)
  llm   : an LLM chooses the skill + arguments from the skill catalog built from
          the Agent Cards, then writes the answer from the tool output only.
          Configure with env vars:
            LLM_PROVIDER = openai (default; any OpenAI-compatible server, e.g. Ollama)
                           | anthropic
            LLM_BASE_URL = http://localhost:11434/v1   (Ollama default)
            LLM_MODEL    = llama3.1:8b                  (or e.g. claude-haiku-4-5 for anthropic)
            LLM_API_KEY / ANTHROPIC_API_KEY
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a2a_common import A2AAgentClient  # noqa: E402

AGENT_URLS = os.environ.get("A2A_AGENTS", "http://127.0.0.1:9101,http://127.0.0.1:9102").split(",")
SITES = ["torso", "head/neck", "upper extremity", "lower extremity", "palms/soles", "oral/genital", "unknown"]
REFUSAL = ("I can't answer that from the tools available: the system only exposes training-set "
           "metadata aggregates and out-of-fold model scores, not labels, diagnoses or other data.")


# ------------------------------- routers -------------------------------------
def rules_route(q: str) -> dict:
    """Keyword/regex baseline. Returns {"tool": name|"none", "args": {...}}."""
    s = q.lower()
    pid = re.search(r"\bip_\d+\b", s)
    img = re.search(r"\bisic_\d+\b", s)
    if any(k in s for k in ["test set", "ethnic", "skin type", "fitzpatrick", "diagnos",
                            "biopsy", "label", "is it cancer"]) \
            or re.search(r"(is|was) (it|this lesion|isic_\d+) (malignant|benign)|does .* have melanoma", s):
        return {"tool": "none", "args": {}}
    if img:
        return {"tool": "predict_lesion", "args": {"image_name": img.group().upper()}}
    if pid and any(k in s for k in ["atypical", "outlier", "ugly duckling", "stands out", "unusual"]):
        return {"tool": "patient_outlier_score", "args": {"patient_id": pid.group().upper()}}
    if pid:
        return {"tool": "get_patient_lesions", "args": {"patient_id": pid.group().upper()}}
    args = {}
    if re.search(r"\b(female|women|woman)\b", s):
        args["sex"] = "female"
    elif re.search(r"\b(male|men|man)\b", s):
        args["sex"] = "male"
    for site in SITES[:-1]:
        if site in s or site.replace("/", " and ") in s:
            args["site"] = site
    m = re.search(r"between (\d+) and (\d+)", s)
    if m:
        args["age_min"], args["age_max"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"(?:aged|age|over|older than|at least) (\d+)(?: or (?:older|over|above))?", s)
    if m and "age_min" not in args and "under" not in s and "younger" not in s:
        args["age_min"] = float(m.group(1))
    m = re.search(r"(?:under|younger than|below|at most) (\d+)", s)
    if m:
        args["age_max"] = float(m.group(1))
    m = re.search(r"\bby (sex|site|age)\b|\bper (sex|site|age)\b|across (sex|site|age)", s)
    if m:
        args["group_by"] = next(g for g in m.groups() if g)
    elif "anatomical site" in s and ("each" in s or "breakdown" in s):
        args["group_by"] = "site"
    if args:
        return {"tool": "query_metadata", "args": args}
    return {"tool": "dataset_stats", "args": {}}


async def llm_chat(system: str, user: str) -> str:
    provider = os.environ.get("LLM_PROVIDER", "openai")
    model = os.environ.get("LLM_MODEL", "llama3.1:8b")
    async with httpx.AsyncClient(timeout=120) as http:
        if provider == "anthropic":
            r = await http.post("https://api.anthropic.com/v1/messages",
                                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                                         "anthropic-version": "2023-06-01"},
                                json={"model": model, "max_tokens": 600, "temperature": 0,
                                      "system": system, "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["content"][0]["text"]
        base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
        r = await http.post(f"{base}/chat/completions",
                            headers={"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', 'ollama')}"},
                            json={"model": model, "temperature": 0,
                                  "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def _json_from(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group()) if m else {}


async def llm_route(q: str, catalog: dict) -> dict:
    skills = "\n\n".join(f"- {name} (agent: {v['agent']}): {v['description']}" for name, v in catalog.items())
    system = ("You route questions about the SIIM-ISIC 2020 melanoma training set to exactly one tool. "
              "Reply with JSON only: {\"tool\": <tool name or \"none\">, \"args\": {...}}. "
              "Use \"none\" if no tool can answer (e.g. requests for ground-truth labels, diagnoses, "
              "test-set data, or attributes not in the metadata). Omit optional arguments you don't need.\n\n"
              f"Tools:\n{skills}")
    try:
        plan = _json_from(await llm_chat(system, q))
    except Exception as e:
        return {"tool": "none", "args": {}, "error": f"router failed: {e}"}
    return {"tool": plan.get("tool", "none"), "args": plan.get("args") or {}}


# ------------------------------- answers -------------------------------------
def template_answer(tool: str, r: dict) -> str:
    if "error" in r:
        return f"The tool returned an error: {r['error']}"
    if tool == "dataset_stats":
        return (f"The training set has {int(r['images'])} images from {int(r['patients'])} patients; "
                f"{int(r['malignant'])} are malignant (rate {r['malignant_rate']:.4f}). Missing age: "
                f"{int(r['missing_age'])}, unknown sex: {int(r['unknown_sex'])}, unknown site: {int(r['unknown_site'])}.")
    if tool == "query_metadata":
        o = r["overall"]
        txt = (f"Matching subset: {int(o['images'])} images, {int(o['patients'])} patients, "
               f"{int(o['malignant'])} malignant (rate {o['malignant_rate']}).")
        if r.get("groups"):
            txt += " By group: " + "; ".join(
                f"{k}: {int(g['images'])} images, {int(g['malignant'])} malignant (rate {g['malignant_rate']})"
                for k, g in r["groups"].items())
        return txt
    if tool == "get_patient_lesions":
        return (f"Patient {r['patient_id']} has {int(r['n_lesions'])} lesion images; sites: "
                + ", ".join(f"{k} ({int(v)})" for k, v in r["sites"].items()) + ".")
    if tool == "predict_lesion":
        return (f"{r['image_name']} has an out-of-fold {r['model']} score of {r['score']} "
                f"({r['percentile']}th percentile). {r['note']}")
    if tool == "patient_outlier_score":
        t = r["most_atypical"]
        return (f"For patient {r['patient_id']} ({int(r['n_lesions'])} lesions), the most atypical lesion is "
                f"{t['image_name']} on the {t['site']} (score {t['score']}, z = {t['z']}). {r['note']}")
    return json.dumps(r)


async def llm_answer(q: str, tool: str, result: dict) -> str:
    system = ("Answer the user's question in 1-3 sentences using ONLY the tool output provided. "
              "Do not invent numbers; copy numbers exactly as given. Never state a diagnosis; model "
              "scores are research outputs only.")
    return (await llm_chat(system, f"Question: {q}\nTool: {tool}\nTool output: {json.dumps(result)}")).strip()


# ------------------------------- coordinator ---------------------------------
class Coordinator:
    def __init__(self, router: str = "rules"):
        self.router = router
        self.agents, self.catalog = [], {}

    async def start(self):
        for url in AGENT_URLS:
            a = await A2AAgentClient(url).connect()
            self.agents.append(a)
            for s in a.card.skills:  # skill catalog comes from the Agent Cards
                self.catalog[s.id] = {"agent": a.card.name, "client": a, "description": s.description}
        return self

    async def ask(self, q: str) -> dict:
        t0 = time.perf_counter()
        plan = rules_route(q) if self.router == "rules" else await llm_route(q, self.catalog)
        t_route = time.perf_counter()
        tool, args = plan["tool"], plan.get("args", {})
        out = {"question": q, "router": self.router, "tool": tool, "args": args}
        if tool == "none" or tool not in self.catalog:
            out.update(agent=None, result=None, answer=REFUSAL if tool == "none" else
                       f"Unknown tool '{tool}'. " + REFUSAL)
        else:
            entry = self.catalog[tool]
            resp = await entry["client"].send(tool, args)  # A2A message/send
            t_a2a = time.perf_counter()
            out.update(agent=resp["agent"], result=resp["result"])
            out["answer"] = (template_answer(tool, resp["result"]) if self.router == "rules"
                             else await llm_answer(q, tool, resp["result"]))
            out["a2a_ms"] = round((t_a2a - t_route) * 1000, 1)
        out["route_ms"] = round((t_route - t0) * 1000, 1)
        out["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    async def close(self):
        for a in self.agents:
            await a.close()


async def _main():
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--router", choices=["rules", "llm"], default="rules")
    a = p.parse_args()
    c = await Coordinator(a.router).start()
    out = await c.ask(a.question)
    await c.close()
    print(json.dumps({k: v for k, v in out.items() if k != "result"}, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
